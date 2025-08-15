# health_all.py — ESU + Domain health with domain normalization/explosion
from __future__ import annotations
from pathlib import Path
import re
import numpy as np
import pandas as pd
import geopandas as gpd

DATA_ROOT = Path("data")
GEO_ROOT  = DATA_ROOT / "geo"

# Inputs
NOAA_CSV       = DATA_ROOT / "noaa_data.csv"
REC_DOM_GJ     = GEO_ROOT  / "recovery_domains.geojson"
DAM_RM_GJ      = GEO_ROOT  / "dam_removals.geojson"
ESU_TS_PARQUET = GEO_ROOT  / "esu_timeseries.parquet"  # (optional, Wild-basis from your preprocess)

# Outputs
HEALTH_DOMAIN_CSV = GEO_ROOT / "health_table_domain.csv"
HEALTH_ESU_CSV    = GEO_ROOT / "health_table_esu.csv"

# Options
INCLUDE_ALL_BASIS       = False   # also compute "All fish" in addition to Wild
SPLIT_COMPOSITE_DOMAINS = True    # if a NOAA domain maps to N polygon domains, divide spawners by N
DOMAIN_FUZZ_PRINT       = True    # print a quick summary of domain normalization/coverage

def info(msg: str): print(f"[health] {msg}")

def pick(df, *cands):
    for c in cands:
        if c in df.columns:
            return c
    return None

# ---------- species & ESU parsing ----------
_NOAA_TO_DETAIL = {
    "chinook salmon":"Chinook", "coho salmon":"Coho", "chum salmon":"Chum",
    "sockeye salmon":"Sockeye", "steelhead":"Steelhead",
}
def species_detail_from_noaa(s: str) -> str | None:
    if pd.isna(s): return None
    key = re.sub(r"\s+", " ", str(s).strip().lower())
    if "steelhead" in key: return "Steelhead"
    return _NOAA_TO_DETAIL.get(key)

_ESU_PAREN_RX = re.compile(r"\((.*?)\s+(?:ESU|DPS)\)", re.I)
def parse_esu_label(raw: str) -> tuple[str|None, str|None]:
    """Return (SpeciesDetail, ESU_Short) from things like 'Salmon, Chinook (Lower Columbia River ESU)'."""
    if pd.isna(raw):
        return (None, None)
    text = str(raw)
    # species detail best-effort from either NOAA 'Species' or ESU label itself
    sp = None
    # look for chinook/coho/etc in label if not provided elsewhere
    low = text.lower()
    for k,v in {"chinook":"Chinook","coho":"Coho","chum":"Chum","sockeye":"Sockeye","steelhead":"Steelhead"}.items():
        if k in low:
            sp = v
            break
    m = _ESU_PAREN_RX.search(text)
    esu_short = m.group(1).strip() if m else None
    return (sp, esu_short)

# ---------- Fracwild normalization ----------
def _normalize_fracwild(x):
    try:
        v = float(x)
    except Exception:
        return None
    if v <= -90: return None          # NOAA sentinel
    if v > 1.0: v = v/100.0           # given as percent
    if 0.0 <= v <= 1.0: return v
    return None

# ---------- schema normalizer ----------
def _ensure_ts_schema(df: pd.DataFrame,
                      key_map: dict[str, tuple[str, ...]],
                      spawner_opts=("Spawners","spawners","Number OfSpawners","Wild_Spawners")) -> pd.DataFrame:
    d = df.copy()
    ren = {}
    for canon, opts in key_map.items():
        c = pick(d, *opts)
        if c and c != canon:
            ren[c] = canon
    if ren:
        d = d.rename(columns=ren)
    sp = pick(d, *spawner_opts)
    if not sp:
        raise SystemExit(f"Time series missing spawners column (tried {spawner_opts}). Have: {list(d.columns)}")
    if sp != "Spawners":
        d = d.rename(columns={sp:"Spawners"})
    if "Year" in d.columns:
        d["Year"] = pd.to_numeric(d["Year"], errors="coerce").astype("Int64")
        d = d.dropna(subset=["Year"]).copy()
        d["Year"] = d["Year"].astype(int)
    d["Spawners"] = pd.to_numeric(d["Spawners"], errors="coerce")
    d = d.dropna(subset=["Spawners"])
    return d

# ---------- NOAA domain → polygon domains mapping ----------
# Adjust these names to match exactly what’s inside your recovery_domains.geojson “Recovery Domain” field.
DOMAIN_CANON = {
    # NOAA → list of polygon domains
    "Puget Sound": ["Puget Sound"],
    "Oregon Coast": ["Oregon Coast"],

    # composites that must explode:
    "Interior Columbia": ["Upper Columbia River", "Middle Columbia River", "Snake River"],
    "Willamette/Lower Columbia": ["Willamette River", "Lower Columbia River"],

    # singletons as they appear in polygons
    "Central Valley": ["Central Valley"],
    "Lower Columbia River": ["Lower Columbia River"],
    "Middle Columbia River": ["Middle Columbia River"],
    "North-Central California Coast": ["North-Central California Coast"],
    "Ozette Lake": ["Ozette Lake"],
    "Snake River": ["Snake River"],
    "South-Central/Southern California Coast": ["South-Central/Southern California Coast"],
    "Southern Oregon/Northern California Coast": ["Southern Oregon/Northern California Coast"],
    "Upper Columbia River": ["Upper Columbia River"],
    "Willamette River": ["Willamette River"],
}

def normalize_and_explode_domains(noaa_df: pd.DataFrame) -> pd.DataFrame:
    """Map NOAA 'Recovery Domain' to polygon domains; explode & weight spawners if composite."""
    need = {"Recovery Domain","Year","Species","Number OfSpawners"}
    miss = need - set(noaa_df.columns)
    if miss:
        raise SystemExit(f"NOAA CSV missing {miss}")

    df = noaa_df.copy()
    # derive helpers
    df["SpeciesDetail"] = df["Species"].map(species_detail_from_noaa)
    df["Year"] = pd.to_numeric(df["Year"], errors="coerce")
    df["Number OfSpawners"] = pd.to_numeric(df["Number OfSpawners"], errors="coerce")
    df["_Fracwild_norm"] = df.get("Fracwild", pd.Series(index=df.index)).map(_normalize_fracwild)
    df["Wild_Spawners"] = df["Number OfSpawners"] * df["_Fracwild_norm"]

    # parse ESU label if present (optional column, harmless if missing)
    if "Esu" in df.columns:
        esu_parsed = df["Esu"].apply(parse_esu_label)
        df["ESU_Short"] = esu_parsed.map(lambda t: t[1])
        # if SpeciesDetail missing, try to fill from ESU label
        fill_sp = esu_parsed.map(lambda t: t[0])
        df["SpeciesDetail"] = df["SpeciesDetail"].fillna(fill_sp)

    # map NOAA domain → polygon domain list
    df["DomainTargets"] = df["Recovery Domain"].map(DOMAIN_CANON)

    # coverage print (helps when you only see 3 domains)
    if DOMAIN_FUZZ_PRINT:
        have = sorted(set(k for k,v in DOMAIN_CANON.items()))
        asked = sorted(set(map(str, df["Recovery Domain"].dropna().unique())))
        only_in_noaa = [x for x in asked if x not in DOMAIN_CANON]
        if only_in_noaa:
            info(f"NOAA domain values without a mapping (add to DOMAIN_CANON): {only_in_noaa}")
        # polygon coverage check will be done at the end as well

    # keep rows with Wild_Spawners; we compute Wild basis by default
    keep = df.dropna(subset=["Wild_Spawners","Year","SpeciesDetail","Recovery Domain"]).copy()

    # explode to one row per polygon domain
    keep = keep[keep["DomainTargets"].notna()].copy()
    keep = keep.explode("DomainTargets", ignore_index=True)
    keep = keep.rename(columns={"DomainTargets":"RecoveryDomainPoly"})

    # weight if we split composites
    if SPLIT_COMPOSITE_DOMAINS:
        # count how many polygon domains each original NOAA row mapped to
        cnt = (keep.groupby(keep.index)["RecoveryDomainPoly"]
                    .transform("count"))
        keep["SplitWeight"] = 1.0 / cnt.clip(lower=1)
        keep["Spawners"] = keep["Wild_Spawners"] * keep["SplitWeight"]
    else:
        keep["Spawners"] = keep["Wild_Spawners"]

    # group to a tidy domain time series, but preserve extra columns for filtering
    # (Run Timing, ESU_Short) — we keep them as dimensions (not in health keys)
    opt_cols = [c for c in ["Run Timing","ESU_Short"] if c in keep.columns]
    group_cols = ["RecoveryDomainPoly","SpeciesDetail","Year"] + opt_cols
    domain_ts = (keep.groupby(group_cols, as_index=False)["Spawners"].sum())
    domain_ts["SpawnerBasis"] = "Wild"
    # rename to the same field name used in polygons
    domain_ts = domain_ts.rename(columns={"RecoveryDomainPoly":"Recovery Domain"})
    return domain_ts

# ---------- ESU time series (Wild from parquet or rebuilt from NOAA) ----------
def build_esu_ts(noaa_df: pd.DataFrame) -> pd.DataFrame:
    if ESU_TS_PARQUET.exists() and not INCLUDE_ALL_BASIS:
        esu = pd.read_parquet(ESU_TS_PARQUET)
        esu = _ensure_ts_schema(
            esu,
            key_map={"ESA_Unit":("ESA_Unit","Esu","ESA Unit"),
                     "SpeciesDetail":("SpeciesDetail","Species"),
                     "Year":("Year","year")},
            spawner_opts=("Spawners","spawners","Number OfSpawners","Wild_Spawners"),
        )
        esu["Basis"] = "Wild"
        info(f"Loaded ESU Wild TS from parquet: {len(esu):,} rows")
        return esu

    # rebuild from NOAA (Wild, and optionally All)
    df = noaa_df.copy()
    df["SpeciesDetail"] = df["Species"].map(species_detail_from_noaa)
    df["Year"] = pd.to_numeric(df["Year"], errors="coerce")
    df["Number OfSpawners"] = pd.to_numeric(df["Number OfSpawners"], errors="coerce")
    df["_Fracwild_norm"] = df.get("Fracwild", pd.Series(index=df.index)).map(_normalize_fracwild)
    df["Wild_Spawners"] = df["Number OfSpawners"] * df["_Fracwild_norm"]

    keep = df.dropna(subset=["Esu","SpeciesDetail","Year"]).copy()
    wild = (keep.dropna(subset=["Wild_Spawners"])
                .rename(columns={"Esu":"ESA_Unit","Wild_Spawners":"Spawners"})
                .groupby(["ESA_Unit","SpeciesDetail","Year"], as_index=False)["Spawners"].sum())
    wild["Basis"] = "Wild"

    if INCLUDE_ALL_BASIS:
        allf = (keep.dropna(subset=["Number OfSpawners"])
                    .rename(columns={"Esu":"ESA_Unit","Number OfSpawners":"Spawners"})
                    .groupby(["ESA_Unit","SpeciesDetail","Year"], as_index=False)["Spawners"].sum())
        allf["Basis"] = "All"
        out = pd.concat([wild, allf], ignore_index=True)
    else:
        out = wild
    out = _ensure_ts_schema(
        out,
        key_map={"ESA_Unit":("ESA_Unit","Esu","ESA Unit"),
                 "SpeciesDetail":("SpeciesDetail","Species"),
                 "Year":("Year","year")},
        spawner_opts=("Spawners","spawners","Number OfSpawners","Wild_Spawners"),
    )
    info(f"Built ESU TS from NOAA: {len(out):,} rows")
    return out

# ---------- earliest removal per domain (optional pre-removal baseline) ----------
def earliest_removal_per_domain(dom_gj: Path, dam_gj: Path) -> pd.Series | None:
    if not (dom_gj.exists() and dam_gj.exists()):
        return None
    dom = gpd.read_file(dom_gj).to_crs(4326)
    dam = gpd.read_file(dam_gj).to_crs(4326)
    dom_name = "Recovery Domain" if "Recovery Domain" in dom.columns else None
    yr_col   = "Year_Removed" if "Year_Removed" in dam.columns else None
    if not dom_name or not yr_col:
        return None
    j = gpd.sjoin(dam, dom[[dom_name,"geometry"]], how="left", predicate="within")
    if dom_name not in j.columns:
        return None
    s = (j.dropna(subset=[dom_name, yr_col])
           .groupby(dom_name, as_index=False)[yr_col].min()
           .set_index(dom_name)[yr_col])
    s = pd.to_numeric(s, errors="coerce").dropna().astype(int)
    return s if not s.empty else None

# ---------- health engine ----------
def compute_health(ts: pd.DataFrame,
                   key_cols: list[str],
                   value_col: str,
                   earliest_removal_by_key: pd.Series | None):
    rows = []
    ts = ts.copy()
    ts["Year"] = pd.to_numeric(ts["Year"], errors="coerce").astype(int)
    ts[value_col] = pd.to_numeric(ts[value_col], errors="coerce")
    for keys, g in ts.groupby(key_cols):
        if not isinstance(keys, tuple): keys = (keys,)
        g = g.sort_values("Year")
        y0 = int(g["Year"].min())
        ser = g[value_col]
        base_early5 = ser[g["Year"].between(y0, y0+4)].mean()
        base_roll10 = ser[g["Year"].between(y0, y0+9)].median()
        base_pre5   = None
        if earliest_removal_by_key is not None:
            dom = keys[0]
            if dom in earliest_removal_by_key.index:
                r = int(earliest_removal_by_key.loc[dom])
                base_pre5 = ser[g["Year"].between(r-5, r-1)].mean()
        for y, s in g[["Year", value_col]].itertuples(index=False):
            for label, base in (("Earliest 5-yr average", base_early5),
                                ("Rolling 10-yr median", base_roll10),
                                ("5-yr pre-removal", base_pre5)):
                health = None
                if base is not None and pd.notna(base) and base > 0 and pd.notna(s):
                    health = (s - base)/base
                rows.append({
                    **{k:v for k,v in zip(key_cols, keys)},
                    "Year": int(y),
                    "BaselineMode": label,
                    "BaselineValue": None if base is None else float(base),
                    "Spawners": float(s) if pd.notna(s) else None,
                    "Health": health,
                })
    out = pd.DataFrame(rows)
    out["Health_pct"]       = out["Health"] * 100.0
    out["Health_for_color"] = out["Health"].clip(-1.0, 1.0)
    return out

# ---------- MAIN ----------
if not NOAA_CSV.exists():
    raise SystemExit("Missing data/noaa_data.csv")

noaa = pd.read_csv(NOAA_CSV, low_memory=False)
need = {"Recovery Domain","Year","Species","Number OfSpawners","Esu"}
missing = need - set(noaa.columns)
if missing:
    raise SystemExit(f"NOAA CSV missing columns: {missing}")

# Build ESU and Domain time series
esu_ts     = build_esu_ts(noaa)
domain_ts  = normalize_and_explode_domains(noaa)

# Baseline (optional): earliest removal year per domain
dmin_domain = earliest_removal_per_domain(REC_DOM_GJ, DAM_RM_GJ)

# ESU health (per Basis)
esu_out = []
if "Basis" in esu_ts.columns:
    for basis, g in esu_ts.groupby("Basis"):
        h = compute_health(g.drop(columns=["Basis"]), ["ESA_Unit","SpeciesDetail"], "Spawners", earliest_removal_by_key=None)
        h["SpawnerBasis"] = basis
        esu_out.append(h)
else:
    h = compute_health(esu_ts, ["ESA_Unit","SpeciesDetail"], "Spawners", earliest_removal_by_key=None)
    h["SpawnerBasis"] = "Wild"
    esu_out.append(h)
esu_health = pd.concat(esu_out, ignore_index=True) if esu_out else pd.DataFrame()
esu_health.to_csv(HEALTH_ESU_CSV, index=False)
info(f"wrote → {HEALTH_ESU_CSV} (rows={len(esu_health):,})")

# Domain health — keep Run Timing / ESU_Short for filtering by merging back after computing health
# Compute health on domain+species; then add optional columns by (domain, species, year) join
domain_health = compute_health(
    domain_ts.rename(columns={"SpawnerBasis":"Basis"}),  # ensure it doesn't confuse compute_health
    ["Recovery Domain","SpeciesDetail"], "Spawners",
    earliest_removal_by_key=dmin_domain
)
domain_health["SpawnerBasis"] = "Wild"

# add optional filter columns (Run Timing, ESU_Short) where available
opt_cols = [c for c in ["Run Timing","ESU_Short"] if c in domain_ts.columns]
if opt_cols:
    addl = (domain_ts[["Recovery Domain","SpeciesDetail","Year"] + opt_cols]
                .drop_duplicates())
    domain_health = domain_health.merge(
        addl, on=["Recovery Domain","SpeciesDetail","Year"], how="left"
    )

domain_health.to_csv(HEALTH_DOMAIN_CSV, index=False)
info(f"wrote → {HEALTH_DOMAIN_CSV} (rows={len(domain_health):,})")

# Sanity: domain coverage vs polygons
if REC_DOM_GJ.exists():
    dom_poly = gpd.read_file(REC_DOM_GJ)
    dom_geo = {str(x).strip() for x in dom_poly.get("Recovery Domain", pd.Series(dtype=object)).dropna().unique()}
    dom_ts  = {str(x).strip() for x in domain_ts["Recovery Domain"].dropna().unique()}
    only_in_ts  = sorted(dom_ts - dom_geo)
    only_in_geo = sorted(dom_geo - dom_ts)
    info(f"Domains in NOAA (normalized) but not polygons: {only_in_ts or '—'}")
    info(f"Domains in polygons but not NOAA (normalized input): {only_in_geo or '—'}")
