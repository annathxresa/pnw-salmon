# preprocess_all.py
# Loads/tagging (domains + ESA/DPS), parses ESUs from NOAA, builds dams_master,
# exports GeoJSONs & ESU time series, normalizes/explodes grant domain strings.

from __future__ import annotations
from pathlib import Path
import re
import numpy as np
import pandas as pd
import geopandas as gpd

# ----------------- CONFIG -----------------
DATA_ROOT = Path("data")

DOMAINS_SHP = DATA_ROOT / "recovery_domains" / "WCR_Salmon_Steelhead_Recovery_Domains_20240809.shp"
ESU_GDB     = DATA_ROOT / "WCR_Salmon_Steelhead_gdb_2015.gdb"
ESU_LAYER   = "fish"

# Inputs
DAM_REMOVALS_CSV = DATA_ROOT / "damremoval2.csv"
NID_ALL_DAMS_CSV = DATA_ROOT / "national_dams_all.csv"
NOAA_CSV         = DATA_ROOT / "noaa_data.csv"      # your NOAA table
GRANTS_CSV       = DATA_ROOT / "pcsrf_project_download.csv"         # optional: your grants table

# Outputs
OUT_DIR = DATA_ROOT / "geo"
OUT_DIR.mkdir(parents=True, exist_ok=True)

OUT_REC_DOM_GJ = OUT_DIR / "recovery_domains.geojson"
OUT_ESU_GJ     = OUT_DIR / "esa_units.geojson"
OUT_ALL_DAMS   = OUT_DIR / "all_dams.geojson"
OUT_DAM_RM     = OUT_DIR / "dam_removals.geojson"
OUT_DAM_EVENTS = OUT_DIR / "dam_events.geojson"
OUT_MASTER     = OUT_DIR / "dams_master.geojson"

OUT_ESU_TS     = OUT_DIR / "esu_timeseries.parquet"
OUT_GRANTS_EXP = OUT_DIR / "grants_domains_exploded.csv"

# Matching radius for nearest joins (km)
MAX_MATCH_KM = 5.0
# ------------------------------------------

def info(msg: str): print(f"[preprocess] {msg}")

def read_vector(path, **kw) -> gpd.GeoDataFrame:
    try:
        return gpd.read_file(path, **kw)
    except Exception:
        return gpd.read_file(path, engine="pyogrio", **kw)

def pick(df, *cands, default=None):
    for c in cands:
        if c and c in df.columns: return c
    return default

def to_points(df: pd.DataFrame, lon="Longitude", lat="Latitude") -> gpd.GeoDataFrame:
    if lon not in df.columns or lat not in df.columns:
        raise ValueError(f"Missing lon/lat '{lon}','{lat}' in columns: {list(df.columns)[:20]}")
    d2 = df.dropna(subset=[lon, lat]).copy()
    d2[lon] = pd.to_numeric(d2[lon], errors="coerce")
    d2[lat] = pd.to_numeric(d2[lat], errors="coerce")
    d2 = d2.dropna(subset=[lon, lat])
    return gpd.GeoDataFrame(d2, geometry=gpd.points_from_xy(d2[lon], d2[lat]), crs="EPSG:4326")

def ensure_year_built(df: pd.DataFrame) -> pd.DataFrame:
    if "Year_Built" in df.columns: return df
    for c in df.columns:
        cc = c.lower().replace(" ", "")
        if cc.startswith("year_built"):
            df["Year_Built"] = pd.to_numeric(df[c], errors="coerce")
            return df
    return df

def force_text_cols(gdf: gpd.GeoDataFrame, cols: list[str]) -> gpd.GeoDataFrame:
    g = gdf.copy()
    for c in cols:
        if c in g.columns:
            g[c] = g[c].astype(object)
            mask = g[c].notna()
            g.loc[mask, c] = g.loc[mask, c].astype(str)
    return g

# ---- ESU/DPS parsing from text like "Salmon, Chinook (Snake River spring/summer-run ESU)" ----
_ESU_PREFIX = re.compile(r"^Salmon,\s*(Chinook|Coho|Chum|Sockeye)\s*\((.+?)\s+ESU\)$", re.I)
_DPS_PREFIX = re.compile(r"^Steelhead\s*\((.+?)\s+DPS\)$", re.I)
_INSIDE_SPLIT = re.compile(
    r"^(?P<region>.*?)(?:\s+(?P<run>(?:early|late|spring|summer|fall|winter|spring/summer|summer/fall)(?:[- ]?run)?))?$",
    re.I,
)
def parse_esa_unit(text: str) -> dict:
    if not isinstance(text, str) or not text.strip():
        return {"SpeciesGroup": None, "SpeciesDetail": None, "UnitType": None, "Region": None, "RunTiming": None}
    s = text.strip()
    m = _ESU_PREFIX.match(s)
    if m:
        detail = m.group(1).title()
        inside = m.group(2)
        unit   = "ESU"
        group  = "Salmon"
    else:
        m = _DPS_PREFIX.match(s)
        if m:
            detail = "Steelhead"
            inside = m.group(1)
            unit   = "DPS"
            group  = "Steelhead"
        else:
            return {"SpeciesGroup": None, "SpeciesDetail": None, "UnitType": None, "Region": None, "RunTiming": None}
    mm = _INSIDE_SPLIT.match(inside.strip())
    region = mm.group("region").strip() if mm else inside.strip()
    run    = mm.group("run")
    if run:
        run = run.lower().replace(" ", "-")
        if not run.endswith("-run"): run = run + "-run"
    return {"SpeciesGroup": group, "SpeciesDetail": detail, "UnitType": unit, "Region": region, "RunTiming": run}

# ---- Species detail mapping (from NOAA Species) ----
_NOAA_TO_DETAIL = {
    "chinook salmon": "Chinook",
    "coho salmon":    "Coho",
    "chum salmon":    "Chum",
    "sockeye salmon": "Sockeye",
    "steelhead":      "Steelhead",
}
def species_detail_from_noaa(s: str) -> str | None:
    if pd.isna(s): return None
    key = re.sub(r"\s+", " ", str(s).strip().lower())
    if "steelhead" in key: return "Steelhead"
    return _NOAA_TO_DETAIL.get(key)

# ---------- 1) Recovery Domains ----------
info("Loading Recovery Domains…")
domains = read_vector(DOMAINS_SHP).to_crs(4326)

known = {"Puget Sound", "Interior Columbia", "Willamette/Lower Columbia", "Oregon Coast"}
def guess_domain_field(gdf: gpd.GeoDataFrame) -> str | None:
    cols = list(gdf.columns)
    name_hits = [c for c in cols if re.search(r"(reco.*dom|rec.*_dom|domain)", c, re.I)]
    value_hits = []
    for c in cols:
        if gdf[c].dtype == object:
            vals = set(map(str, gdf[c].dropna().unique()))
            if len(known.intersection(vals)) >= 2:
                value_hits.append(c)
    for cand in name_hits + value_hits:
        return cand
    return None

domain_field = guess_domain_field(domains)
if not domain_field:
    info(f"Domain columns: {list(domains.columns)}")
    raise AssertionError("Could not find the Recovery Domain name column.")
domains = domains.rename(columns={domain_field: "Recovery Domain"})
domains[["Recovery Domain","geometry"]].to_file(OUT_REC_DOM_GJ, driver="GeoJSON")
info(f"Using domain column: '{domain_field}' → 'Recovery Domain'")

# ---------- 2) ESA/DPS polygons (fish layer) ----------
info("Loading ESA/DPS polygons from fish…")
esa_raw = read_vector(ESU_GDB, layer=ESU_LAYER).to_crs(4326)
if "DPS" not in esa_raw.columns:
    raise AssertionError(f"'fish' layer missing DPS. Got: {list(esa_raw.columns)}")

species_map = {"CK": "Chinook", "CO": "Coho", "CM": "Chum", "SO": "Sockeye", "ST": "Steelhead"}
esa = esa_raw.rename(columns={"DPS": "ESA_Unit"}).copy()

if "SPECIES" in esa.columns:
    raw_detail = esa["SPECIES"].astype(str)
    esa["SpeciesDetail"] = raw_detail.map(species_map).fillna(raw_detail)
else:
    txt = esa["ESA_Unit"].astype(str).str.lower()
    def _guess_detail(t):
        for k,v in {"chinook":"Chinook","coho":"Coho","chum":"Chum","sockeye":"Sockeye","steelhead":"Steelhead"}.items():
            if k in t: return v
        return None
    esa["SpeciesDetail"] = txt.map(_guess_detail)

esa["Species"]      = np.where(esa["SpeciesDetail"].eq("Steelhead"), "Steelhead", "Salmon")
esa["SpeciesGroup"] = esa["Species"]
esa["UnitType"]     = np.where(esa["Species"].eq("Steelhead"), "DPS", "ESU")
esa["ESA_Short"]    = esa["ESA_Unit"].astype(str).str.replace(r"\s*\(.*?\)", "", regex=True).str.strip()

want_cols = [
    "ESA_Unit","ESA_Short","UnitType","Species","SpeciesGroup","SpeciesDetail",
    "POPULATION","RUN_TIMING","LISTING_STATUS","STATUS","EXTINCTION_RISK","geometry"
]
base_cols = [c for c in want_cols if c in esa.columns] + ["geometry"]
base_cols = list(dict.fromkeys(base_cols))
esa_out = esa.loc[:, base_cols].copy()
esa_out = force_text_cols(esa_out, ["ESA_Unit","UnitType","Species","SpeciesGroup","SpeciesDetail","POPULATION"])
esa_out.to_file(OUT_ESU_GJ, driver="GeoJSON")

# Keep a dissolved POPULATION layer for tagging points (optional for later)
pop_col = "POPULATION"
pop_polys = (esa_out[[pop_col, "geometry"]]
             .dropna(subset=[pop_col])
             .dissolve(by=pop_col, as_index=False))

# ---------- helpers: tag points ----------
def tag_with_domain(points: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    pts = points.to_crs(4326).copy()
    return gpd.sjoin(pts, domains[["Recovery Domain","geometry"]], how="left",
                     predicate="within").drop(columns=["index_right"])

def tag_with_esa(points: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    pts = points.to_crs(4326).copy()
    return gpd.sjoin(pts, esa_out[["ESA_Unit","Species","SpeciesGroup","SpeciesDetail","geometry"]],
                     how="left", predicate="within", rsuffix="_esa").drop(columns=["index_right"],
                     errors="ignore")

# ---------- 3) Dam removals ----------
try:
    raw = pd.read_csv(DAM_REMOVALS_CSV, low_memory=False)
    raw = raw.rename(columns={
        pick(raw, "Dam_Name","Dam Name"): "Dam_Name",
        pick(raw, "Year_Removed","Year Removed","YEAR_REMOVED"): "Year_Removed",
        pick(raw, "Year_Built","Year Built","YEAR_BUILT"): "Year_Built_raw",
        pick(raw, "River","River or Stream Name","Stream Name"): "River",
        pick(raw, "State","STATE"): "State",
        pick(raw, "HUC8"): "HUC8",
        pick(raw, "Longitude","LONGITUDE","Long"): "Longitude",
        pick(raw, "Latitude","LATITUDE","Lat"): "Latitude",
    })
    dam_rm = to_points(raw, "Longitude", "Latitude")
    dam_rm["name_key"] = dam_rm["Dam_Name"].astype(str).str.lower().str.replace(r"[^a-z0-9]+","", regex=True)
    if "Year_Built_raw" in dam_rm.columns: dam_rm = dam_rm.drop(columns=["Year_Built_raw"])
    dam_rm = tag_with_domain(dam_rm)
    dam_rm = tag_with_esa(dam_rm)
except Exception as e:
    info(f"Dam removals skipped: {e}")
    dam_rm = gpd.GeoDataFrame(geometry=[], crs="EPSG:4326")

# ---------- 4) NID all-dams ----------
try:
    def sniff_nid(csv_path: Path) -> pd.DataFrame:
        df = pd.read_csv(csv_path, low_memory=False)
        if not {"Latitude","Longitude"}.issubset(df.columns):
            for k in range(1, 6):
                df2 = pd.read_csv(csv_path, low_memory=False, skiprows=k)
                if {"Latitude","Longitude"}.issubset(df2.columns):
                    info(f"NID header found with skiprows={k}")
                    return df2
        return df

    nid = sniff_nid(NID_ALL_DAMS_CSV)
    nid = nid.rename(columns={
        pick(nid, "Dam Name","Dam_Name"): "Dam_Name",
        pick(nid, "River or Stream Name","River","Stream Name"): "River",
        pick(nid, "Year Completed","Year_Completed"): "Year_Built",
        pick(nid, "Longitude","LONGITUDE","Long"): "Longitude",
        pick(nid, "Latitude","LATITUDE","Lat"): "Latitude",
        pick(nid, "State","STATE"): "State",
        pick(nid, "County","COUNTY"): "County",
        pick(nid, "NID ID","NID_ID","NIDID"): "NID_ID",
    })
    req = {"Dam_Name","Longitude","Latitude"}
    missing = req - set(nid.columns)
    if missing: raise ValueError(f"NID missing required columns: {missing}")

    nid["Longitude"] = pd.to_numeric(nid["Longitude"], errors="coerce")
    nid["Latitude"]  = pd.to_numeric(nid["Latitude"], errors="coerce")
    nid = nid.dropna(subset=["Longitude","Latitude"])

    if "State" in nid.columns:
        nid_4 = nid[nid["State"].isin({"WA","OR","ID","CA"})]
        if len(nid_4) > 0: nid = nid_4

    nid_g = gpd.GeoDataFrame(nid.copy(),
                             geometry=gpd.points_from_xy(nid["Longitude"], nid["Latitude"]),
                             crs="EPSG:4326")
    nid_g["name_key"] = nid_g["Dam_Name"].astype(str).str.lower().str.replace(r"[^a-z0-9]+","", regex=True)
    nid_g = tag_with_domain(nid_g)
    nid_g = tag_with_esa(nid_g)
except Exception as e:
    info(f"NID all-dams skipped: {e}")
    nid_g = gpd.GeoDataFrame(geometry=[], crs="EPSG:4326")

# ---------- 5) Backfill Year_Built on removals from NID ----------
if not dam_rm.empty and not nid_g.empty:
    info("Backfilling Year_Built on removed dams from NID…")
    join_keys = [k for k in ["name_key","State"] if k in dam_rm.columns and k in nid_g.columns]
    right_keep = [c for c in ["Year_Built","NID_ID"] if c in nid_g.columns]
    name_match = dam_rm.merge(nid_g[join_keys + right_keep], on=join_keys, how="left", suffixes=("", "_nid"))
    got_year_by_name = name_match.get("Year_Built", pd.Series(dtype=float)).notna()

    remain = name_match[~got_year_by_name].copy() if "Year_Built" in name_match.columns else name_match.copy()
    if not remain.empty:
        rm_m  = remain.to_crs(3857)
        nid_m = nid_g.to_crs(3857)
        try:
            near = gpd.sjoin_nearest(
                rm_m,
                nid_m[["Year_Built", "NID_ID", "geometry"]],
                how="left",
                max_distance=MAX_MATCH_KM * 1000.0,
                distance_col="match_m",
                lsuffix="rm",
                rsuffix="nid",
            )
            ycol = next((c for c in ["Year_Built","Year_Built_nid","Year_Built_right"] if c in near.columns), None)
            if ycol is not None:
                yvals = pd.to_numeric(near[ycol], errors="coerce")
                assign_idx = near.index
                name_match.loc[assign_idx, "Year_Built"]    = yvals.values
                name_match.loc[assign_idx, "Built_Source"]  = f"NID spatial ≤ {MAX_MATCH_KM:.1f} km"
                name_match.loc[assign_idx, "BuiltMatch_km"] = (near["match_m"] / 1000.0).values
            if "Year_Built" in name_match.columns:
                name_match.loc[got_year_by_name, "Built_Source"] = "NID name match"
        except Exception as e:
            info(f"Nearest match failed: {e}")
            if "Year_Built" in name_match.columns:
                name_match.loc[got_year_by_name, "Built_Source"] = "NID name match"

    name_match["Year_Built"] = pd.to_numeric(name_match.get("Year_Built", pd.Series()), errors="coerce")
    dam_rm = ensure_year_built(name_match)
else:
    if dam_rm.empty: info("No removed dam points; skipping backfill.")
    if nid_g.empty:  info("NID not available; skipping backfill.")

# ---------- 6) Build all_dams + dams_master ----------
if not nid_g.empty:
    keep_nid_core = [
        "Dam_Name","NID_ID","Owner Names","Primary Purpose","State","County",
        "River","Year_Built","NID Height (Ft)","NID Storage (Acre-Ft)",
        "Hazard Potential Classification","Condition Assessment","Operational Status",
        "name_key"
    ]
    tag_cols = [c for c in ["Recovery Domain","ESA_Unit","Species","SpeciesGroup","SpeciesDetail","geometry"] if c in nid_g.columns]
    cols_present = [c for c in keep_nid_core + tag_cols if c in nid_g.columns]
    all_dams = nid_g.loc[:, cols_present].copy()
else:
    all_dams = gpd.GeoDataFrame(geometry=[], crs="EPSG:4326")

def make_dams_master(all_dams: gpd.GeoDataFrame, dam_rm: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    if all_dams.empty and dam_rm.empty:
        return gpd.GeoDataFrame(geometry=[], crs="EPSG:4326")
    if all_dams.empty:
        dm = dam_rm.copy()
        dm["RemovedFlag"]  = np.where(dm.get("Year_Removed", pd.Series()).notna(), "Removed", "Not removed")
        return dm
    dm = all_dams.copy()
    dm["Year_Removed"] = pd.Series([np.nan]*len(dm), dtype="float")
    dm["RemovedFlag"]  = "Not removed"
    if not dam_rm.empty and "Year_Removed" in dam_rm.columns:
        rm = dam_rm[["name_key","State","Year_Removed","geometry"]].dropna(subset=["name_key"]).copy()
        dm = dm.merge(rm[["name_key","State","Year_Removed"]], on=["name_key","State"], how="left", suffixes=("", "_rm"))
        if "Year_Removed_rm" in dm.columns:
            dm["Year_Removed"] = pd.to_numeric(dm["Year_Removed"], errors="coerce")
            dm["Year_Removed_rm"] = pd.to_numeric(dm["Year_Removed_rm"], errors="coerce")
            dm["Year_Removed"] = dm["Year_Removed"].fillna(dm["Year_Removed_rm"]).astype(float)
            dm = dm.drop(columns=["Year_Removed_rm"])
        remain = dm[dm["Year_Removed"].isna()]
        if not remain.empty:
            rm_r = rm.to_crs(3857)[["Year_Removed","geometry"]].rename(columns={"Year_Removed":"Year_Removed_rm"})
            near = gpd.sjoin_nearest(remain.to_crs(3857), rm_r, how="left",
                                     max_distance=MAX_MATCH_KM * 1000.0, distance_col="d_m")
            ix = near.index
            vals = pd.to_numeric(near["Year_Removed_rm"], errors="coerce")
            dm.loc[ix, "Year_Removed"] = vals.to_numpy(dtype=float)
        dm["RemovedFlag"] = np.where(dm["Year_Removed"].notna(), "Removed", "Not removed")
    dm = dm.drop(columns=["name_key"], errors="ignore")
    dm = force_text_cols(dm, [
        "Dam_Name","NID_ID","River","State","County",
        "Recovery Domain","ESA_Unit","Species","SpeciesGroup","SpeciesDetail",
        "Primary Purpose","Owner Names","Operational Status","Hazard Potential Classification","Condition Assessment",
        "RemovedFlag"
    ])
    for c in ["Year_Built","Year_Removed","NID Height (Ft)","NID Storage (Acre-Ft)"]:
        if c in dm.columns: dm[c] = pd.to_numeric(dm[c], errors="coerce")
    return dm

dams_master = make_dams_master(all_dams, dam_rm)

# ---------- 7) ESU time series (Wild spawners) ----------
def _normalize_fracwild(x):
    try:
        v = float(x)
    except Exception:
        return None
    if v <= -90: return None
    if v > 1.0: v = v / 100.0
    if 0.0 <= v <= 1.0: return v
    return None

def build_esu_ts_from_noaa(noaa: pd.DataFrame) -> pd.DataFrame:
    if noaa.empty: return pd.DataFrame()
    df = noaa.copy()
    # add parsed ESU/DPS fields
    parsed = df["Esu"].apply(parse_esa_unit).apply(pd.Series)
    for c in ["SpeciesGroup","UnitType","Region","RunTiming","SpeciesDetail"]:
        if c == "SpeciesDetail":
            df[c] = df.get(c).fillna(parsed.get(c))
        else:
            df[c] = parsed.get(c)
    df["Year"] = pd.to_numeric(df["Year"], errors="coerce")
    df["Number OfSpawners"] = pd.to_numeric(df["Number OfSpawners"], errors="coerce")
    df["_Fracwild_norm"] = df.get("Fracwild", pd.Series(index=df.index)).map(_normalize_fracwild)
    df["Wild_Spawners"] = df["Number OfSpawners"] * df["_Fracwild_norm"]
    keep = df.dropna(subset=["Esu","SpeciesDetail","Year","Wild_Spawners"]).copy()
    ts = (keep.rename(columns={"Esu":"ESA_Unit","Wild_Spawners":"Spawners"})
              .groupby(["ESA_Unit","SpeciesDetail","Year"], as_index=False)["Spawners"].sum())
    return ts

if NOAA_CSV.exists():
    try:
        noaa = pd.read_csv(NOAA_CSV, low_memory=False)
        esu_ts = build_esu_ts_from_noaa(noaa)
        if not esu_ts.empty:
            esu_ts.to_parquet(OUT_ESU_TS, index=False)
            info(f"esu_timeseries.parquet rows: {len(esu_ts)}")
        else:
            info("ESU time series: no rows after filtering.")
    except Exception as e:
        info(f"NOAA parse skipped: {e}")
else:
    info("NOAA CSV not found — skipping ESU time series.")

# ---------- 8) Dam events tidy layer ----------
events = []
if not all_dams.empty and "Year_Built" in all_dams.columns:
    keep_cols = [c for c in ["Dam_Name","Year_Built","ESA_Unit","Recovery Domain","Species","SpeciesGroup","SpeciesDetail","geometry"] if c in all_dams.columns]
    e = all_dams.dropna(subset=["Year_Built"])[keep_cols].copy()
    e["EventType"] = "Built"
    e = e.rename(columns={"Year_Built":"EventYear"})
    events.append(e)
if not dam_rm.empty and "Year_Removed" in dam_rm.columns:
    keep_cols = [c for c in ["Dam_Name","Year_Removed","ESA_Unit","Recovery Domain","Species","SpeciesGroup","SpeciesDetail","geometry"] if c in dam_rm.columns]
    e = dam_rm.dropna(subset=["Year_Removed"])[keep_cols].copy()
    e["EventType"] = "Removed"
    e = e.rename(columns={"Year_Removed":"EventYear"})
    events.append(e)
dam_events = gpd.GeoDataFrame(pd.concat(events, ignore_index=True), crs="EPSG:4326") if events else \
             gpd.GeoDataFrame(geometry=[], crs="EPSG:4326")

# ---------- 9) Grants “Recovery Domain” normalization/explode (optional) ----------
CANON_DOMAINS = {
    "Puget Sound",
    "Lower Columbia River",
    "Middle Columbia River",
    "Upper Columbia River",
    "Snake River",
    "Oregon Coast",
    "Willamette River",
    "Central Valley",
    "North-Central California Coast",
    "South-Central/Southern California Coast",
    "Southern Oregon/Northern California Coast",
    "Ozette Lake",
}
DOMAIN_ALIASES = {
    "ozette lake": "Ozette Lake",
    "puget sound": "Puget Sound",
    "snake river": "Snake River",
    "upper columbia river": "Upper Columbia River",
    "middle columbia river": "Middle Columbia River",
    "lower columbia river": "Lower Columbia River",
    "willamette river": "Willamette River",
    "oregon coast": "Oregon Coast",
    "n ca - s oregon": "Southern Oregon/Northern California Coast",
    "n central california coast": "North-Central California Coast",
    "s. california - s. central ca coast": "South-Central/Southern California Coast",
    "s california - s central ca coast": "South-Central/Southern California Coast",
}
def _canonize_token(tok: str) -> str | None:
    t = re.sub(r"\s+", " ", tok.strip().lower())
    t = re.sub(r"[;/]+", " ", t)
    if t in DOMAIN_ALIASES: return DOMAIN_ALIASES[t]
    for c in CANON_DOMAINS:
        if t == c.lower(): return c
    if "columbia" in t:
        if "lower" in t:  return "Lower Columbia River"
        if "middle" in t: return "Middle Columbia River"
        if "upper" in t:  return "Upper Columbia River"
    return None

def normalize_domains_cell(cell: str) -> list[str]:
    if not isinstance(cell, str) or not cell.strip(): return []
    parts = [p for p in cell.split(",") if p.strip()]
    out, seen = [], set()
    for p in parts:
        name = _canonize_token(p)
        if name and name not in seen:
            seen.add(name); out.append(name)
    return out

def explode_grants_domains(df: pd.DataFrame, col: str) -> pd.DataFrame:
    tmp = df.copy()
    tmp["_domains_list"] = tmp[col].apply(normalize_domains_cell)
    exploded = tmp.explode("_domains_list", ignore_index=True)
    exploded = exploded.rename(columns={"_domains_list": "Recovery Domain"})
    exploded = exploded.dropna(subset=["Recovery Domain"])
    return exploded

if GRANTS_CSV.exists():
    try:
        grants = pd.read_csv(GRANTS_CSV, encoding="cp1252")
        gcol = pick(grants, "RecoveryDomain", "GrantDomains", "Domains", "Domain")
        if gcol:
            grants_exploded = explode_grants_domains(grants, gcol)
            grants_exploded.to_csv(OUT_GRANTS_EXP, index=False)
            info(f"grants_domains_exploded.csv rows: {len(grants_exploded)}")
        else:
            info("grants.csv found but no domain column recognized — skipped.")
    except Exception as e:
        info(f"grants explode failed: {e}")
else:
    info("no grants.csv — skipping grants normalization.")

# ---------- 10) Write outputs ----------
if not all_dams.empty:
    all_dams.to_file(OUT_ALL_DAMS, driver="GeoJSON"); info(f"all_dams.geojson written")
if not dam_rm.empty:
    dam_rm.to_file(OUT_DAM_RM, driver="GeoJSON"); info(f"dam_removals.geojson written")
if 'dams_master' in locals() and not dams_master.empty:
    dams_master.to_file(OUT_MASTER, driver="GeoJSON"); info(f"dams_master.geojson written")
if 'dam_events' in locals() and not dam_events.empty:
    dam_events.to_file(OUT_DAM_EVENTS, driver="GeoJSON"); info(f"dam_events.geojson written")

info("Done.")
print("Wrote:",
      OUT_REC_DOM_GJ, OUT_ESU_GJ,
      OUT_ALL_DAMS if OUT_ALL_DAMS.exists() else "(no all_dams)",
      OUT_DAM_RM if OUT_DAM_RM.exists() else "(no dam_removals)",
      OUT_DAM_EVENTS if OUT_DAM_EVENTS.exists() else "(no dam_events)",
      OUT_MASTER if OUT_MASTER.exists() else "(no dams_master)",
      OUT_ESU_TS if OUT_ESU_TS.exists() else "(no ESU TS)",
      OUT_GRANTS_EXP if OUT_GRANTS_EXP.exists() else "(no grants exploded)",
      sep="\n - ")
