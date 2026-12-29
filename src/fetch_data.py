#!/usr/bin/env python3
"""Download real astronomical data for BL Cam and comparison SX Phe / delta Sct stars.

Sources queried:
  1. SIMBAD (coordinates & identifier resolution)
  2. Gaia DR3 TAP (astrometry, photometry, stellar parameters)
  3. MAST / TESS (TIC catalog metadata + SPOC/QLP light curve FITS files)
  4. IRSA / ZTF (g- and r-band light curves for BL Cam)

All downloaded files are hashed (SHA-256) and recorded in data/raw/manifest.json.
Missing or failed queries are logged explicitly rather than fabricated.
"""

from __future__ import annotations

import hashlib
import json
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
from astroquery.mast import Catalogs, Observations

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "raw"
TESS_DIR = RAW_DIR / "tess"
ZTF_DIR = RAW_DIR / "ztf"
GAIA_DIR = RAW_DIR / "gaia"

# Target and comparison SX Phoenicis / high-amplitude delta Scuti stars
TARGETS = [
    {"name": "BL Cam", "role": "target", "class": "SX Phe", "max_tess_files": 2},
    {"name": "SX Phe", "role": "comparison", "class": "SX Phe", "max_tess_files": 1},
    {"name": "CY Aqr", "role": "comparison", "class": "SX Phe", "max_tess_files": 1},
    {"name": "DY Peg", "role": "comparison", "class": "SX Phe", "max_tess_files": 1},
    {"name": "XX Cyg", "role": "comparison", "class": "SX Phe", "max_tess_files": 1},
    {"name": "AI Vel", "role": "comparison", "class": "HADS / delta Sct", "max_tess_files": 1},
]

GAIA_TAP_SYNC = "https://gea.esac.esa.int/tap-server/tap/sync"
ZTF_LC_API = "https://irsa.ipac.caltech.edu/cgi-bin/ZTF/nph_light_curves"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def record_file(manifest: dict, path: Path, source: str, url: str, target: str, notes: str = "") -> None:
    manifest["files"].append(
        {
            "path": str(path.relative_to(ROOT)),
            "target": target,
            "source": source,
            "url_or_query": url,
            "retrieved_at_utc": datetime.now(timezone.utc).isoformat(),
            "size_bytes": path.stat().st_size,
            "sha256": sha256_file(path),
            "notes": notes,
        }
    )


def resolve_tic_target(name: str, radius_deg: float = 0.005) -> dict | None:
    try:
        cat = Catalogs.query_object(name, radius=radius_deg, catalog="TIC")
        if cat is None or len(cat) == 0:
            return None
        df = cat.to_pandas().sort_values("Tmag", ascending=True)
        row = df.iloc[0]
        return {
            "name": name,
            "tic_id": int(row["ID"]),
            "ra_deg": float(row["ra"]),
            "dec_deg": float(row["dec"]),
            "Tmag": float(row["Tmag"]) if pd.notna(row["Tmag"]) else None,
            "contratio": float(row["contratio"]) if "contratio" in row and pd.notna(row["contratio"]) else None,
            "Teff_tic": float(row["Teff"]) if "Teff" in row and pd.notna(row["Teff"]) else None,
            "logg_tic": float(row["logg"]) if "logg" in row and pd.notna(row["logg"]) else None,
            "dstArcSec": float(row["dstArcSec"]) if "dstArcSec" in row and pd.notna(row["dstArcSec"]) else None,
            "GAIA_id": str(row["GAIA"]) if "GAIA" in row and pd.notna(row["GAIA"]) else None,
        }
    except Exception as exc:
        print(f"  MAST/TIC resolution error for {name}: {exc}")
        return None


def query_gaia_dr3(ra_deg: float, dec_deg: float, radius_deg: float = 0.01) -> tuple[pd.DataFrame | None, str]:
    adql = (
        "SELECT TOP 1 source_id, ra, dec, parallax, parallax_error, "
        "pmra, pmdec, phot_g_mean_mag, phot_bp_mean_mag, phot_rp_mean_mag, "
        "bp_rp, teff_gspphot, logg_gspphot, mh_gspphot, ruwe, radial_velocity, "
        "radial_velocity_error "
        "FROM gaiadr3.gaia_source "
        f"WHERE 1=CONTAINS(POINT('ICRS', ra, dec), CIRCLE('ICRS', {ra_deg:.7f}, {dec_deg:.7f}, {radius_deg:.5f})) "
        "ORDER BY phot_g_mean_mag ASC"
    )
    params = urllib.parse.urlencode(
        {"REQUEST": "doQuery", "LANG": "ADQL", "FORMAT": "csv", "QUERY": adql}
    )
    url = f"{GAIA_TAP_SYNC}?{params}"
    req = urllib.request.Request(url, headers={"User-Agent": "bl-cam-research/1.0"})
    with urllib.request.urlopen(req, timeout=45) as resp:
        text = resp.read().decode("utf-8")
    from io import StringIO
    df = pd.read_csv(StringIO(text))
    return (df if len(df) > 0 else None), url


def download_tess_lightcurves(target_info: dict, tic_id: int, manifest: dict) -> list[str]:
    slug = target_info["name"].lower().replace(" ", "_")
    max_files = target_info["max_tess_files"]
    downloaded_paths = []
    try:
        obs = Observations.query_criteria(
            target_name=str(tic_id),
            obs_collection="TESS",
            dataproduct_type="timeseries",
        )
        if obs is None or len(obs) == 0:
            print(f"  No TESS timeseries observations found for TIC {tic_id} ({target_info['name']})")
            return []

        # Save raw observation list count for limitations audit
        n_obs_total = len(obs)
        # Prefer SPOC 2-min cadence observations and limit product lookup to avoid timeouts
        df_obs = obs.to_pandas()
        spoc_mask = df_obs["provenance_name"].astype(str).str.upper() == "SPOC"
        if spoc_mask.any():
            df_obs_sel = df_obs[spoc_mask].sort_values("t_min").head(3)
        else:
            df_obs_sel = df_obs.sort_values("t_min").head(3)
        obs_sel = obs[[i in df_obs_sel.index for i in range(len(obs))]]

        prods = Observations.get_product_list(obs_sel)
        lc_mask = [
            ("LC" in str(p["productSubGroupDescription"]).upper() or "lc.fits" in str(p["productFilename"]).lower())
            and str(p["productFilename"]).lower().endswith(".fits")
            for p in prods
        ]
        lc_prods = prods[lc_mask]
        if len(lc_prods) == 0:
            print(f"  No light-curve FITS products found for TIC {tic_id} (n_obs_total={n_obs_total})")
            return []

        df_p = lc_prods.to_pandas()
        df_p["is_spoc"] = df_p["obs_id"].astype(str).str.contains("s0", case=False)
        df_p["is_fast"] = df_p["productFilename"].astype(str).str.contains("fast-lc", case=False)
        df_p = df_p.sort_values(["is_spoc", "is_fast", "productFilename"], ascending=[False, True, True])
        inv_path = TESS_DIR / f"{slug}_tic{tic_id}_available_products.csv"
        df_p[["obs_id", "productFilename", "size", "project", "productSubGroupDescription", "dataURI"]].to_csv(
            inv_path, index=False
        )
        record_file(
            manifest,
            inv_path,
            "MAST/TESS product inventory",
            f"astroquery.mast.Observations(target_name={tic_id}, obs_collection='TESS')",
            target_info["name"],
            f"{len(df_p)} sampled LC FITS products out of {n_obs_total} total TESS observations",
        )

        # Download up to max_files FITS files using MAST download URL directly
        selected = df_p.head(max_files)
        for _, row in selected.iterrows():
            fname = str(row["productFilename"])
            uri = str(row["dataURI"])
            out_path = TESS_DIR / f"{slug}_{fname}"
            url = f"https://mast.stsci.edu/api/v0.1/Download/file?uri={urllib.parse.quote(uri, safe='')}"
            if out_path.exists() and out_path.stat().st_size > 0:
                record_file(
                    manifest,
                    out_path,
                    "MAST/TESS",
                    url,
                    target_info["name"],
                    f"TIC {tic_id}, project={row.get('project', '')} (cached)",
                )
                downloaded_paths.append(str(out_path.relative_to(ROOT)))
                print(f"  Using cached {out_path.name} ({out_path.stat().st_size:,} bytes)")
                continue
            print(f"  Downloading {fname} ...")
            try:
                req = urllib.request.Request(url, headers={"User-Agent": "bl-cam-research/1.0"})
                with urllib.request.urlopen(req, timeout=60) as resp:
                    out_path.write_bytes(resp.read())
                record_file(
                    manifest,
                    out_path,
                    "MAST/TESS",
                    url,
                    target_info["name"],
                    f"TIC {tic_id}, project={row.get('project', '')}",
                )
                downloaded_paths.append(str(out_path.relative_to(ROOT)))
                print(f"    -> saved ({out_path.stat().st_size:,} bytes)")
            except Exception as exc:
                print(f"    ERROR downloading {fname}: {exc}")
                manifest["errors"].append({"target": target_info["name"], "source": "MAST/TESS", "url": url, "error": str(exc)})
    except Exception as exc:
        print(f"  MAST query error for {target_info['name']} (TIC {tic_id}): {exc}")
        manifest["errors"].append({"target": target_info["name"], "source": "MAST/TESS", "error": str(exc)})
    return downloaded_paths


def download_ztf_lightcurve(name: str, ra_deg: float, dec_deg: float, manifest: dict) -> None:
    slug = name.lower().replace(" ", "_")
    params = urllib.parse.urlencode(
        {
            "POS": f"CIRCLE {ra_deg:.6f} {dec_deg:.6f} 0.000833",  # 3 arcsec
            "BANDNAME": "g,r",
            "FORMAT": "CSV",
        }
    )
    url = f"{ZTF_LC_API}?{params}"
    out_path = ZTF_DIR / f"{slug}_ztf_gr.csv"
    print(f"Fetching ZTF g,r light curve for {name}: {url}")
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "bl-cam-research/1.0"})
        with urllib.request.urlopen(req, timeout=25) as resp:
            data = resp.read()
        out_path.write_bytes(data)
        record_file(manifest, out_path, "IRSA/ZTF", url, name, "ZTF g,r band light curve (3 arcsec cone)")
        print(f"  -> saved {out_path.name} ({len(data):,} bytes)")
    except Exception as exc:
        print(f"  ERROR fetching ZTF for {name}: {exc}")
        manifest["errors"].append({"target": name, "source": "IRSA/ZTF", "url": url, "error": str(exc)})


def main() -> None:
    for d in (RAW_DIR, TESS_DIR, ZTF_DIR, GAIA_DIR):
        d.mkdir(parents=True, exist_ok=True)

    manifest = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "targets": TARGETS,
        "files": [],
        "errors": [],
    }

    gaia_rows = []
    tic_rows = []

    for info in TARGETS:
        name = info["name"]
        print(f"\n=== Processing {name} ({info['role']}, {info['class']}) ===")
        tic = resolve_tic_target(name)
        if tic is None:
            manifest["errors"].append({"target": name, "source": "MAST/TIC", "error": "Could not resolve TIC target"})
            continue
        tic["role"] = info["role"]
        tic["var_class"] = info["class"]
        tic_rows.append(tic)
        print(
            f"  TIC {tic['tic_id']}: RA={tic['ra_deg']:.6f}, Dec={tic['dec_deg']:.6f}, "
            f"Tmag={tic['Tmag']}, contratio={tic['contratio']}"
        )

        # Gaia DR3
        try:
            gdf, gurl = query_gaia_dr3(tic["ra_deg"], tic["dec_deg"])
            if gdf is not None:
                row = gdf.iloc[0].to_dict()
                row["target_name"] = name
                row["role"] = info["role"]
                row["var_class"] = info["class"]
                row["tic_id"] = tic["tic_id"]
                gaia_rows.append(row)
                print(
                    f"  Gaia DR3: source_id={int(row['source_id'])}, G={row.get('phot_g_mean_mag')}, "
                    f"plx={row.get('parallax')} mas, RUWE={row.get('ruwe')}"
                )
            else:
                print(f"  Gaia DR3: no match found for {name}")
                manifest["errors"].append({"target": name, "source": "Gaia DR3", "url": gurl, "error": "No rows"})
        except Exception as exc:
            print(f"  Gaia DR3 error for {name}: {exc}")
            manifest["errors"].append({"target": name, "source": "Gaia DR3", "error": str(exc)})

        # TESS LC download
        download_tess_lightcurves(info, tic["tic_id"], manifest)

        # ZTF for BL Cam (primary target)
        if info["role"] == "target":
            download_ztf_lightcurve(name, tic["ra_deg"], tic["dec_deg"], manifest)

    # Save Gaia DR3 and TIC summary CSVs in data/raw/gaia/
    if gaia_rows:
        gaia_path = GAIA_DIR / "gaia_dr3_targets.csv"
        pd.DataFrame(gaia_rows).to_csv(gaia_path, index=False)
        record_file(
            manifest,
            gaia_path,
            "ESA Gaia DR3 TAP",
            GAIA_TAP_SYNC,
            "all_targets",
            f"Gaia DR3 parameters for {len(gaia_rows)} targets",
        )
    if tic_rows:
        tic_path = GAIA_DIR / "tic_metadata.csv"
        pd.DataFrame(tic_rows).to_csv(tic_path, index=False)
        record_file(
            manifest,
            tic_path,
            "MAST/TIC v8",
            "astroquery.mast.Catalogs.query_region(catalog='TIC')",
            "all_targets",
            f"TIC metadata & contamination ratios for {len(tic_rows)} targets",
        )

    manifest_path = RAW_DIR / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"\nDone. Wrote {len(manifest['files'])} file entries and {len(manifest['errors'])} errors to data/raw/manifest.json")


if __name__ == "__main__":
    main()
