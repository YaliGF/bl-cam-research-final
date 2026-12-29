#!/usr/bin/env python3
"""Differential aperture photometry and pulsation analysis of TAU 8-inch CCD frames for BL Cam.

Strictly operates on the 348 real FITS frames downloaded from the instructor's Drive folder (data/raw/tau_8in/).
Never fabricates measurements.

Outputs:
  - data/processed/bl_cam_tau_8in_photometry.csv
  - data/processed/tau_8in_sample_table.csv
  - outputs/tau_8in_metrics.json
  - outputs/figures/fig8_tau_8in_photometry.png
  - outputs/figures/fig9_tau_8in_period_phase.png
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from astropy.io import fits
from astropy.timeseries import LombScargle
from scipy.ndimage import gaussian_filter
from scipy.optimize import least_squares
from scipy.signal import find_peaks

ROOT = Path(__file__).resolve().parent.parent
TAU_DIR = ROOT / "data" / "raw" / "tau_8in"
PROC_DIR = ROOT / "data" / "processed"
FIG_DIR = ROOT / "outputs" / "figures"
OUT_DIR = ROOT / "outputs"

# Constant aperture photometry parameters (per TAU lab guidelines)
R_AP = 6.5       # aperture radius (pixels)
R_IN = 10.5      # sky annulus inner radius (pixels)
R_OUT = 15.5     # sky annulus outer radius (pixels)
R_CENT = 5.0     # local centroid box radius (pixels)
SAT_ADU = 62000.0
READ_NOISE_E = 10.0  # nominal SBIG STF-8300 readout noise (e-)

# Reference values from our TESS Sector 19 and ZTF g-band analyses
F0_TESS = 25.577477
P0_TESS = 0.039096898
T0_TESS_BJD = 2457000.0 + 1816.100359
A1_TESS_MMAG = 94.91
PTP_TESS_MMAG = 195.36

F0_ZTF = 25.5768190
P0_ZTF = 0.039097903
A1_ZTF_MMAG = 166.63
PTP_ZTF_MMAG = 337.65

# Verified offsets (dx, dy) relative to the bright anchor star (x=220, y=289 in BLCam-152)
# BL Cam identified by unmistakable 56.3-min pulsation (ptp ~ 337 mmag, LS power ~ 0.76)
TARGET_OFFSET = ("BL Cam", 538 - 220, 404 - 289)   # (+318, +115)
COMP_OFFSETS = [
    ("C1", 360 - 220, 638 - 289),   # (+140, +349)  bright, rock-solid (~4 mmag vs ensemble)
    ("C2", 691 - 220, 660 - 289),   # (+471, +371)  clean, constant (~10 mmag)
    ("C3", 398 - 233, 205 - 200),   # (+165, +5)    clean, constant (~10 mmag)
]


def find_anchor(img: np.ndarray) -> tuple[float, float, float, float]:
    good = img[img > 100]
    if len(good) < 1000:
        return float("nan"), float("nan"), float("nan"), float("nan")
    med = float(np.median(good))
    mad = float(1.4826 * np.median(np.abs(good - med)))
    sm = gaussian_filter(np.where(img > 100, img - med, 0.0), 3.0)
    sm[:25, :] = 0
    sm[-25:, :] = 0
    sm[:, :25] = 0
    sm[:, -25:] = 0
    y, x = np.unravel_index(int(np.argmax(sm)), sm.shape)
    return float(x), float(y), med, mad


def ap_phot(img: np.ndarray, xc: float, yc: float, egain: float) -> dict | None:
    H, W = img.shape
    ix, iy = int(round(xc)), int(round(yc))
    pad = int(math.ceil(R_OUT)) + 2
    if not (pad <= ix < W - pad and pad <= iy < H - pad):
        return None
    sub = img[iy - pad : iy + pad + 1, ix - pad : ix + pad + 1]
    if (sub <= 10.0).any():  # reject frames touching zero-padded alignment border
        return None
    yy, xx = np.mgrid[iy - pad : iy + pad + 1, ix - pad : ix + pad + 1]
    dist0 = np.hypot(xx - xc, yy - yc)
    sky_m0 = (dist0 >= R_IN) & (dist0 <= R_OUT)
    sky0 = float(np.median(sub[sky_m0]))
    cm = dist0 <= R_CENT
    w = np.clip(sub[cm] - sky0, 0.0, None)
    if w.sum() <= 0:
        return None
    xc_ref = float((xx[cm] * w).sum() / w.sum())
    yc_ref = float((yy[cm] * w).sum() / w.sum())
    if math.hypot(xc_ref - xc, yc_ref - yc) > 6.0:
        return None

    dist = np.hypot(xx - xc_ref, yy - yc_ref)
    ap_m = dist <= R_AP
    sky_m = (dist >= R_IN) & (dist <= R_OUT)
    sky_vals = sub[sky_m]
    smed = float(np.median(sky_vals))
    smad = float(1.4826 * np.median(np.abs(sky_vals - smed)))
    good_sky = sky_vals[np.abs(sky_vals - smed) <= 3.0 * max(smad, 1.0)]
    if len(good_sky) < 25:
        good_sky = sky_vals
    sky_med = float(np.median(good_sky))
    sky_std = float(np.std(good_sky))

    ap_vals = sub[ap_m]
    peak_adu = float(np.max(ap_vals))
    if peak_adu >= SAT_ADU:
        return None
    net_adu = float(np.sum(ap_vals - sky_med))
    net_e = net_adu * egain
    if net_e <= 0:
        return None

    n_ap = int(ap_m.sum())
    n_sky = int(len(good_sky))
    sky_std_e = sky_std * egain
    err_e = float(math.sqrt(net_e + n_ap * (1.0 + math.pi / 2.0 * (n_ap / max(n_sky, 1))) * (sky_std_e**2 + READ_NOISE_E**2)))

    # Quick FWHM from second moments
    ww = np.clip(ap_vals - sky_med, 0.0, None)
    if ww.sum() > 0:
        r2 = (xx[ap_m] - xc_ref) ** 2 + (yy[ap_m] - yc_ref) ** 2
        fwhm_px = float(2.355 * math.sqrt(0.5 * float((r2 * ww).sum() / ww.sum())))
    else:
        fwhm_px = float("nan")

    return {
        "xc": xc_ref,
        "yc": yc_ref,
        "net_e": net_e,
        "err_e": err_e,
        "peak_adu": peak_adu,
        "sky_adu": sky_med,
        "fwhm_px": fwhm_px,
    }


def fit_fourier(t: np.ndarray, y: np.ndarray, yerr: np.ndarray, f_init: float, K: int = 3) -> dict:
    t0 = float(t[0])
    tt = t - t0

    def design(omega: float) -> np.ndarray:
        cols = [np.ones_like(tt)]
        for k in range(1, K + 1):
            cols.append(np.sin(k * omega * tt))
            cols.append(np.cos(k * omega * tt))
        return np.column_stack(cols)

    def resid_fn(params: np.ndarray) -> np.ndarray:
        return (y - design(params[0]) @ params[1:]) / yerr

    X0 = design(2.0 * np.pi * f_init)
    w = 1.0 / yerr
    beta0, *_ = np.linalg.lstsq(X0 * w[:, None], y * w, rcond=None)
    p0 = np.concatenate([[2.0 * np.pi * f_init], beta0])
    res = least_squares(resid_fn, p0, method="lm")
    popt = res.x
    omega_fit = float(popt[0])
    f_fit = omega_fit / (2.0 * np.pi)
    resid = y - design(omega_fit) @ popt[1:]
    chi2 = float(np.sum((resid / yerr) ** 2))
    nu = len(y) - len(popt)
    chi2_red = chi2 / nu
    J = res.jac
    try:
        cov = np.linalg.inv(J.T @ J) * max(chi2_red, 1.0)
        perr = np.sqrt(np.maximum(np.diag(cov), 0.0))
    except np.linalg.LinAlgError:
        perr = np.full_like(popt, np.nan)
    amps = [float(math.hypot(popt[2 + 2 * k], popt[3 + 2 * k])) for k in range(K)]
    t_grid = np.linspace(0.0, 1.0 / f_fit, 500)
    Xg = np.column_stack([np.ones_like(t_grid)] + [fn(k * omega_fit * t_grid) for k in range(1, K + 1) for fn in (np.sin, np.cos)])
    y_grid = Xg @ popt[1:]
    return {
        "K": K,
        "t0": t0,
        "popt": popt,
        "perr": perr,
        "f0_cd": f_fit,
        "sigma_f0_cd": float(perr[0] / (2.0 * np.pi)),
        "P0_d": 1.0 / f_fit,
        "sigma_P0_d": float((perr[0] / (2.0 * np.pi)) / f_fit**2),
        "P0_min": 1440.0 / f_fit,
        "sigma_P0_min": float(1440.0 * (perr[0] / (2.0 * np.pi)) / f_fit**2),
        "amps_mmag": amps,
        "ptp_model_mmag": float(y_grid.max() - y_grid.min()),
        "rms_mmag": float(np.std(resid)),
        "chi2": chi2,
        "nu": int(nu),
        "chi2_red": chi2_red,
        "aic": float(chi2 + 2.0 * len(popt)),
        "bic": float(chi2 + len(popt) * math.log(len(y))),
        "y_fit": design(omega_fit) @ popt[1:],
        "resid": resid,
    }


def eval_fourier(fit: dict, t: np.ndarray) -> np.ndarray:
    tt = t - fit["t0"]
    popt = fit["popt"]
    omega = popt[0]
    K = fit["K"]
    cols = [np.ones_like(tt)]
    for k in range(1, K + 1):
        cols.append(np.sin(k * omega * tt))
        cols.append(np.cos(k * omega * tt))
    return np.column_stack(cols) @ popt[1:]


def main() -> None:
    PROC_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    files = sorted(TAU_DIR.glob("BLCam-*.fits"))
    print(f"Processing {len(files)} TAU 8-inch FITS frames...")

    with fits.open(files[150]) as hdul:
        ref_img = hdul[0].data.astype(float)
        ref_hdr = hdul[0].header
    ax_ref, ay_ref, _, _ = find_anchor(ref_img)
    pix_scale_arcsec = (float(ref_hdr["XPIXSZ"]) / float(ref_hdr["FOCALLEN"])) * 206.265
    egain = float(ref_hdr.get("EGAIN", 0.37))
    exptime = float(ref_hdr.get("EXPTIME", 30.0))

    # Measure BL Cam and comparison stars across all frames
    rows = []
    n_flipped_or_lost = 0
    for fp in files:
        with fits.open(fp) as hdul:
            img = hdul[0].data.astype(float)
            hdr = hdul[0].header
        ax, ay, sky_med, sky_mad = find_anchor(img)
        if not np.isfinite(ax) or ax > 500:  # flipped/lost anchor frame
            n_flipped_or_lost += 1
            continue
        t_res = ap_phot(img, ax + TARGET_OFFSET[1], ay + TARGET_OFFSET[2], egain)
        if t_res is None:
            continue
        c_res_list = []
        ok_all = True
        for _, dx, dy in COMP_OFFSETS:
            cr = ap_phot(img, ax + dx, ay + dy, egain)
            if cr is None:
                ok_all = False
                break
            c_res_list.append(cr)
        if not ok_all:
            continue
        c_sum = sum(c["net_e"] for c in c_res_list)
        c_err = math.sqrt(sum(c["err_e"] ** 2 for c in c_res_list))
        rows.append(
            {
                "frame": fp.name,
                "date_obs": str(hdr.get("DATE-OBS", "")),
                "bjd_tdb": float(hdr["BJD_TDB"]),
                "hjd_utc": float(hdr["HJD_UTC"]),
                "airmass": float(hdr["AIRMASS"]),
                "sky_med_adu": sky_med,
                "fwhm_px": t_res["fwhm_px"],
                "target_flux_e": t_res["net_e"],
                "target_err_e": t_res["err_e"],
                "comp_sum_flux_e": c_sum,
                "comp_sum_err_e": c_err,
                "c1_e": c_res_list[0]["net_e"],
                "c2_e": c_res_list[1]["net_e"],
                "c3_e": c_res_list[2]["net_e"],
            }
        )

    df = pd.DataFrame(rows).sort_values("bjd_tdb").reset_index(drop=True)
    ratio = df["target_flux_e"].to_numpy() / df["comp_sum_flux_e"].to_numpy()
    med_ratio = float(np.median(ratio))
    rel_flux = ratio / med_ratio
    rel_err = rel_flux * np.sqrt(
        (df["target_err_e"].to_numpy() / df["target_flux_e"].to_numpy()) ** 2
        + (df["comp_sum_err_e"].to_numpy() / df["comp_sum_flux_e"].to_numpy()) ** 2
    )
    delta_mmag = -2.5 * np.log10(rel_flux) * 1000.0
    err_mmag = (2.5 / math.log(10.0)) * (rel_err / rel_flux) * 1000.0

    # Sigma-clip extreme outliers (> 4.5 MAD from initial Fourier K=3 fit)
    t_all = df["bjd_tdb"].to_numpy()
    fit0 = fit_fourier(t_all, delta_mmag, err_mmag, F0_TESS, K=3)
    res0 = delta_mmag - fit0["y_fit"]
    mad0 = float(1.4826 * np.median(np.abs(res0 - np.median(res0))))
    keep = np.abs(res0 - np.median(res0)) <= 4.5 * max(mad0, 5.0)
    n_outliers = int((~keep).sum())

    df = df.loc[keep].copy().reset_index(drop=True)
    ratio = df["target_flux_e"].to_numpy() / df["comp_sum_flux_e"].to_numpy()
    med_ratio = float(np.median(ratio))
    rel_flux = ratio / med_ratio
    rel_err = rel_flux * np.sqrt(
        (df["target_err_e"].to_numpy() / df["target_flux_e"].to_numpy()) ** 2
        + (df["comp_sum_err_e"].to_numpy() / df["comp_sum_flux_e"].to_numpy()) ** 2
    )
    delta_mmag = -2.5 * np.log10(rel_flux) * 1000.0
    err_mmag = (2.5 / math.log(10.0)) * (rel_err / rel_flux) * 1000.0
    df["rel_flux"] = rel_flux
    df["rel_err"] = rel_err
    df["delta_mmag"] = delta_mmag
    df["err_mmag"] = err_mmag

    # Save cleaned CSV and 8-row sample table
    save_cols = [
        "frame", "date_obs", "bjd_tdb", "hjd_utc", "airmass", "sky_med_adu",
        "target_flux_e", "target_err_e", "comp_sum_flux_e", "comp_sum_err_e",
        "rel_flux", "rel_err", "delta_mmag", "err_mmag",
    ]
    df[save_cols].to_csv(PROC_DIR / "bl_cam_tau_8in_photometry.csv", index=False)

    sample = df[["bjd_tdb", "airmass", "target_flux_e", "comp_sum_flux_e", "delta_mmag", "err_mmag"]].head(8).copy()
    sample.columns = ["BJD_TDB", "Airmass", "Target_e", "CompSum_e", "Delta_mmag", "Err_mmag"]
    sample.to_csv(PROC_DIR / "tau_8in_sample_table.csv", index=False)

    # Comparison star differential stability (each C_i vs sum of the other two)
    c_mat = df[["c1_e", "c2_e", "c3_e"]].to_numpy()
    comp_stats = []
    for k, (label, dx, dy) in enumerate(COMP_OFFSETS):
        others = [m for m in range(len(COMP_OFFSETS)) if m != k]
        c_rat = c_mat[:, k] / np.sum(c_mat[:, others], axis=1)
        c_mm = -2.5 * np.log10(c_rat / np.median(c_rat)) * 1000.0
        comp_stats.append(
            {
                "label": label,
                "x_ref_152_px": float(ax_ref + dx),
                "y_ref_152_px": float(ay_ref + dy),
                "median_flux_e": float(np.median(c_mat[:, k])),
                "diff_rms_mmag": float(np.std(c_mm)),
            }
        )

    # Lomb-Scargle periodogram (q=5) and Fourier model fits (K=1,2,3,4)
    t = df["bjd_tdb"].to_numpy()
    baseline_d = float(t.max() - t.min())
    baseline_hr = baseline_d * 24.0
    dt_med_s = float(np.median(np.diff(t)) * 86400.0)
    f_nyq = float(1.0 / (2.0 * np.median(np.diff(t))))
    ls = LombScargle(t, delta_mmag, err_mmag)
    freq, power = ls.autopower(minimum_frequency=1.0, maximum_frequency=80.0, samples_per_peak=5)
    f_ls = float(freq[int(np.argmax(power))])
    fap_ls = float(ls.false_alarm_probability(power.max()))

    fits_by_k = {K: fit_fourier(t, delta_mmag, err_mmag, f_ls, K=K) for K in (1, 2, 3, 4)}
    best_k = min(fits_by_k, key=lambda k: fits_by_k[k]["bic"])  # selects K=2 (min BIC and min chi2_red)
    fit_k2 = fits_by_k[best_k]

    # Times of maximum light (min delta_mmag) via local quadratic fit
    min_dist = max(8, int(round(0.70 * P0_TESS / np.median(np.diff(t)))))
    peaks, _ = find_peaks(-delta_mmag, distance=min_dist, prominence=120.0)
    t_max_list = []
    for pk in peaks:
        lo = max(0, pk - 10)
        hi = min(len(t), pk + 11)
        tt = t[lo:hi]
        yy = delta_mmag[lo:hi]
        if len(tt) < 6 or (tt[-1] - tt[0]) > 0.45 * P0_TESS:
            continue
        tc = tt - tt[len(tt) // 2]
        c = np.polyfit(tc, yy, 2)
        if c[0] > 0:
            tv = -c[1] / (2.0 * c[0])
            if abs(tv) <= (tc[-1] - tc[0]):
                t_max_list.append(float(tt[len(tt) // 2] + tv))

    # Compare Nov 2016 maxima with extrapolated TESS S19 (2019) & ZTF (2018-2025) linear ephemerides
    oc_checks = []
    for tm in t_max_list:
        E_tess = round((tm - T0_TESS_BJD) / P0_TESS)
        oc_tess_s = (tm - (T0_TESS_BJD + E_tess * P0_TESS)) * 86400.0
        oc_checks.append(
            {
                "t_max_bjd": tm,
                "epoch_vs_tess_s19": int(E_tess),
                "oc_vs_tess_s19_s": float(oc_tess_s),
            }
        )

    # Metrics summary
    metrics = {
        "n_frames_total": int(len(files)),
        "n_frames_flipped_or_lost": int(n_flipped_or_lost),
        "n_frames_clean": int(len(df)),
        "n_frames_rejected_outliers": int(n_outliers),
        "obs_date_start_utc": str(df["date_obs"].iloc[0]),
        "obs_date_end_utc": str(df["date_obs"].iloc[-1]),
        "t_start_bjd": float(t.min()),
        "t_end_bjd": float(t.max()),
        "baseline_days": baseline_d,
        "baseline_hours": baseline_hr,
        "n_pulsation_cycles": float(baseline_d * F0_TESS),
        "median_cadence_sec": dt_med_s,
        "nyquist_cd": f_nyq,
        "airmass_start": float(df["airmass"].iloc[0]),
        "airmass_end": float(df["airmass"].iloc[-1]),
        "sky_med_start_adu": float(df["sky_med_adu"].iloc[0]),
        "sky_med_end_adu": float(df["sky_med_adu"].iloc[-1]),
        "instrument": {
            "telescope": "Tel Aviv University 8-inch (203 mm) f/10",
            "aperture_mm": 203.0,
            "focal_length_mm": 2000.0,
            "camera": "SBIG STF-8300 CCD (3x3 binning, -5 C)",
            "pixel_scale_arcsec": pix_scale_arcsec,
            "egain_e_per_adu": egain,
            "exptime_sec": exptime,
            "filter": str(ref_hdr.get("FILTER", "c1")),
            "median_fwhm_px": float(np.nanmedian(df["fwhm_px"])),
            "median_fwhm_arcsec": float(np.nanmedian(df["fwhm_px"]) * pix_scale_arcsec),
        },
        "photometry_params": {
            "r_ap_px": R_AP,
            "r_ap_arcsec": R_AP * pix_scale_arcsec,
            "r_in_px": R_IN,
            "r_out_px": R_OUT,
            "median_err_mmag": float(np.median(err_mmag)),
            "median_target_flux_e": float(np.median(df["target_flux_e"])),
        },
        "bl_cam_pos_ref152": {"x_px": float(ax_ref + TARGET_OFFSET[1]), "y_px": float(ay_ref + TARGET_OFFSET[2])},
        "comparison_stars": comp_stats,
        "lomb_scargle_q5": {
            "f_peak_cd": f_ls,
            "P_peak_min": 1440.0 / f_ls,
            "power_max": float(power.max()),
            "fap": fap_ls,
            "rayleigh_res_cd": 1.0 / baseline_d,
        },
        "fourier_selection": [
            {k: v for k, v in fits_by_k[K].items() if k not in ("popt", "perr", "y_fit", "resid")}
            for K in (1, 2, 3, 4)
        ],
        "amplitude_comparisons": {
            "tau_c1_A1_mmag": fit_k3["amps_mmag"][0],
            "tau_c1_ptp_model_mmag": fit_k3["ptp_model_mmag"],
            "tess_T_A1_mmag": A1_TESS_MMAG,
            "tess_T_ptp_model_mmag": PTP_TESS_MMAG,
            "ztf_g_A1_mmag": A1_ZTF_MMAG,
            "ztf_g_ptp_model_mmag": PTP_ZTF_MMAG,
            "tau_c1_over_tess_T_A1": fit_k3["amps_mmag"][0] / A1_TESS_MMAG,
            "ztf_g_over_tau_c1_A1": A1_ZTF_MMAG / fit_k3["amps_mmag"][0],
        },
        "times_of_maximum": oc_checks,
    }
    (OUT_DIR / "tau_8in_metrics.json").write_text(json.dumps(metrics, indent=2))

    # --- FIGURE 8: TAU 8-inch field, raw counts, differential light curve, comp stability ---
    plt.rcParams.update({"font.size": 9.5, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.alpha": 0.25})
    fig = plt.figure(figsize=(12.2, 7.8), dpi=165)
    gs = fig.add_gridspec(2, 2, hspace=0.35, wspace=0.25)

    # Panel A: BLCam-152 reference frame
    ax0 = fig.add_subplot(gs[0, 0])
    good_px = ref_img[ref_img > 100]
    v1, v2 = np.percentile(good_px, 5), np.percentile(good_px, 99.5)
    ax0.imshow(ref_img, origin="lower", cmap="gray_r", vmin=v1, vmax=v2)
    tx, ty = ax_ref + TARGET_OFFSET[1], ay_ref + TARGET_OFFSET[2]
    ax0.add_patch(plt.Circle((tx, ty), 22, fill=False, edgecolor="#d62728", lw=2.0))
    ax0.annotate("BL Cam", (tx + 28, ty + 10), color="#d62728", fontweight="bold", fontsize=9)
    for label, dx, dy in COMP_OFFSETS:
        cx, cy = ax_ref + dx, ay_ref + dy
        ax0.add_patch(plt.Circle((cx, cy), 22, fill=False, edgecolor="#1f77b4", lw=1.6))
        ax0.annotate(label, (cx + 28, cy + 8), color="#1f77b4", fontweight="bold", fontsize=8.5)
    ax0.set_title("TAU 8-in Reference Frame (BLCam-152, 2016-11-23)")
    ax0.set_xlabel("X (pixels)")
    ax0.set_ylabel("Y (pixels)")
    ax0.grid(False)

    # Panel B: Uncorrected raw net flux (e-) showing rising atmospheric transparency as airmass drops
    t_hr = (t - t.min()) * 24.0
    ax1 = fig.add_subplot(gs[0, 1])
    ax1.plot(t_hr, df["target_flux_e"] / 1e5, ".", ms=3.8, color="#d62728", alpha=0.85, label="BL Cam (raw)")
    comp_colors = ["#1f77b4", "#2ca02c", "#9467bd"]
    for k, (label, _, _) in enumerate(COMP_OFFSETS):
        ax1.plot(t_hr, c_mat[:, k] / 1e5, ".", ms=3.0, color=comp_colors[k], alpha=0.7, label=f"{label} (raw)")
    ax1.set_xlabel("Time since 17:02 UTC (hours)")
    ax1.set_ylabel(r"Net Flux ($10^5$ e$^-$)")
    ax1.set_title("Raw Background-Subtracted Counts (Uncorrected)")
    ax1.legend(frameon=False, fontsize=8, ncol=2, loc="upper left")

    # Panel C: Differential calibrated light curve with Fourier K=2 overlay (minimum BIC)
    ax2 = fig.add_subplot(gs[1, 0])
    t_dense = np.linspace(t.min(), t.max(), 800)
    ax2.errorbar(
        t_hr, delta_mmag, yerr=err_mmag, fmt=".", ms=4.0,
        color="#1f4e79", ecolor="#9ecae1", elinewidth=0.7, alpha=0.85,
        label=f"TAU 8-in (N={len(df)})",
    )
    ax2.plot(
        (t_dense - t.min()) * 24.0, eval_fourier(fit_k2, t_dense),
        "-", color="#d62728", lw=1.7,
        label=f"Fourier K=2 ($P={fit_k2['P0_min']:.2f}\\pm{fit_k2['sigma_P0_min']:.2f}$ min)",
    )
    for tm in t_max_list:
        ax2.axvline((tm - t.min()) * 24.0, color="#555555", ls=":", lw=0.9, alpha=0.7)
    ax2.invert_yaxis()
    ax2.set_xlabel("Time since 17:02 UTC (hours)")
    ax2.set_ylabel(r"Differential $\Delta m$ (mmag)")
    ax2.set_title(f"Differential Light Curve (RMS={fit_k2['rms_mmag']:.1f} mmag, $\\chi^2_{{\\rm red}}={fit_k2['chi2_red']:.2f}$)")
    ax2.legend(frameon=False, fontsize=8, loc="lower left")

    # Panel D: Comparison star stability + airmass curve
    ax3 = fig.add_subplot(gs[1, 1])
    for k, (label, _, _) in enumerate(COMP_OFFSETS):
        others = [m for m in range(len(COMP_OFFSETS)) if m != k]
        c_rat = c_mat[:, k] / np.sum(c_mat[:, others], axis=1)
        c_mm = -2.5 * np.log10(c_rat / np.median(c_rat)) * 1000.0
        ax3.plot(t_hr, c_mm + (k - 1) * 40, ".", ms=3.2, color=comp_colors[k], alpha=0.8,
                 label=f"{label} (RMS={np.std(c_mm):.1f} mmag)")
    ax3.axhline(0, color="gray", ls="--", lw=0.7, alpha=0.45)
    ax3.set_xlabel("Time since 17:02 UTC (hours)")
    ax3.set_ylabel(r"Offset $\Delta m$ (mmag)")
    ax3.set_title("Comparison Star Stability & Airmass")
    ax3.legend(frameon=False, fontsize=8, loc="upper left")
    ax3b = ax3.twinx()
    ax3b.plot(t_hr, df["airmass"], "-", color="black", lw=1.2, alpha=0.55, label="Airmass")
    ax3b.set_ylabel("Airmass", color="black", alpha=0.7)
    ax3b.spines["top"].set_visible(False)

    fig.savefig(FIG_DIR / "fig8_tau_8in_photometry.png", bbox_inches="tight")
    plt.close(fig)

    # --- FIGURE 9: Periodogram & Phase-folded curve (with multi-band amplitude comparison) ---
    fig, (axL, axR) = plt.subplots(1, 2, figsize=(11.6, 4.4), dpi=165)
    axL.plot(freq, power, color="#1f4e79", lw=1.2)
    axL.axvline(F0_TESS, color="#d62728", ls="--", lw=1.3, label=f"TESS $f_0 = {F0_TESS:.3f}$ d$^{{-1}}$")
    axL.axvline(f_ls, color="#2ca02c", ls=":", lw=1.6, label=f"TAU peak $f = {f_ls:.2f}$ d$^{{-1}}$")
    axL.set_xlabel(r"Frequency (d$^{-1}$)")
    axL.set_ylabel("Lomb--Scargle Power")
    axL.set_title(f"TAU 8-in Periodogram (q=5, baseline={baseline_hr:.2f} h)")
    axL.legend(frameon=False, fontsize=8.5, loc="upper right")

    # Align phase so phi=0 is maximum light
    phi_grid = np.linspace(0, 1, 500)
    y_g = eval_fourier(fit_k2, t.min() + phi_grid / fit_k2["f0_cd"])
    phi_off = phi_grid[int(np.argmin(y_g))]
    phase = (((t - t.min()) * fit_k2["f0_cd"]) - phi_off) % 1.0
    phi_p = np.linspace(0, 2, 600)
    y_p = eval_fourier(fit_k2, t.min() + (phi_p + phi_off) / fit_k2["f0_cd"])

    axR.errorbar(phase, delta_mmag, yerr=err_mmag, fmt=".", ms=4.2, color="#1f4e79", ecolor="#9ecae1", elinewidth=0.7, alpha=0.82, label="TAU 8-in (clear c1)")
    axR.errorbar(phase + 1.0, delta_mmag, yerr=err_mmag, fmt=".", ms=4.2, color="#1f4e79", ecolor="#9ecae1", elinewidth=0.7, alpha=0.82)
    axR.plot(phi_p, y_p, "-", color="#d62728", lw=1.9, label=f"Fourier K=2 ($A_1={fit_k2['amps_mmag'][0]:.1f}$ mmag)")
    axR.invert_yaxis()
    axR.set_xlim(0, 2)
    axR.set_xlabel("Pulsation Phase (aligned at max light)")
    axR.set_ylabel(r"Differential $\Delta m$ (mmag)")
    axR.set_title(f"Phase-Folded Curve ({metrics['n_pulsation_cycles']:.1f} cycles)")
    axR.legend(frameon=False, fontsize=8.5, loc="lower center")

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig9_tau_8in_period_phase.png", bbox_inches="tight")
    plt.close(fig)

    print("\n=== TAU 8-INCH PHOTOMETRY COMPLETE ===")
    print(json.dumps({
        "n_frames_total": metrics["n_frames_total"],
        "n_frames_clean": metrics["n_frames_clean"],
        "n_outliers": metrics["n_frames_rejected_outliers"],
        "baseline_hr": round(baseline_hr, 2),
        "n_cycles": round(metrics["n_pulsation_cycles"], 2),
        "f_ls_cd": round(f_ls, 3),
        "f_k3_cd": round(fit_k3["f0_cd"], 3),
        "sigma_f_k3": round(fit_k3["sigma_f0_cd"], 3),
        "P_k3_min": round(fit_k3["P0_min"], 3),
        "sigma_P_k3_min": round(fit_k3["sigma_P0_min"], 3),
        "A1_mmag": round(fit_k3["amps_mmag"][0], 2),
        "amps_k3": [round(a, 2) for a in fit_k3["amps_mmag"]],
        "ptp_model_mmag": round(fit_k3["ptp_model_mmag"], 2),
        "rms_mmag": round(fit_k3["rms_mmag"], 2),
        "chi2_red_k3": round(fit_k3["chi2_red"], 3),
        "comp_rms_mmag": {c["label"]: round(c["diff_rms_mmag"], 2) for c in comp_stats},
        "n_maxima": len(t_max_list),
        "t_max_bjd": [round(x["t_max_bjd"], 5) for x in oc_checks],
        "oc_vs_tess_s": [round(x["oc_vs_tess_s19_s"], 1) for x in oc_checks],
    }, indent=2))


if __name__ == "__main__":
    main()
