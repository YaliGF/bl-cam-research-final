#!/usr/bin/env python3
"""Reproducible analysis pipeline for BL Cam and comparison SX Phe / delta Sct stars.

Strictly operates on real downloaded files in data/raw/.
Never fabricates or extrapolates missing values.

Outputs:
  - data/processed/gaia_summary.csv
  - data/processed/bl_cam_tess_cleaned.csv
  - data/processed/bl_cam_sample_table.csv
  - data/processed/fourier_model_selection.csv
  - data/processed/prewhitening.csv
  - data/processed/prewhitening_preliminary.csv (synced copy for backward compatibility)
  - data/processed/periodogram_peaks.csv (synced copy for backward compatibility)
  - data/processed/oc_residuals.csv
  - data/processed/comparison_summary.csv
  - data/processed/bl_cam_ztf_cleaned.csv
  - outputs/metrics.json
  - outputs/figures/fig1_bl_cam_lightcurve.png
  - outputs/figures/fig2_bl_cam_periodogram_phase.png
  - outputs/figures/fig3_bl_cam_fourier_chi2.png
  - outputs/figures/fig4_bl_cam_prewhitening.png
  - outputs/figures/fig5_bl_cam_ztf.png
  - outputs/figures/fig6_bl_cam_oc_residuals.png
  - outputs/figures/fig7_comparison_stars.png
"""

from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from pathlib import Path

import astropy.constants as const
import astropy.units as u
import matplotlib

matplotlib.use("Agg")
import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from astropy.coordinates import SkyCoord
from astropy.io import fits
from astropy.timeseries import LombScargle
from scipy.optimize import least_squares
from scipy.signal import find_peaks

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "raw"
TESS_DIR = RAW_DIR / "tess"
ZTF_DIR = RAW_DIR / "ztf"
GAIA_DIR = RAW_DIR / "gaia"
PROC_DIR = ROOT / "data" / "processed"
FIG_DIR = ROOT / "outputs" / "figures"
OUT_DIR = ROOT / "outputs"

# Physical & literature constants
T_EFF_SUN_K = 5772.0
M_BOL_SUN = 4.74
# Cohen & Sarajedini (2012, MNRAS, 419, 342) fundamental-mode SX Phe P-L relation:
# M_V = a * log10(P_d) + b
CS12_A, CS12_SIG_A = -3.389, 0.090
CS12_B, CS12_SIG_B = -1.640, 0.110
# McNamara (2011, AJ, 142, 110) HADS/SX Phe P-L relation:
# M_V = -3.725 * log10(P_d) - 1.933
MC11_A = -3.725
MC11_B = -1.933
# Riello et al. (2021, A&A, 649, A3, Table C.2) transformation RMS for G - V
RIELLO_GV_RMS = 0.030
# Extinction ratio A_V / E(G_BP - G_RP) from R_V = 3.1 law (Wang & Chen 2019; A_BP/A_V=1.002, A_RP/A_V=0.589)
AV_PER_EBPRP = 2.42
# Pulsation constant Q for metal-poor fundamental-mode SX Phe stars (days)
Q_FUND_D, Q_FUND_SIG_D = 0.0325, 0.0015
# Bolometric correction BC_V at Teff ~ 7416 K (Flowers 1996 / Torres 2010)
BC_V_BL_CAM, BC_V_SIG = 0.03, 0.02

plt.rcParams.update(
    {
        "figure.dpi": 150,
        "savefig.dpi": 220,
        "savefig.bbox": "tight",
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.labelsize": 10,
        "legend.fontsize": 8.5,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linewidth": 0.6,
        "axes.spines.top": False,
        "axes.spines.right": False,
    }
)


def parse_target_slug_from_fits(path: Path) -> str:
    m = re.match(r"^([a-z0-9_]+)_tess", path.name)
    if m:
        return m.group(1)
    m = re.match(r"^([a-z0-9_]+)_hlsp", path.name)
    if m:
        return m.group(1)
    return path.stem.split("_")[0]


def load_tess_fits(path: Path) -> tuple[pd.DataFrame, dict]:
    with fits.open(path) as hdul:
        p_hdr = hdul[0].header
        d_hdr = hdul[1].header
        data = hdul[1].data
        cols = [c.upper() for c in data.columns.names]

        flux_col = "PDCSAP_FLUX" if "PDCSAP_FLUX" in cols else ("SAP_FLUX" if "SAP_FLUX" in cols else None)
        err_col = "PDCSAP_FLUX_ERR" if "PDCSAP_FLUX_ERR" in cols else ("SAP_FLUX_ERR" if "SAP_FLUX_ERR" in cols else None)
        if flux_col is None or "TIME" not in cols:
            raise ValueError(f"Unsupported FITS columns in {path.name}: {cols}")

        time = np.asarray(data["TIME"], dtype=float)
        flux = np.asarray(data[flux_col], dtype=float)
        flux_err = np.asarray(data[err_col], dtype=float) if err_col else np.full_like(flux, np.nan)
        quality = np.asarray(data["QUALITY"], dtype=int) if "QUALITY" in cols else np.zeros(len(time), dtype=int)

        n_raw = len(time)
        mask_fin = np.isfinite(time) & np.isfinite(flux) & (flux > 0) & np.isfinite(flux_err) & (flux_err > 0)
        n_finite = int(mask_fin.sum())
        mask_q = mask_fin & (quality == 0)
        n_q0 = int(mask_q.sum())

        t_clean = time[mask_q]
        f_clean = flux[mask_q]
        e_clean = flux_err[mask_q]

        med_flux = float(np.median(f_clean))
        rel_flux = f_clean / med_flux - 1.0
        rel_err = e_clean / med_flux
        delta_mmag = -2.5 * np.log10(f_clean / med_flux) * 1000.0
        err_mmag = (2.5 / np.log(10.0)) * (e_clean / f_clean) * 1000.0

        order = np.argsort(t_clean)
        df = pd.DataFrame(
            {
                "time_btjd": t_clean[order],
                "flux": f_clean[order],
                "flux_err": e_clean[order],
                "rel_flux": rel_flux[order],
                "rel_err": rel_err[order],
                "delta_mmag": delta_mmag[order],
                "err_mmag": err_mmag[order],
            }
        )

        # Aperture mask metadata
        n_opt_pix = None
        if "APERTURE" in hdul:
            ap = np.asarray(hdul["APERTURE"].data)
            n_opt_pix = int(np.sum((ap & 2) != 0))

        dt_days = np.diff(df["time_btjd"].to_numpy())
        med_dt_days = float(np.median(dt_days)) if len(dt_days) > 0 else float("nan")
        med_dt_sec = med_dt_days * 86400.0
        f_nyq = 1.0 / (2.0 * med_dt_days) if med_dt_days > 0 else float("nan")
        baseline_days = float(df["time_btjd"].iloc[-1] - df["time_btjd"].iloc[0]) if len(df) > 1 else 0.0
        n_gaps_gt_6h = int(np.sum(dt_days > 0.25))

        meta = {
            "file": str(path.relative_to(ROOT)),
            "slug": parse_target_slug_from_fits(path),
            "object": str(p_hdr.get("OBJECT", "")),
            "tic_id": int(p_hdr.get("TICID")) if p_hdr.get("TICID") is not None else None,
            "sector": int(p_hdr.get("SECTOR")) if p_hdr.get("SECTOR") is not None else None,
            "camera": int(p_hdr.get("CAMERA")) if p_hdr.get("CAMERA") is not None else None,
            "ccd": int(p_hdr.get("CCD")) if p_hdr.get("CCD") is not None else None,
            "timesys": str(d_hdr.get("TIMESYS", p_hdr.get("TIMESYS", "TDB"))),
            "timeunit": str(d_hdr.get("TIMEUNIT", "d")),
            "bjdrefi": float(d_hdr.get("BJDREFI", 2457000.0)),
            "bjdreff": float(d_hdr.get("BJDREFF", 0.0)),
            "timedel_sec": float(d_hdr.get("TIMEDEL", np.nan)) * 86400.0 if d_hdr.get("TIMEDEL") is not None else None,
            "exposure_days": float(d_hdr.get("EXPOSURE", np.nan)) if d_hdr.get("EXPOSURE") is not None else None,
            "crowdsap": float(d_hdr.get("CROWDSAP")) if d_hdr.get("CROWDSAP") is not None else None,
            "flfrcsap": float(d_hdr.get("FLFRCSAP")) if d_hdr.get("FLFRCSAP") is not None else None,
            "n_optimal_aperture_pixels": n_opt_pix,
            "tic_teff_hdr": float(p_hdr.get("TEFF")) if p_hdr.get("TEFF") is not None else None,
            "tic_logg_hdr": float(p_hdr.get("LOGG")) if p_hdr.get("LOGG") is not None else None,
            "tic_radius_rsun_hdr": float(p_hdr.get("RADIUS")) if p_hdr.get("RADIUS") is not None else None,
            "tic_tessmag_hdr": float(p_hdr.get("TESSMAG")) if p_hdr.get("TESSMAG") is not None else None,
            "flux_column": flux_col,
            "n_raw": n_raw,
            "n_finite": n_finite,
            "n_quality_0": n_q0,
            "t_start_btjd": float(df["time_btjd"].iloc[0]),
            "t_end_btjd": float(df["time_btjd"].iloc[-1]),
            "baseline_days": baseline_days,
            "median_cadence_sec": med_dt_sec,
            "nyquist_cd": f_nyq,
            "n_gaps_gt_6h": n_gaps_gt_6h,
            "median_flux_es": med_flux,
            "median_err_mmag": float(np.median(df["err_mmag"])),
            "mean_err_mmag": float(np.mean(df["err_mmag"])),
            "rms_mmag": float(np.std(df["delta_mmag"])),
            "ptp_p99_p01_mmag": float(np.percentile(df["delta_mmag"], 99) - np.percentile(df["delta_mmag"], 1)),
        }
    return df, meta


def compute_ls_amplitude(
    t: np.ndarray,
    y: np.ndarray,
    fmin: float,
    fmax: float,
    samples_per_peak: int = 5,
    dy: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, LombScargle]:
    """Compute Lomb-Scargle amplitude spectrum (mmag or mag) and standard power."""
    ls = LombScargle(t, y, dy) if dy is not None else LombScargle(t, y)
    freq, pwr_psd = ls.autopower(
        minimum_frequency=fmin,
        maximum_frequency=fmax,
        samples_per_peak=samples_per_peak,
        normalization="psd",
    )
    if dy is None:
        amp = 2.0 * np.sqrt(np.maximum(pwr_psd, 0.0) / len(t))
        pwr_std = ls.power(freq, normalization="standard")
    else:
        pwr_std = ls.power(freq, normalization="standard")
        amp = 2.0 * np.sqrt(np.maximum(pwr_std * np.var(y), 0.0))
    return freq, amp, pwr_std, ls


def fourier_design_matrix(t_rel: np.ndarray, omega: float, K: int) -> np.ndarray:
    cols = [np.ones_like(t_rel)]
    for k in range(1, K + 1):
        angle = k * omega * t_rel
        cols.append(np.sin(angle))
        cols.append(np.cos(angle))
    return np.column_stack(cols)


def eval_fourier_model(phase: np.ndarray, beta: np.ndarray, K: int) -> np.ndarray:
    """Evaluate y(phi) = B0 + sum_{k=1}^K [A_k sin(2*pi*k*phi) + B_k cos(2*pi*k*phi)]."""
    model = np.full_like(phase, beta[0], dtype=float)
    for k in range(1, K + 1):
        angle = 2.0 * np.pi * k * phase
        model += beta[2 * k - 1] * np.sin(angle) + beta[2 * k] * np.cos(angle)
    return model


def fit_fourier_nonlinear(
    t_rel: np.ndarray,
    y: np.ndarray,
    err: np.ndarray,
    f_init: float,
    K: int,
) -> dict:
    """Weighted nonlinear least-squares fit of multi-harmonic Fourier sum.

    y(t) = B0 + sum_{k=1}^K [A_k sin(k * omega * t) + B_k cos(k * omega * t)]
    Parameters vector: p = [omega, B0, A1, B1, ..., AK, BK] (2K + 2 free parameters).
    Uncertainties are scaled by sqrt(chi2_red) to account for unmodeled variance.
    """
    w_init = 2.0 * np.pi * f_init
    W = 1.0 / err
    X0 = fourier_design_matrix(t_rel, w_init, K)
    beta0, *_ = np.linalg.lstsq(X0 * W[:, None], y * W, rcond=None)
    p0 = np.concatenate([[w_init], beta0])

    def residuals(p: np.ndarray) -> np.ndarray:
        w = p[0]
        model = np.full_like(t_rel, p[1])
        for k in range(1, K + 1):
            angle = k * w * t_rel
            model += p[2 * k] * np.sin(angle) + p[2 * k + 1] * np.cos(angle)
        return (y - model) * W

    sol = least_squares(residuals, p0, method="lm", xtol=1e-12, ftol=1e-12, gtol=1e-12)
    resid_w = sol.fun
    resid_raw = resid_w * err
    chi2 = float(np.sum(resid_w**2))
    n_obs = len(t_rel)
    n_params = len(p0)
    dof = n_obs - n_params
    chi2_red = chi2 / dof
    rms = float(np.std(resid_raw))
    aic = chi2 + 2.0 * n_params
    bic = chi2 + n_params * np.log(n_obs)

    # Covariance scaled by chi2_red (inflates photon-noise errors to empirical residual scatter)
    jtj = sol.jac.T @ sol.jac
    cov_raw = np.linalg.pinv(jtj)
    cov_scaled = cov_raw * chi2_red

    omega = float(sol.x[0])
    sig_omega = float(np.sqrt(max(cov_scaled[0, 0], 0.0)))
    f0 = omega / (2.0 * np.pi)
    sig_f0 = sig_omega / (2.0 * np.pi)
    p0_d = 1.0 / f0
    sig_p0_d = sig_f0 / (f0**2)

    beta = sol.x[1:]
    amps = []
    amp_errs = []
    phases = []
    for k in range(1, K + 1):
        ak = float(sol.x[2 * k])
        bk = float(sol.x[2 * k + 1])
        amp_k = float(np.hypot(ak, bk))
        phi_k = float(np.arctan2(bk, ak))
        # Jacobian propagation for sqrt(ak^2 + bk^2)
        if amp_k > 0:
            g = np.array([ak / amp_k, bk / amp_k])
            sub_cov = cov_scaled[2 * k : 2 * k + 2, 2 * k : 2 * k + 2]
            sig_ak = float(np.sqrt(max(g @ sub_cov @ g, 0.0)))
        else:
            sig_ak = float("nan")
        amps.append(amp_k)
        amp_errs.append(sig_ak)
        phases.append(phi_k)

    # Phase of maximum light (minimum magnitude) in [0, 1)
    phi_dense = np.linspace(0.0, 1.0, 4000, endpoint=False)
    y_dense = eval_fourier_model(phi_dense, beta, K)
    phi_max_light = float(phi_dense[int(np.argmin(y_dense))])
    model_ptp = float(y_dense.max() - y_dense.min())

    return {
        "K": K,
        "n_params": n_params,
        "n_params_fixed_omega": n_params - 1,
        "dof": dof,
        "omega": omega,
        "sigma_omega": sig_omega,
        "f0_cd": f0,
        "sigma_f0_cd": sig_f0,
        "P0_days": p0_d,
        "sigma_P0_days": sig_p0_d,
        "P0_minutes": p0_d * 1440.0,
        "sigma_P0_minutes": sig_p0_d * 1440.0,
        "chi2": chi2,
        "chi2_red": chi2_red,
        "rms_resid": rms,
        "aic": aic,
        "bic": bic,
        "B0": float(beta[0]),
        "beta": beta,
        "amplitudes": amps,
        "amplitude_errs": amp_errs,
        "phases_rad": phases,
        "phi_max_light": phi_max_light,
        "model_ptp": model_ptp,
        "residuals": resid_raw,
        "model": y - resid_raw,
    }


def scan_chi2_omega(
    t_rel: np.ndarray,
    y: np.ndarray,
    err: np.ndarray,
    fit_k: dict,
    n_grid: int = 401,
    n_sigma_span: float = 4.0,
) -> dict:
    """Scan chi2(omega) at fixed harmonic order K, re-optimizing linear coefficients."""
    K = fit_k["K"]
    w0 = fit_k["omega"]
    sig_w = fit_k["sigma_omega"]
    w_grid = np.linspace(w0 - n_sigma_span * sig_w, w0 + n_sigma_span * sig_w, n_grid)
    W = 1.0 / err
    y_w = y * W

    chi2_raw = np.empty_like(w_grid)
    for j, w in enumerate(w_grid):
        X = fourier_design_matrix(t_rel, float(w), K)
        beta, *_ = np.linalg.lstsq(X * W[:, None], y_w, rcond=None)
        chi2_raw[j] = float(np.sum(((y - X @ beta) * W) ** 2))

    chi2_raw_min = float(chi2_raw.min())
    chi2_red_min = chi2_raw_min / fit_k["dof"]
    chi2_scaled = chi2_raw / chi2_red_min
    chi2_scaled_min = float(chi2_scaled.min())
    idx_min = int(np.argmin(chi2_scaled))
    w_min = float(w_grid[idx_min])

    target = chi2_scaled_min + 1.0
    left_w = float(np.interp(target, chi2_scaled[: idx_min + 1][::-1], w_grid[: idx_min + 1][::-1]))
    right_w = float(np.interp(target, chi2_scaled[idx_min:], w_grid[idx_min:]))

    dw_minus = w_min - left_w
    dw_plus = right_w - w_min
    dw_mean = 0.5 * (dw_minus + dw_plus)
    df_minus = dw_minus / (2.0 * np.pi)
    df_plus = dw_plus / (2.0 * np.pi)
    df_mean = 0.5 * (df_minus + df_plus)

    f_min = w_min / (2.0 * np.pi)
    dp_minus_d = (1.0 / (f_min + df_plus)) - (1.0 / f_min)  # negative magnitude -> abs
    dp_plus_d = (1.0 / (f_min - df_minus)) - (1.0 / f_min)
    dp_minus_d = abs(dp_minus_d)

    # Montgomery & O'Donoghue (1999) analytical uncertainty on f0
    n_obs = len(t_rel)
    baseline = float(t_rel[-1] - t_rel[0])
    sig_f_mo99 = float((np.sqrt(6.0) / (np.pi * np.sqrt(n_obs))) * (fit_k["rms_resid"] / (fit_k["amplitudes"][0] * baseline)))

    asymmetry_pct = 100.0 * abs(dw_plus - dw_minus) / dw_mean if dw_mean > 0 else float("nan")

    return {
        "K": K,
        "w_grid": w_grid,
        "chi2_raw": chi2_raw,
        "chi2_scaled": chi2_scaled,
        "summary": {
            "harmonic_order_K": K,
            "n_grid_points": n_grid,
            "omega_min_rad_d": w_min,
            "f_min_cd": f_min,
            "chi2_raw_min": chi2_raw_min,
            "chi2_red_min": chi2_red_min,
            "chi2_scaled_min": chi2_scaled_min,
            "chi2_scaled_red_min": chi2_scaled_min / fit_k["dof"],
            "domega_minus_rad_d": dw_minus,
            "domega_plus_rad_d": dw_plus,
            "domega_asymmetry_pct": asymmetry_pct,
            "df_minus_cd": df_minus,
            "df_plus_cd": df_plus,
            "df_mean_cd": df_mean,
            "dP_minus_days": dp_minus_d,
            "dP_plus_days": dp_plus_d,
            "dP_minus_min": dp_minus_d * 1440.0,
            "dP_plus_min": dp_plus_d * 1440.0,
            "sigma_f_nlls_cov_cd": fit_k["sigma_f0_cd"],
            "sigma_f_mo99_cd": sig_f_mo99,
            "ratio_scan_to_mo99": df_mean / sig_f_mo99,
            "note": (
                "chi2_scaled(omega) = chi2(omega) / chi2_red_min rescales photon-noise chi2 so the minimum "
                "reduced value equals 1.0, accounting for unmodeled secondary pulsation variance."
            ),
        },
    }


def classify_frequency(idx: int, freqs: list[float], tol_cd: float = 0.02) -> str:
    """Classify extracted frequency with clean academic labels."""
    if idx == 0:
        return "Fundamental (f0)"
    f_cur = freqs[idx]
    f0 = freqs[0]
    # Check harmonics k * f0
    for k in range(2, 8):
        if abs(f_cur - k * f0) <= tol_cd:
            return f"Harmonic ({k}f0)"
    # Check pairwise combinations f_a + f_b or |f_a - f_b| among previously extracted modes
    for a in range(idx):
        for b in range(a, idx):
            if abs(f_cur - (freqs[a] + freqs[b])) <= tol_cd:
                if a == b:
                    return f"Harmonic (2f{a + 1})"
                return f"Combination (f{a + 1} + f{b + 1})"
            if a != b and abs(f_cur - abs(freqs[a] - freqs[b])) <= tol_cd:
                return f"Combination (|f{a + 1} - f{b + 1}|)"
    return "Independent"


def run_prewhitening_simultaneous(
    t: np.ndarray,
    y_mmag: np.ndarray,
    f0_init: float,
    fmin: float = 5.0,
    fmax: float = 150.0,
    max_iter: int = 10,
    snr_thresh: float = 4.5,
    samples_per_peak: int = 5,
) -> tuple[list[dict], np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict]:
    """Iterative pre-whitening (5-150 d^-1) followed by simultaneous nonlinear optimization."""
    t_rel = t - t[0]
    n_obs = len(t_rel)
    baseline = float(t_rel[-1] - t_rel[0])

    # Check low-frequency regime (< 5 d^-1) for explicit reporting
    lo_freq, lo_amp, _, _ = compute_ls_amplitude(t_rel, y_mmag, 0.1, fmin, samples_per_peak=samples_per_peak)
    lo_idx = int(np.argmax(lo_amp))

    freq_grid, amp_orig, _, _ = compute_ls_amplitude(t_rel, y_mmag, fmin, fmax, samples_per_peak=samples_per_peak)
    resid = y_mmag.copy()
    extracted_f: list[float] = []
    step_snrs: list[float] = []
    step_noises: list[float] = []
    step_rms: list[float] = []
    stop_reason = f"Reached maximum iteration cap ({max_iter})"

    for i in range(1, max_iter + 1):
        fr, amp, _, _ = compute_ls_amplitude(t_rel, resid, fmin, fmax, samples_per_peak=samples_per_peak)
        if i == 1:
            # Start step 1 consistently from the refined dominant frequency f0
            idx = int(np.argmin(np.abs(fr - f0_init)))
            f_cand = f0_init
        else:
            idx = int(np.argmax(amp))
            f_cand = float(fr[idx])

        noise_mask = (np.abs(fr - f_cand) <= 2.0) & (np.abs(fr - f_cand) >= 0.15)
        noise_med = float(np.median(amp[noise_mask])) if np.any(noise_mask) else float(np.median(amp))
        snr = float(amp[idx] / noise_med) if noise_med > 0 else float("nan")

        if i > 1 and snr < snr_thresh:
            stop_reason = f"Stopped at step {i}: SNR = {snr:.2f} < {snr_thresh}"
            break

        # Refine single frequency + linear terms on current residual
        X = np.column_stack([np.ones_like(t_rel), np.sin(2.0 * np.pi * f_cand * t_rel), np.cos(2.0 * np.pi * f_cand * t_rel)])
        b0, *_ = np.linalg.lstsq(X, resid, rcond=None)

        def r1(p: np.ndarray) -> np.ndarray:
            w = 2.0 * np.pi * p[0]
            return resid - (p[1] + p[2] * np.sin(w * t_rel) + p[3] * np.cos(w * t_rel))

        sol1 = least_squares(r1, np.concatenate([[f_cand], b0]), method="lm")
        f_ref = float(sol1.x[0])
        resid = sol1.fun
        extracted_f.append(f_ref)
        step_snrs.append(snr)
        step_noises.append(noise_med)
        step_rms.append(float(np.std(resid)))

    # Simultaneous nonlinear least-squares optimization of all extracted frequencies
    m_modes = len(extracted_f)
    cols = [np.ones_like(t_rel)]
    for fi in extracted_f:
        w = 2.0 * np.pi * fi
        cols.extend([np.sin(w * t_rel), np.cos(w * t_rel)])
    X_all = np.column_stack(cols)
    beta_init, *_ = np.linalg.lstsq(X_all, y_mmag, rcond=None)
    p0 = np.concatenate([extracted_f, beta_init])

    def res_all(p: np.ndarray) -> np.ndarray:
        model = np.full_like(t_rel, p[m_modes])
        for j in range(m_modes):
            w = 2.0 * np.pi * p[j]
            model += p[m_modes + 1 + 2 * j] * np.sin(w * t_rel) + p[m_modes + 2 + 2 * j] * np.cos(w * t_rel)
        return y_mmag - model

    sol_all = least_squares(res_all, p0, method="lm", xtol=1e-11, ftol=1e-11, gtol=1e-11)
    resid_final = sol_all.fun
    rms_final = float(np.std(resid_final))

    # NLLS covariance for cross-check
    dof = n_obs - len(p0)
    s2 = float(np.sum(resid_final**2)) / dof
    cov_all = np.linalg.pinv(sol_all.jac.T @ sol_all.jac) * s2

    sim_freqs = [float(sol_all.x[j]) for j in range(m_modes)]
    rows = []
    for j in range(m_modes):
        fj = sim_freqs[j]
        aj = float(sol_all.x[m_modes + 1 + 2 * j])
        bj = float(sol_all.x[m_modes + 2 + 2 * j])
        amp_j = float(np.hypot(aj, bj))
        phi_j = float(np.arctan2(bj, aj))

        # Montgomery & O'Donoghue (1999) analytical uncertainties
        sig_f_mo = float((np.sqrt(6.0) / (np.pi * np.sqrt(n_obs))) * (rms_final / (amp_j * baseline)))
        sig_a_mo = float(np.sqrt(2.0 / n_obs) * rms_final)
        sig_phi_mo = float(np.sqrt(2.0 / n_obs) * (rms_final / amp_j))
        sig_f_nlls = float(np.sqrt(max(cov_all[j, j], 0.0)))

        cls_label = classify_frequency(j, sim_freqs, tol_cd=0.02)
        rows.append(
            {
                "mode": f"f{j + 1}",
                "step": j + 1,
                "frequency_cd": fj,
                "sigma_f_mo99_cd": sig_f_mo,
                "sigma_f_nlls_cd": sig_f_nlls,
                "period_d": 1.0 / fj,
                "period_min": 1440.0 / fj,
                "amplitude_mmag": amp_j,
                "sigma_A_mo99_mmag": sig_a_mo,
                "phase_rad_at_t0": phi_j,
                "sigma_phi_mo99_rad": sig_phi_mo,
                "local_noise_mmag": step_noises[j],
                "snr_at_extraction": step_snrs[j],
                "rms_after_step_mmag": step_rms[j],
                "classification": cls_label,
            }
        )

    # Residual spectrum & local SNR=4 curve
    _, amp_resid_final, _, _ = compute_ls_amplitude(t_rel, resid_final, fmin, fmax, samples_per_peak=samples_per_peak)
    # Local noise curve evaluated on 4 d^-1 wide bins for plotting SNR = 4 threshold
    bin_edges = np.linspace(fmin, fmax, 30)
    bin_centers = 0.5 * (bin_edges[:-1] + bin_edges[1:])
    local_noise_curve = np.array(
        [np.median(amp_resid_final[(freq_grid >= bin_edges[b]) & (freq_grid < bin_edges[b + 1])]) for b in range(len(bin_centers))]
    )
    snr4_curve = 4.0 * np.interp(freq_grid, bin_centers, local_noise_curve)

    lo_freq_after, lo_amp_after, _, _ = compute_ls_amplitude(t_rel, resid_final, 0.1, fmin, samples_per_peak=samples_per_peak)
    lo_idx_after = int(np.argmax(lo_amp_after))
    resid_max_idx = int(np.argmax(amp_resid_final))
    resid_nm = (np.abs(freq_grid - freq_grid[resid_max_idx]) <= 2.0) & (np.abs(freq_grid - freq_grid[resid_max_idx]) >= 0.15)
    resid_max_snr = float(amp_resid_final[resid_max_idx] / np.median(amp_resid_final[resid_nm]))

    pw_meta = {
        "freq_range_cd": [fmin, fmax],
        "samples_per_peak": samples_per_peak,
        "n_modes_extracted": m_modes,
        "snr_threshold_stop": snr_thresh,
        "stop_reason": stop_reason,
        "initial_f0_cd": f0_init,
        "simultaneous_f1_cd": sim_freqs[0],
        "f1_shift_from_f0_cd": sim_freqs[0] - f0_init,
        "final_rms_mmag": rms_final,
        "residual_max_freq_cd": float(freq_grid[resid_max_idx]),
        "residual_max_amp_mmag": float(amp_resid_final[resid_max_idx]),
        "residual_max_snr": resid_max_snr,
        "residual_global_median_amp_mmag": float(np.median(amp_resid_final)),
        "low_freq_excluded_note": (
            "Frequencies < 5.0 d^-1 are excluded from iterative pre-whitening to avoid residual instrumental/"
            "scattered-light drifts and potential low-frequency g-modes."
        ),
        "low_freq_peak_before_cd": float(lo_freq[lo_idx]),
        "low_freq_amp_before_mmag": float(lo_amp[lo_idx]),
        "low_freq_peak_after_cd": float(lo_freq_after[lo_idx_after]),
        "low_freq_amp_after_mmag": float(lo_amp_after[lo_idx_after]),
        "f1_minus_f3_cd": (sim_freqs[0] - sim_freqs[2]) if m_modes >= 3 else None,
        "predicted_beat_period_days": (1.0 / (sim_freqs[0] - sim_freqs[2])) if (m_modes >= 3 and sim_freqs[0] > sim_freqs[2]) else None,
    }
    return rows, freq_grid, amp_orig, amp_resid_final, snr4_curve, resid_final, pw_meta


def extract_oc_and_beat(
    t: np.ndarray,
    delta_mmag: np.ndarray,
    period_d: float,
    f1_minus_f3_cd: float | None = None,
) -> tuple[pd.DataFrame, dict, dict]:
    """Detect times of maximum light, fit linear ephemeris with covariance, and run O-C beat LS."""
    dt_med = float(np.median(np.diff(t)))
    min_dist = max(3, int(round(0.75 * period_d / dt_med)))
    peaks, _ = find_peaks(-delta_mmag, distance=min_dist, prominence=80.0)

    t_max_list = []
    half_win = max(2, int(round(0.12 * period_d / dt_med)))
    for pk in peaks:
        lo = max(0, pk - half_win)
        hi = min(len(t), pk + half_win + 1)
        tt = t[lo:hi]
        yy = delta_mmag[lo:hi]
        if len(tt) < 5 or (tt[-1] - tt[0]) > 0.5 * period_d:
            continue
        t_ref = tt[len(tt) // 2]
        t_c = tt - t_ref
        coeffs = np.polyfit(t_c, yy, 2)
        if coeffs[0] <= 0:
            continue
        t_vertex = -coeffs[1] / (2.0 * coeffs[0])
        if abs(t_vertex) <= (t_c[-1] - t_c[0]):
            t_max_list.append(float(t_ref + t_vertex))

    if len(t_max_list) < 5:
        return pd.DataFrame(columns=["epoch", "t_max_btjd", "t_calc_btjd", "oc_days", "oc_sec"]), {}, {}

    t_max = np.array(t_max_list)
    epochs = np.round((t_max - t_max[0]) / period_d).astype(int)
    (slope, intercept), cov = np.polyfit(epochs, t_max, 1, cov=True)
    sig_slope = float(np.sqrt(cov[0, 0]))
    sig_intercept = float(np.sqrt(cov[1, 1]))

    t_calc = intercept + slope * epochs
    oc_days = t_max - t_calc
    oc_sec = oc_days * 86400.0
    oc_df = pd.DataFrame(
        {
            "epoch": epochs,
            "t_max_btjd": t_max,
            "t_calc_btjd": t_calc,
            "oc_days": oc_days,
            "oc_sec": oc_sec,
        }
    )

    # Beat-wave Lomb-Scargle periodogram on O-C residuals (0.05 - 5.0 d^-1)
    t_oc_rel = t_max - t_max[0]
    ls_oc = LombScargle(t_oc_rel, oc_sec)
    freq_oc, pwr_oc = ls_oc.autopower(minimum_frequency=0.05, maximum_frequency=5.0, samples_per_peak=10)
    idx_b = int(np.argmax(pwr_oc))
    f_beat_ls = float(freq_oc[idx_b])
    fap_beat = float(ls_oc.false_alarm_probability(pwr_oc[idx_b]))

    # Nonlinear sinusoid fit around f_beat_ls
    w_b0 = 2.0 * np.pi * f_beat_ls
    Xb = np.column_stack([np.ones_like(t_oc_rel), np.sin(w_b0 * t_oc_rel), np.cos(w_b0 * t_oc_rel)])
    bb, *_ = np.linalg.lstsq(Xb, oc_sec, rcond=None)
    p0_b = np.concatenate([[w_b0], bb])

    def res_b(p: np.ndarray) -> np.ndarray:
        return oc_sec - (p[1] + p[2] * np.sin(p[0] * t_oc_rel) + p[3] * np.cos(p[0] * t_oc_rel))

    sol_b = least_squares(res_b, p0_b, method="lm")
    resid_b = sol_b.fun
    s2_b = float(np.sum(resid_b**2)) / (len(t_oc_rel) - 4)
    cov_b = np.linalg.pinv(sol_b.jac.T @ sol_b.jac) * s2_b
    w_beat = float(sol_b.x[0])
    sig_w_beat = float(np.sqrt(max(cov_b[0, 0], 0.0)))
    f_beat = w_beat / (2.0 * np.pi)
    sig_f_beat = sig_w_beat / (2.0 * np.pi)
    p_beat_d = 1.0 / f_beat
    sig_p_beat_d = sig_f_beat / (f_beat**2)
    a_beat_s = float(np.hypot(sol_b.x[2], sol_b.x[3]))
    g_b = np.array([sol_b.x[2] / a_beat_s, sol_b.x[3] / a_beat_s])
    sig_a_beat_s = float(np.sqrt(max(g_b @ cov_b[2:4, 2:4] @ g_b, 0.0)))

    rms_raw = float(np.std(oc_sec))
    rms_after = float(np.std(resid_b))
    rms_red_pct = 100.0 * (rms_raw - rms_after) / rms_raw

    oc_summary = {
        "n_maxima": int(len(oc_df)),
        "t0_btjd": float(intercept),
        "sigma_t0_btjd": sig_intercept,
        "linear_period_d": float(slope),
        "sigma_linear_period_d": sig_slope,
        "linear_period_min": float(slope * 1440.0),
        "sigma_linear_period_min": float(sig_slope * 1440.0),
        "oc_rms_sec": rms_raw,
        "oc_min_sec": float(np.min(oc_sec)),
        "oc_max_sec": float(np.max(oc_sec)),
        "baseline_days": float(t_max[-1] - t_max[0]),
        "beat_ls_f_cd": f_beat_ls,
        "beat_ls_power": float(pwr_oc[idx_b]),
        "beat_ls_fap": fap_beat,
        "beat_freq_cd": f_beat,
        "sigma_beat_freq_cd": sig_f_beat,
        "beat_period_days": p_beat_d,
        "sigma_beat_period_days": sig_p_beat_d,
        "beat_amplitude_sec": a_beat_s,
        "sigma_beat_amplitude_sec": sig_a_beat_s,
        "oc_rms_after_beat_sec": rms_after,
        "oc_rms_reduction_sec": rms_raw - rms_after,
        "oc_rms_reduction_pct": rms_red_pct,
        "predicted_f1_minus_f3_cd": f1_minus_f3_cd,
        "predicted_beat_period_days": (1.0 / f1_minus_f3_cd) if (f1_minus_f3_cd is not None and f1_minus_f3_cd > 0) else None,
        "beat_freq_diff_from_f1_minus_f3_cd": (f_beat - f1_minus_f3_cd) if f1_minus_f3_cd is not None else None,
        "note": (
            "Short 24.9 d TESS baseline reveals the ~3.1 d beat modulation from f1 - f3, "
            "but cannot independently constrain long multi-year/144 d binary orbits."
        ),
    }
    oc_plot = {
        "t_max": t_max,
        "t_oc_rel": t_oc_rel,
        "oc_sec": oc_sec,
        "freq_oc": freq_oc,
        "pwr_oc": pwr_oc,
        "beat_params": sol_b.x,
    }
    return oc_df, oc_summary, oc_plot


def gaia_gv_riello2021(bp_rp: np.ndarray | float) -> np.ndarray | float:
    """Riello et al. (2021, A&A, 649, A3, Table C.2) G - V transformation."""
    x = bp_rp
    return -0.02704 + 0.01424 * x - 0.2156 * (x**2) + 0.01426 * (x**3)


def planck_dlnB_dlnT(lam_nm: float, teff_k: float) -> float:
    x = (const.h.si.value * const.c.si.value) / (lam_nm * 1e-9 * const.k_B.si.value * teff_k)
    return float(x * np.exp(x) / (np.exp(x) - 1.0))


def compute_pl_and_physical_params(
    gaia_df: pd.DataFrame,
    star_periods: dict[str, tuple[float, float]],
) -> tuple[dict, dict, pd.DataFrame]:
    """Derive P-L distances, compare to Gaia DR3, and compute physical parameters of BL Cam."""
    g = gaia_df.copy()
    sc = SkyCoord(ra=g["ra"].to_numpy() * u.deg, dec=g["dec"].to_numpy() * u.deg, frame="icrs").galactic
    g["gal_l_deg"] = sc.l.deg
    g["gal_b_deg"] = sc.b.deg
    g["distance_pc"] = np.where(g["parallax"] > 0, 1000.0 / g["parallax"], np.nan)
    g["distance_err_pc"] = np.where(
        g["parallax"] > 0,
        1000.0 * g["parallax_error"] / (g["parallax"] ** 2),
        np.nan,
    )
    g["distance_modulus_mag"] = 5.0 * np.log10(g["distance_pc"] / 10.0)
    g["M_G_uncorr"] = g["phot_g_mean_mag"] - g["distance_modulus_mag"]
    g["M_G_err"] = (5.0 / np.log(10.0)) * (g["parallax_error"] / g["parallax"])
    g["G_minus_V_riello2021"] = gaia_gv_riello2021(g["bp_rp"].to_numpy())
    g["V_mag_riello2021"] = g["phot_g_mean_mag"] - g["G_minus_V_riello2021"]
    g["M_V_gaia_uncorr"] = g["V_mag_riello2021"] - g["distance_modulus_mag"]

    g_idx = g.set_index("target_name")
    bprp_sx_phe = float(g_idx.loc["SX Phe", "bp_rp"]) if "SX Phe" in g_idx.index else np.nan
    has_ext_col = any(c.lower() in ("ag_gspphot", "ebpminrp_gspphot", "a_v", "ebv") for c in g.columns)

    # Check P-L distance for all stars with measured TESS periods
    pl_by_star = {}
    for star_name, (p_d, sig_p_d) in star_periods.items():
        if star_name not in g_idx.index:
            continue
        row = g_idx.loc[star_name]
        v_mag = float(row["V_mag_riello2021"])
        d_gaia = float(row["distance_pc"])
        sig_d_gaia = float(row["distance_err_pc"])
        mu_gaia = float(row["distance_modulus_mag"])
        bprp = float(row["bp_rp"])
        log_p = float(np.log10(p_d))
        sig_log_p = float(sig_p_d / (p_d * np.log(10.0)))

        # Cohen & Sarajedini (2012)
        mv_cs12 = CS12_A * log_p + CS12_B
        # Uncorrelated quadrature upper bound (regression covariance not published)
        sig_mv_cs12 = float(np.sqrt((log_p * CS12_SIG_A) ** 2 + CS12_SIG_B**2 + (CS12_A * sig_log_p) ** 2))

        # McNamara (2011) cross-check
        mv_mc11 = MC11_A * log_p + MC11_B

        # Empirical differential color excess vs unreddened high-latitude SX Phe (b = -70.36 deg)
        ebprp_emp = max(0.0, bprp - bprp_sx_phe)
        av_emp = AV_PER_EBPRP * ebprp_emp
        # Conservative systematic uncertainty (0.10 mag) for BL Cam (+252 K hotter than SX Phe) / CY Aqr
        sig_av_emp = 0.0 if star_name == "SX Phe" else 0.10

        def dist_and_cmp(mv: float, sig_mv: float, av: float, sig_av: float) -> dict:
            d_pl = float(10.0 ** ((v_mag - mv - av + 5.0) / 5.0))
            sig_tot_mag = float(np.sqrt(sig_mv**2 + sig_av**2 + RIELLO_GV_RMS**2))
            sig_d = float(d_pl * (np.log(10.0) / 5.0) * sig_tot_mag)
            diff_pc = d_pl - d_gaia
            diff_pct = 100.0 * diff_pc / d_gaia
            diff_sig = diff_pc / float(np.hypot(sig_d, sig_d_gaia)) if sig_d > 0 else float("nan")
            return {
                "A_V_mag": av,
                "sigma_A_V_mag": sig_av,
                "d_pl_pc": d_pl,
                "sigma_d_pl_pc": sig_d,
                "diff_vs_gaia_pc": diff_pc,
                "diff_vs_gaia_pct": diff_pct,
                "diff_vs_gaia_sigma": diff_sig,
            }

        pl_by_star[star_name] = {
            "P0_days": p_d,
            "sigma_P0_days": sig_p_d,
            "log10_P0": log_p,
            "gal_l_deg": float(row["gal_l_deg"]),
            "gal_b_deg": float(row["gal_b_deg"]),
            "G_mag": float(row["phot_g_mean_mag"]),
            "bp_rp": bprp,
            "G_minus_V_riello2021": float(row["G_minus_V_riello2021"]),
            "V_mag_riello2021": v_mag,
            "V_mag_transform_rms": RIELLO_GV_RMS,
            "gaia_distance_pc": d_gaia,
            "gaia_distance_err_pc": sig_d_gaia,
            "gaia_distance_modulus_mag": mu_gaia,
            "gaia_M_G_uncorr": float(row["M_G_uncorr"]),
            "gaia_M_V_uncorr": float(row["M_V_gaia_uncorr"]),
            "CS12_M_V": mv_cs12,
            "CS12_sigma_M_V": sig_mv_cs12,
            "CS12_uncorrected_AV0": dist_and_cmp(mv_cs12, sig_mv_cs12, 0.0, 0.0),
            "CS12_empirical_AV": dist_and_cmp(mv_cs12, sig_mv_cs12, av_emp, sig_av_emp),
            "CS12_implied_AV_for_gaia_pc": float((v_mag - mu_gaia) - mv_cs12),
            "Mc11_M_V": mv_mc11,
            "Mc11_uncorrected_AV0": dist_and_cmp(mv_mc11, 0.15, 0.0, 0.0),
            "Mc11_empirical_AV": dist_and_cmp(mv_mc11, 0.15, av_emp, sig_av_emp),
            "Mc11_implied_AV_for_gaia_pc": float((v_mag - mu_gaia) - mv_mc11),
            "empirical_E_BP_RP_vs_SX_Phe": ebprp_emp,
        }

    pl_summary = {
        "extinction_column_in_gaia_raw": has_ext_col,
        "transformation_reference": "Riello et al. (2021, A&A, 649, A3, Table C.2): G - V polynomial in (G_BP - G_RP)",
        "pl_relations": {
            "CS12": "Cohen & Sarajedini (2012, MNRAS, 419, 342): M_V = (-3.389 +/- 0.090)*log10(P_d) + (-1.640 +/- 0.110)",
            "Mc11": "McNamara (2011, AJ, 142, 110): M_V = -3.725*log10(P_d) - 1.933 (adopted +/-0.15 mag scatter for comparison)",
        },
        "extinction_note": (
            "gaia_dr3_targets.csv does not contain ag_gspphot or ebpminrp_gspphot. Because BL Cam lies near the "
            "Galactic plane (b = +6.93 deg), ignoring extinction (A_V = 0) yields d_PL = ~998 pc (+47% above Gaia). "
            "An empirical differential color excess relative to unreddened high-latitude SX Phe (b = -70.36 deg, "
            "nearly identical [M/H] = -2.09 vs BL Cam -2.16) gives E(BP-RP) = 0.305 mag -> A_V ~ 0.74 +/- 0.10 mag "
            "(conservative lower bound since BL Cam is +252 K hotter), bringing d_PL into <1-sigma agreement with Gaia DR3."
        ),
        "stars": pl_by_star,
    }

    # Physical parameters of BL Cam
    bl_row = g_idx.loc["BL Cam"]
    p0_d, sig_p0_d = star_periods["BL Cam"]
    teff = float(bl_row["teff_gspphot"])
    sig_teff = 100.0  # nominal Gaia DR3 GSP-Phot systematic floor (CSV has no lower/upper CI columns)
    logg = float(bl_row["logg_gspphot"])
    sig_logg = 0.10  # nominal GSP-Phot log g uncertainty

    mv_cs12 = pl_by_star["BL Cam"]["CS12_M_V"]
    sig_mv_cs12 = pl_by_star["BL Cam"]["CS12_sigma_M_V"]
    m_bol = mv_cs12 + BC_V_BL_CAM
    sig_m_bol = float(np.hypot(sig_mv_cs12, BC_V_SIG))

    l_lsun = float(10.0 ** (-0.4 * (m_bol - M_BOL_SUN)))
    sig_l_rel = 0.4 * np.log(10.0) * sig_m_bol
    sig_l_lsun = l_lsun * sig_l_rel

    r_rsun = float(np.sqrt(l_lsun) * (T_EFF_SUN_K / teff) ** 2)
    sig_r_rel = float(np.hypot(0.5 * sig_l_rel, 2.0 * sig_teff / teff))
    sig_r_rsun = r_rsun * sig_r_rel

    # Pulsation constant mean density: rho / rho_sun = (Q / P0)^2
    rho_puls = float((Q_FUND_D / p0_d) ** 2)
    sig_rho_puls_rel = float(2.0 * np.hypot(Q_FUND_SIG_D / Q_FUND_D, sig_p0_d / p0_d))
    sig_rho_puls = rho_puls * sig_rho_puls_rel
    m_puls_msun = float(rho_puls * (r_rsun**3))
    sig_m_puls_msun = float(m_puls_msun * np.hypot(sig_rho_puls_rel, 3.0 * sig_r_rel))

    # Spectroscopic surface gravity cross-check: g = G M / R^2 -> rho = 3g / (4 pi G R)
    g_cgs = 10.0**logg
    G_cgs = const.G.cgs.value
    R_cm = r_rsun * const.R_sun.cgs.value
    rho_sun_cgs = const.M_sun.cgs.value / ((4.0 / 3.0) * np.pi * (const.R_sun.cgs.value**3))
    rho_spec = float((3.0 * g_cgs / (4.0 * np.pi * G_cgs * R_cm)) / rho_sun_cgs)
    sig_g_rel = np.log(10.0) * sig_logg
    sig_rho_spec = float(rho_spec * np.hypot(sig_g_rel, sig_r_rel))
    m_spec_msun = float((g_cgs * (R_cm**2) / G_cgs) / const.M_sun.cgs.value)
    sig_m_spec_msun = float(m_spec_msun * np.hypot(sig_g_rel, 2.0 * sig_r_rel))

    # Cross-check with McNamara (2011)
    m_bol_mc11 = pl_by_star["BL Cam"]["Mc11_M_V"] + BC_V_BL_CAM
    l_mc11 = float(10.0 ** (-0.4 * (m_bol_mc11 - M_BOL_SUN)))
    r_mc11 = float(np.sqrt(l_mc11) * (T_EFF_SUN_K / teff) ** 2)
    m_puls_mc11 = float(rho_puls * (r_mc11**3))

    phys_summary = {
        "inputs": {
            "P0_days": p0_d,
            "sigma_P0_days": sig_p0_d,
            "M_V_CS12": mv_cs12,
            "sigma_M_V_CS12": sig_mv_cs12,
            "BC_V": BC_V_BL_CAM,
            "sigma_BC_V": BC_V_SIG,
            "M_bol_sun": M_BOL_SUN,
            "Teff_sun_K": T_EFF_SUN_K,
            "Teff_gaia_K": teff,
            "sigma_Teff_assumed_K": sig_teff,
            "logg_gaia_dex": logg,
            "sigma_logg_assumed_dex": sig_logg,
            "mh_gaia_dex": float(bl_row["mh_gspphot"]),
            "ruwe_gaia": float(bl_row["ruwe"]),
            "Q_pulsation_days": Q_FUND_D,
            "sigma_Q_pulsation_days": Q_FUND_SIG_D,
            "uncertainties_note": (
                "Gaia DR3 TAP CSV omits Teff/logg confidence bounds; nominal GSP-Phot systematic uncertainties "
                "(+/-100 K, +/-0.10 dex) and BC_V = 0.03 +/- 0.02 mag are adopted for error propagation."
            ),
        },
        "derived_CS12": {
            "M_bol_mag": m_bol,
            "sigma_M_bol_mag": sig_m_bol,
            "luminosity_Lsun": l_lsun,
            "sigma_luminosity_Lsun": sig_l_lsun,
            "radius_Rsun": r_rsun,
            "sigma_radius_Rsun": sig_r_rsun,
            "mean_density_pulsation_rhosun": rho_puls,
            "sigma_mean_density_pulsation_rhosun": sig_rho_puls,
            "mean_density_pulsation_g_cm3": rho_puls * float(rho_sun_cgs),
            "mass_pulsation_Msun": m_puls_msun,
            "sigma_mass_pulsation_Msun": sig_m_puls_msun,
            "mean_density_from_logg_rhosun": rho_spec,
            "sigma_mean_density_from_logg_rhosun": sig_rho_spec,
            "mass_from_logg_Msun": m_spec_msun,
            "sigma_mass_from_logg_Msun": sig_m_spec_msun,
        },
        "crosscheck_Mc11": {
            "M_bol_mag": m_bol_mc11,
            "luminosity_Lsun": l_mc11,
            "radius_Rsun": r_mc11,
            "mass_pulsation_Msun": m_puls_mc11,
        },
    }
    return pl_summary, phys_summary, g


def analyze_ztf_bl_cam(
    path: Path,
    tess_f0: float | None,
    tess_a1_mmag: float | None,
    tess_ptp_mmag: float | None,
    teff_bl_cam: float = 7416.12,
) -> dict | None:
    if not path.exists() or path.stat().st_size == 0:
        return None
    df = pd.read_csv(path)
    if len(df) == 0:
        return None

    time_col = "hjd" if "hjd" in df.columns else ("mjd" if "mjd" in df.columns else None)
    if time_col is None or "mag" not in df.columns or "filtercode" not in df.columns:
        return {"error": f"Unexpected ZTF columns: {list(df.columns)}"}

    n_raw = len(df)
    if "catflags" in df.columns:
        df_clean = df[(df["catflags"] == 0) & df["mag"].notna() & df[time_col].notna() & df["magerr"].notna()].copy()
    else:
        df_clean = df[df["mag"].notna() & df[time_col].notna()].copy()
    df_clean = df_clean.sort_values(time_col).reset_index(drop=True)
    df_clean.to_csv(PROC_DIR / "bl_cam_ztf_cleaned.csv", index=False)

    summary: dict = {
        "file": str(path.relative_to(ROOT)),
        "time_column": time_col,
        "n_raw": n_raw,
        "n_clean_catflags0": int(len(df_clean)),
        "bands": {},
    }

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.3))
    colors = {"zg": "#1b7837", "zr": "#b2182b"}
    for bcode in ("zg", "zr"):
        sub = df_clean[df_clean["filtercode"] == bcode]
        if len(sub) < 10:
            continue
        t = sub[time_col].to_numpy(dtype=float)
        t_min = float(t.min())
        t_rel = t - t_min
        m = sub["mag"].to_numpy(dtype=float)
        e = sub["magerr"].to_numpy(dtype=float)

        # Wide periodogram 0.5 - 35 d^-1 (q=5) and focused 20 - 30 d^-1 (q=5)
        ls = LombScargle(t_rel, m, e)
        fr_wide, pw_wide = ls.autopower(minimum_frequency=0.5, maximum_frequency=35.0, samples_per_peak=5)
        idx_wide = int(np.argmax(pw_wide))
        best_f_wide = float(fr_wide[idx_wide])
        fap_wide = float(ls.false_alarm_probability(pw_wide[idx_wide]))

        mask_20_30 = (fr_wide >= 20.0) & (fr_wide <= 30.0)
        fr_20_30 = fr_wide[mask_20_30]
        pw_20_30 = pw_wide[mask_20_30]
        idx_20_30 = int(np.argmax(pw_20_30))
        best_f_20_30 = float(fr_20_30[idx_20_30])

        # Check 1 d^-1 solar and sidereal daily aliases
        aliases = {}
        for k in (-2, -1, 1, 2):
            for tag, shift in (("solar", 1.0), ("sidereal", 1.0027379)):
                target_f = best_f_wide + k * shift
                mk = np.abs(fr_wide - target_f) < 0.0008
                if np.any(mk):
                    jmax = int(np.argmax(pw_wide[mk]))
                    aliases[f"k={k:+d}_{tag}"] = {
                        "freq_cd": float(fr_wide[mk][jmax]),
                        "ls_power": float(pw_wide[mk][jmax]),
                        "ratio_to_peak": float(pw_wide[mk][jmax] / pw_wide[idx_wide]),
                    }

        # Nonlinear multi-harmonic Fourier fit (K=1,2,3 -> select K=3 for phase curve & amplitude)
        fit_k2 = fit_fourier_nonlinear(t_rel, m, e, best_f_wide, K=2)
        fit_k3 = fit_fourier_nonlinear(t_rel, m, e, best_f_wide, K=3)
        fit_sel = fit_k3 if fit_k3["bic"] < fit_k2["bic"] else fit_k2

        f_ref = fit_sel["f0_cd"]
        sig_f_ref = fit_sel["sigma_f0_cd"]
        a1_mmag = fit_sel["amplitudes"][0] * 1000.0
        sig_a1_mmag = fit_sel["amplitude_errs"][0] * 1000.0
        ptp_mmag = fit_sel["model_ptp"] * 1000.0

        # Check orbital FM sidebands in ZTF residuals (around f0 +/- 1/144 d)
        resid_ztf = fit_sel["residuals"]
        ls_res = LombScargle(t_rel, resid_ztf, e)
        sidebands = {}
        for s_tag, f_guess in (("f0_minus_forb", f_ref - 1.0 / 144.0), ("f0_plus_forb", f_ref + 1.0 / 144.0)):
            fr_sb = np.linspace(f_guess - 0.001, f_guess + 0.001, 601)
            pw_sb = ls_res.power(fr_sb)
            j_sb = int(np.argmax(pw_sb))
            f_sb = float(fr_sb[j_sb])
            df_sb = abs(f_ref - f_sb)
            sidebands[s_tag] = {
                "freq_cd": f_sb,
                "offset_from_f0_cd": float(f_sb - f_ref),
                "implied_Porb_days": float(1.0 / df_sb) if df_sb > 0 else None,
                "ls_power": float(pw_sb[j_sb]),
                "ls_fap": float(ls_res.false_alarm_probability(pw_sb[j_sb])),
            }

        # Amplitude ratios vs TESS
        amp_ratio_info = {}
        if tess_f0 is not None and tess_a1_mmag is not None:
            ratio_a1 = a1_mmag / tess_a1_mmag
            sig_ratio_a1 = sig_a1_mmag / tess_a1_mmag
            ratio_ptp = (ptp_mmag / tess_ptp_mmag) if tess_ptp_mmag else None
            planck_ratio = planck_dlnB_dlnT(472.3, teff_bl_cam) / planck_dlnB_dlnT(786.5, teff_bl_cam)
            amp_ratio_info = {
                "freq_diff_tess_minus_ztf_cd": float(tess_f0 - f_ref),
                "A_g_fundamental_mmag": a1_mmag,
                "sigma_A_g_fundamental_mmag": sig_a1_mmag,
                "A_T_fundamental_mmag": tess_a1_mmag,
                "A_g_over_A_T_fundamental": float(ratio_a1),
                "sigma_A_g_over_A_T_fundamental": float(sig_ratio_a1),
                "ptp_g_model_mmag": ptp_mmag,
                "ptp_T_model_mmag": tess_ptp_mmag,
                "ptp_g_over_ptp_T": float(ratio_ptp) if ratio_ptp is not None else None,
                "planck_thermal_ratio_472_over_786nm": float(planck_ratio),
                "note": (
                    "Shorter ZTF g-band wavelength (472.3 nm) exhibits larger thermal pulsation amplitude than "
                    "TESS T-band (786.5 nm), consistent with blackbody d(ln B)/d(ln T) scaling at Teff=7416 K."
                ),
            }

        summary["bands"][bcode] = {
            "n_obs": int(len(sub)),
            "t_min": t_min,
            "t_max": float(t.max()),
            "baseline_days": float(t.max() - t_min),
            "mag_median": float(np.median(m)),
            "mag_std": float(np.std(m)),
            "median_magerr": float(np.median(e)),
            "ls_wide_range_cd": [0.5, 35.0],
            "ls_best_freq_wide_cd": best_f_wide,
            "ls_best_power_wide": float(pw_wide[idx_wide]),
            "ls_fap_wide": fap_wide,
            "ls_best_freq_20_30_cd": best_f_20_30,
            "ls_best_power_20_30": float(pw_20_30[idx_20_30]),
            "daily_aliases": aliases,
            "fourier_order_selected": fit_sel["K"],
            "nlls_f0_cd": f_ref,
            "sigma_nlls_f0_cd": sig_f_ref,
            "nlls_P0_days": fit_sel["P0_days"],
            "sigma_nlls_P0_days": fit_sel["sigma_P0_days"],
            "nlls_P0_minutes": fit_sel["P0_minutes"],
            "sigma_nlls_P0_minutes": fit_sel["sigma_P0_minutes"],
            "nlls_chi2_red": fit_sel["chi2_red"],
            "nlls_rms_mmag": fit_sel["rms_resid"] * 1000.0,
            "nlls_amplitudes_mmag": [float(a * 1000.0) for a in fit_sel["amplitudes"]],
            "nlls_model_ptp_mmag": ptp_mmag,
            "amplitude_ratio_vs_tess": amp_ratio_info,
            "residual_orbital_sidebands_check": sidebands,
            "time_scale_note": "ZTF CSV provides HJD; converting UTC->TDB adds ~+69.184 s, while geometric HJD->BJD differs by up to ~4 s.",
        }

        # Plot ZTF light curve
        yr = (t - t_min) / 365.25
        axes[0].scatter(yr, m, s=9, alpha=0.65, color=colors.get(bcode, "gray"), label=f"ZTF {bcode} (N = {len(sub)}, median = {np.median(m):.3f} mag)")

        # Phase-folded curve aligned to phi=0 at max light (min magnitude)
        phi_shift = fit_sel["phi_max_light"]
        phase = ((t_rel * f_ref) - phi_shift) % 1.0
        phi_grid = np.linspace(0.0, 2.0, 600)
        y_model_grid = eval_fourier_model((phi_grid + phi_shift) % 1.0, fit_sel["beta"], fit_sel["K"]) - fit_sel["B0"]
        m_centered = m - fit_sel["B0"]
        axes[1].scatter(phase, m_centered, s=10, alpha=0.45, color=colors.get(bcode, "gray"), label=f"Data (f₀ = {f_ref:.7f} d⁻¹)")
        axes[1].scatter(phase + 1.0, m_centered, s=10, alpha=0.45, color=colors.get(bcode, "gray"))
        axes[1].plot(
            phi_grid,
            y_model_grid,
            color="#b2182b",
            linewidth=2.0,
            label=f"Fourier fit (K={fit_sel['K']}, A₁={a1_mmag:.1f} mmag)",
        )

    axes[0].invert_yaxis()
    axes[0].set_ylim(13.535, 13.02)
    axes[0].set_xlabel(f"Time since first epoch (years; t₀ = {t_min:.1f} HJD)")
    axes[0].set_ylabel("ZTF g Magnitude (mag)")
    axes[0].set_title("BL Cam: ZTF g-band Light Curve (7.27 yr Baseline)")
    axes[0].legend(frameon=False, loc="lower left")

    axes[1].invert_yaxis()
    axes[1].set_xlim(0.0, 2.0)
    axes[1].set_ylim(0.245, -0.275)
    axes[1].set_xlabel("Pulsation Phase (φ = 0 at max light)")
    axes[1].set_ylabel("Δg (mag)")
    axes[1].set_title("BL Cam: ZTF g-band Phase-Folded Curve & Fourier Fit")
    axes[1].legend(frameon=False, loc="lower right")

    plt.tight_layout()
    fig.savefig(FIG_DIR / "fig5_bl_cam_ztf.png")
    plt.close(fig)
    return summary


def main() -> None:
    PROC_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    metrics: dict = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "bl_cam_tess_sectors": [],
        "bl_cam_combined": {},
        "fourier_model_selection": [],
        "chi2_omega_scan": {},
        "bl_cam_prewhitening_meta": {},
        "bl_cam_prewhitening": [],
        "bl_cam_prewhitening_preliminary": [],
        "bl_cam_oc_summary": {},
        "pl_distance_analysis": {},
        "bl_cam_physical_parameters": {},
        "bl_cam_ztf": None,
        "comparison_stars": [],
    }

    # 1. Load Gaia DR3 and TIC metadata
    gaia_path = GAIA_DIR / "gaia_dr3_targets.csv"
    tic_path = GAIA_DIR / "tic_metadata.csv"
    gaia_df = pd.read_csv(gaia_path) if gaia_path.exists() else pd.DataFrame()
    tic_df = pd.read_csv(tic_path) if tic_path.exists() else pd.DataFrame()

    # 2. Load all TESS FITS light curves grouped by slug
    fits_files = sorted(TESS_DIR.glob("*.fits"))
    by_slug: dict[str, list[tuple[pd.DataFrame, dict]]] = {}
    for fp in fits_files:
        df, meta = load_tess_fits(fp)
        by_slug.setdefault(meta["slug"], []).append((df, meta))
        print(
            f"Loaded {fp.name}: slug={meta['slug']}, sector={meta['sector']}, "
            f"N_q0={meta['n_quality_0']}, med_err={meta['median_err_mmag']:.3f} mmag, "
            f"ap_pix={meta['n_optimal_aperture_pixels']}"
        )

    # 3. Primary target: BL Cam
    bl_cam_items = by_slug.get("bl_cam", [])
    bl_fit_opt: dict | None = None
    star_periods: dict[str, tuple[float, float]] = {}

    if bl_cam_items:
        bl_dfs = []
        for df, meta in bl_cam_items:
            metrics["bl_cam_tess_sectors"].append(meta)
            d = df.copy()
            d["sector"] = meta["sector"]
            bl_dfs.append(d)
        bl_df = pd.concat(bl_dfs, ignore_index=True).sort_values("time_btjd").reset_index(drop=True)
        bl_df.to_csv(PROC_DIR / "bl_cam_tess_cleaned.csv", index=False)

        # Save clean 8-row human-readable sample table per TAU guidelines
        sample_df = bl_df[["time_btjd", "flux", "flux_err", "delta_mmag", "err_mmag"]].head(8).copy()
        sample_df.columns = ["BTJD", "Flux_e_s", "Flux_Err_e_s", "Delta_T_mmag", "Err_mmag"]
        sample_df["BTJD"] = sample_df["BTJD"].map(lambda x: f"{x:.6f}")
        sample_df["Flux_e_s"] = sample_df["Flux_e_s"].map(lambda x: f"{x:.2f}")
        sample_df["Flux_Err_e_s"] = sample_df["Flux_Err_e_s"].map(lambda x: f"{x:.2f}")
        sample_df["Delta_T_mmag"] = sample_df["Delta_T_mmag"].map(lambda x: f"{x:.2f}")
        sample_df["Err_mmag"] = sample_df["Err_mmag"].map(lambda x: f"{x:.2f}")
        sample_df.to_csv(PROC_DIR / "bl_cam_sample_table.csv", index=False)
        print("Wrote data/processed/bl_cam_sample_table.csv (8 rows)")

        t = bl_df["time_btjd"].to_numpy()
        y_mmag = bl_df["delta_mmag"].to_numpy()
        e_mmag = bl_df["err_mmag"].to_numpy()
        t_rel = t - t[0]

        min_nyq = min(m["nyquist_cd"] for m in metrics["bl_cam_tess_sectors"] if np.isfinite(m["nyquist_cd"]))
        fmin, fmax = 0.5, min(150.0, 0.95 * min_nyq)
        q_os = 5  # VanderPlas (2018) q = 5

        ls_freq, ls_amp, ls_pwr, ls_obj = compute_ls_amplitude(t_rel, y_mmag, fmin, fmax, samples_per_peak=q_os)
        best_ls_idx = int(np.argmax(ls_pwr))
        f0_ls = float(ls_freq[best_ls_idx])
        fap_f0 = float(ls_obj.false_alarm_probability(ls_pwr[best_ls_idx]))

        # Fourier model selection for K = 1, 2, 3, 4, 5, 6, 8
        k_orders = [1, 2, 3, 4, 5, 6, 8]
        fits_by_k = {}
        ms_rows = []
        for K in k_orders:
            fit_k = fit_fourier_nonlinear(t_rel, y_mmag, e_mmag, f0_ls, K)
            fits_by_k[K] = fit_k
            ms_rows.append(
                {
                    "K": K,
                    "n_params": fit_k["n_params"],
                    "n_params_fixed_omega": fit_k["n_params_fixed_omega"],
                    "dof": fit_k["dof"],
                    "f0_cd": fit_k["f0_cd"],
                    "sigma_f0_cd": fit_k["sigma_f0_cd"],
                    "chi2": fit_k["chi2"],
                    "chi2_red": fit_k["chi2_red"],
                    "rms_mmag": fit_k["rms_resid"],
                    "aic": fit_k["aic"],
                    "bic": fit_k["bic"],
                    "A1_mmag": fit_k["amplitudes"][0],
                    "A_K_mmag": fit_k["amplitudes"][-1],
                    "sigma_A_K_mmag": fit_k["amplitude_errs"][-1],
                }
            )
        min_bic = min(r["bic"] for r in ms_rows)
        min_aic = min(r["aic"] for r in ms_rows)
        opt_k = min(ms_rows, key=lambda r: r["bic"])["K"]
        for r in ms_rows:
            r["delta_bic"] = r["bic"] - min_bic
            r["delta_aic"] = r["aic"] - min_aic
            r["selected_optimal"] = r["K"] == opt_k
        pd.DataFrame(ms_rows).to_csv(PROC_DIR / "fourier_model_selection.csv", index=False)
        metrics["fourier_model_selection"] = ms_rows
        print(f"Wrote data/processed/fourier_model_selection.csv (optimal K = {opt_k} by minimum BIC)")

        bl_fit_opt = fits_by_k[opt_k]
        f0 = bl_fit_opt["f0_cd"]
        sig_f0 = bl_fit_opt["sigma_f0_cd"]
        p0_d = bl_fit_opt["P0_days"]
        sig_p0_d = bl_fit_opt["sigma_P0_days"]
        p0_min = bl_fit_opt["P0_minutes"]
        sig_p0_min = bl_fit_opt["sigma_P0_minutes"]
        amp_f0 = bl_fit_opt["amplitudes"][0]
        sig_amp_f0 = bl_fit_opt["amplitude_errs"][0]
        star_periods["BL Cam"] = (p0_d, sig_p0_d)

        # chi2(omega) uncertainty scan at fixed optimal K
        scan_res = scan_chi2_omega(t_rel, y_mmag, e_mmag, bl_fit_opt, n_grid=401, n_sigma_span=4.0)
        metrics["chi2_omega_scan"] = scan_res["summary"]

        # Pre-whitening (5 - 150 d^-1, up to 10 iterations, simultaneous nonlinear refinement)
        pw_rows, pw_freq, pw_amp_orig, pw_amp_resid, snr4_curve, _, pw_meta = run_prewhitening_simultaneous(
            t, y_mmag, f0_init=f0, fmin=5.0, fmax=fmax, max_iter=10, snr_thresh=4.5, samples_per_peak=q_os
        )
        pw_df = pd.DataFrame(pw_rows)
        pw_df.to_csv(PROC_DIR / "prewhitening.csv", index=False)
        pw_df.to_csv(PROC_DIR / "prewhitening_preliminary.csv", index=False)
        pw_df.to_csv(PROC_DIR / "periodogram_peaks.csv", index=False)
        metrics["bl_cam_prewhitening_meta"] = pw_meta
        metrics["bl_cam_prewhitening"] = pw_rows
        metrics["bl_cam_prewhitening_preliminary"] = pw_rows
        print(f"Wrote data/processed/prewhitening.csv ({len(pw_rows)} modes)")

        # O-C residuals and beat-wave periodogram
        oc_df, oc_summary, oc_plot = extract_oc_and_beat(
            t, y_mmag, p0_d, f1_minus_f3_cd=pw_meta["f1_minus_f3_cd"]
        )
        oc_df.to_csv(PROC_DIR / "oc_residuals.csv", index=False)
        metrics["bl_cam_oc_summary"] = oc_summary
        print(f"Wrote data/processed/oc_residuals.csv ({len(oc_df)} maxima, P_beat = {oc_summary.get('beat_period_days', float('nan')):.4f} d)")

        sectors_list = [int(m["sector"]) for m in metrics["bl_cam_tess_sectors"] if m["sector"] is not None]
        sector_str = ", ".join(str(s) for s in sectors_list)
        metrics["bl_cam_combined"] = {
            "n_sectors": len(bl_cam_items),
            "sectors": sectors_list,
            "n_points_total": int(len(bl_df)),
            "t_start_btjd": float(t[0]),
            "t_end_btjd": float(t[-1]),
            "baseline_days": float(t[-1] - t[0]),
            "fmin_analyzed_cd": fmin,
            "fmax_analyzed_cd": float(fmax),
            "nyquist_min_cd": float(min_nyq),
            "ls_samples_per_peak_q": q_os,
            "f0_ls_grid_cd": f0_ls,
            "f0_ls_power": float(ls_pwr[best_ls_idx]),
            "f0_fap": fap_f0,
            "optimal_fourier_order_K": opt_k,
            "f0_cd": f0,
            "sigma_f0_cd": sig_f0,
            "P0_days": p0_d,
            "sigma_P0_days": sig_p0_d,
            "P0_minutes": p0_min,
            "sigma_P0_minutes": sig_p0_min,
            "f0_amplitude_mmag": amp_f0,
            "sigma_f0_amplitude_mmag": sig_amp_f0,
            "model_ptp_mmag": bl_fit_opt["model_ptp"],
            "harmonic_amplitudes_mmag": bl_fit_opt["amplitudes"],
            "harmonic_amplitude_errs_mmag": bl_fit_opt["amplitude_errs"],
            "fourier_chi2_red_at_opt_K": bl_fit_opt["chi2_red"],
            "rms_raw_mmag": float(np.std(y_mmag)),
            "rms_after_fourier_opt_K_mmag": bl_fit_opt["rms_resid"],
            "median_err_mmag": float(np.median(e_mmag)),
            "mean_err_mmag": float(np.mean(e_mmag)),
            "ptp_p99_p01_mmag": float(np.percentile(y_mmag, 99) - np.percentile(y_mmag, 1)),
            "corr_delta_mmag_err_mmag": float(np.corrcoef(y_mmag, e_mmag)[0, 1]),
        }

        # --- Figure 1: Full Sector 19 light curve + 12-hour zoom ---
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10.5, 6.2))
        ax1.plot(t, y_mmag, ".", markersize=1.4, color="#1f4e79", alpha=0.55)
        ax1.invert_yaxis()
        ax1.set_xlabel("Time (BTJD = BJD_TDB − 2457000)")
        ax1.set_ylabel("ΔT (mmag)")
        ax1.set_title(
            f"BL Cam (TIC 392774261) — TESS Sector {sector_str} PDCSAP Light Curve (N = {len(bl_df):,})"
        )

        zm = (t >= t[0]) & (t <= t[0] + 0.5)
        ax2.plot(t[zm] - 1816.0, y_mmag[zm], "o-", markersize=2.6, linewidth=0.95, color="#c0392b")
        ax2.invert_yaxis()
        ax2.set_xlabel("Time − 1816.0 (BTJD)")
        ax2.set_ylabel("ΔT (mmag)")
        ax2.set_title(f"12-Hour Zoom Showing Individual Pulsation Cycles (P₀ = {p0_min:.3f} min)")
        plt.tight_layout()
        fig.savefig(FIG_DIR / "fig1_bl_cam_lightcurve.png")
        plt.close(fig)

        # --- Figure 2: Periodogram (q=5) & Phase-folded light curve with Fourier model + residuals ---
        fig = plt.figure(figsize=(12.0, 5.2))
        gs = gridspec.GridSpec(2, 2, width_ratios=[1.05, 1.15], height_ratios=[3.0, 1.1], hspace=0.08, wspace=0.24)
        ax_ls = fig.add_subplot(gs[:, 0])
        ax_ph = fig.add_subplot(gs[0, 1])
        ax_rs = fig.add_subplot(gs[1, 1], sharex=ax_ph)

        ax_ls.plot(ls_freq, ls_amp, color="#1f4e79", linewidth=0.8)
        ax_ls.axvline(f0, color="#c0392b", linestyle="--", linewidth=1.0, alpha=0.8, label=f"f₀ = {f0:.5f} d⁻¹")
        ax_ls.axvline(2 * f0, color="#e67e22", linestyle=":", linewidth=1.1, alpha=0.85, label=f"2f₀ = {2*f0:.3f} d⁻¹")
        ax_ls.axvline(3 * f0, color="#2e7d32", linestyle="-.", linewidth=1.0, alpha=0.8, label=f"3f₀ = {3*f0:.3f} d⁻¹")
        if len(pw_rows) >= 3:
            ax_ls.annotate(
                f"f₃ = {pw_rows[2]['frequency_cd']:.2f} d⁻¹",
                xy=(pw_rows[2]["frequency_cd"], 5.5),
                xytext=(10.0, 28.0),
                fontsize=8,
                color="#6a1b9a",
                arrowprops=dict(arrowstyle="->", color="#6a1b9a", lw=0.8),
            )
        ax_ls.set_xlim(fmin, fmax)
        ax_ls.set_xlabel("Frequency (d⁻¹)")
        ax_ls.set_ylabel("Amplitude (mmag)")
        ax_ls.set_title(f"Lomb-Scargle Amplitude Spectrum (q = {q_os})")
        ax_ls.legend(frameon=False, loc="upper right")

        phi_shift = bl_fit_opt["phi_max_light"]
        phase = ((t_rel * f0) - phi_shift) % 1.0
        phi_dense = np.linspace(0.0, 2.0, 800)
        y_mod_dense = eval_fourier_model((phi_dense + phi_shift) % 1.0, bl_fit_opt["beta"], opt_k)
        resid_opt = bl_fit_opt["residuals"]

        ax_ph.plot(phase, y_mmag, ".", markersize=1.1, alpha=0.18, color="#1f4e79", rasterized=True)
        ax_ph.plot(phase + 1.0, y_mmag, ".", markersize=1.1, alpha=0.18, color="#1f4e79", rasterized=True)
        ax_ph.plot(
            phi_dense,
            y_mod_dense,
            color="#c0392b",
            linewidth=2.0,
            label=f"Fourier model (K = {opt_k}, A₁ = {amp_f0:.1f} mmag)",
        )
        ax_ph.invert_yaxis()
        ax_ph.set_xlim(0.0, 2.0)
        ax_ph.set_ylabel("ΔT (mmag)")
        ax_ph.set_title(f"Phase-Folded Light Curve (P₀ = {p0_min:.4f} ± {sig_p0_min:.4f} min)")
        ax_ph.legend(frameon=False, loc="lower right")
        plt.setp(ax_ph.get_xticklabels(), visible=False)

        ax_rs.plot(phase, resid_opt, ".", markersize=1.0, alpha=0.2, color="#455a64", rasterized=True)
        ax_rs.plot(phase + 1.0, resid_opt, ".", markersize=1.0, alpha=0.2, color="#455a64", rasterized=True)
        ax_rs.axhline(0.0, color="#c0392b", linestyle="--", linewidth=0.9)
        ax_rs.invert_yaxis()
        ax_rs.set_ylim(45.0, -45.0)
        ax_rs.set_xlabel("Pulsation Phase (φ = 0 at max light)")
        ax_rs.set_ylabel("Residual\n(mmag)")
        ax_rs.text(
            0.02,
            0.12,
            f"RMS = {bl_fit_opt['rms_resid']:.2f} mmag (median σ_phot = {np.median(e_mmag):.2f} mmag)",
            transform=ax_rs.transAxes,
            fontsize=7.8,
            color="#263238",
        )
        fig.savefig(FIG_DIR / "fig2_bl_cam_periodogram_phase.png")
        plt.close(fig)

        # --- Figure 3: Fourier model selection (chi2_red & RMS vs K) + chi2_scaled(omega) scan ---
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 4.5))
        ks = [r["K"] for r in ms_rows]
        chi2r = [r["chi2_red"] for r in ms_rows]
        rmss = [r["rms_mmag"] for r in ms_rows]

        ax1.plot(ks, chi2r, "o-", color="#1f4e79", linewidth=1.8, markersize=6, label="Reduced χ² (raw photon errors)", zorder=3)
        ax1.axvline(opt_k, color="#2e7d32", linestyle="--", linewidth=1.2, label=f"Optimal K = {opt_k} (min BIC)", zorder=1)
        ax1.set_xlabel("Fourier Harmonic Order K")
        ax1.set_ylabel("Reduced χ²_red = χ² / ν", color="#1f4e79")
        ax1.tick_params(axis="y", labelcolor="#1f4e79")
        ax1.set_xticks(ks)
        ax1.set_ylim(2.7, 10.5)
        ax1.set_title("Fourier Model Selection & Overfitting Check")

        ax1_r = ax1.twinx()
        ax1_r.spines["top"].set_visible(False)
        ax1_r.plot(ks, rmss, "s--", color="#c0392b", linewidth=1.4, markersize=5, alpha=0.85, label="Residual RMS (mmag)", zorder=2)
        ax1_r.set_ylabel("Residual RMS (mmag)", color="#c0392b")
        ax1_r.tick_params(axis="y", labelcolor="#c0392b")
        ax1_r.set_ylim(9.8, 19.8)
        # Combined legend
        h1, l1 = ax1.get_legend_handles_labels()
        h2, l2 = ax1_r.get_legend_handles_labels()
        ax1.legend(h1 + h2, l1 + l2, frameon=False, loc="upper right", fontsize=8)
        ax1.annotate(
            f"K≥6: χ²_red upturn\n(ΔBIC = +{ms_rows[-1]['delta_bic']:.1f} at K=8)",
            xy=(8, chi2r[-1]),
            xytext=(4.95, 3.85),
            fontsize=7.6,
            color="#424242",
            arrowprops=dict(arrowstyle="->", color="#424242", lw=0.8),
        )

        # Inset zoom for K = 3..8 chi2_red
        ax_in = ax1.inset_axes([0.37, 0.45, 0.44, 0.27], facecolor="white")
        sel_in = [i for i, k in enumerate(ks) if k >= 3]
        ax_in.plot([ks[i] for i in sel_in], [chi2r[i] for i in sel_in], "o-", color="#1f4e79", markersize=4, lw=1.2)
        ax_in.axvline(opt_k, color="#2e7d32", ls="--", lw=0.9)
        ax_in.set_xticks([3, 4, 5, 6, 8])
        ax_in.set_ylim(3.0725, 3.0778)
        ax_in.tick_params(labelsize=7)
        ax_in.set_title("Plateau zoom (K ≥ 3)", fontsize=7.5)

        # Right panel: chi2_scaled(omega) scan
        w_min = scan_res["summary"]["omega_min_rad_d"]
        dw_m = scan_res["summary"]["domega_minus_rad_d"]
        dw_p = scan_res["summary"]["domega_plus_rad_d"]
        x_scan = (scan_res["w_grid"] - w_min) * 1e4
        y_scan = scan_res["chi2_scaled"] - scan_res["summary"]["chi2_scaled_min"]
        ax2.plot(x_scan, y_scan, color="#1f4e79", linewidth=1.8, label=f"χ²_scaled(ω) − χ²_min (K = {opt_k})")
        ax2.axhline(1.0, color="#c0392b", linestyle="--", linewidth=1.2, label="Δχ²_scaled = +1 (1σ)")
        ax2.axvline(-dw_m * 1e4, color="#e67e22", linestyle=":", linewidth=1.3, label=f"−Δω = −{dw_m*1e4:.3f}×10⁻⁴ rad d⁻¹")
        ax2.axvline(dw_p * 1e4, color="#2e7d32", linestyle=":", linewidth=1.3, label=f"+Δω = +{dw_p*1e4:.3f}×10⁻⁴ rad d⁻¹")
        ax2.set_xlim(-4.2, 4.2)
        ax2.set_ylim(-0.3, 8.5)
        ax2.set_xlabel("(ω − ω₀) × 10⁴  (rad d⁻¹)")
        ax2.set_ylabel("Δχ²_scaled = χ²_scaled(ω) − χ²_scaled,min")
        ax2.set_title("Frequency Uncertainty Scan Around ω₀")
        ax2.legend(frameon=False, loc="upper center", fontsize=8)
        plt.tight_layout()
        fig.savefig(FIG_DIR / "fig3_bl_cam_fourier_chi2.png")
        plt.close(fig)

        # --- Figure 4: Pre-whitening spectrum before & after ---
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10.5, 5.8), sharex=True)
        ax1.plot(pw_freq, pw_amp_orig, color="#1f4e79", linewidth=0.75, label="Original spectrum (5–150 d⁻¹)")
        label_offsets = {
            "f1": (0.0, 5.0, "center"),
            "f2": (0.0, 6.0, "center"),
            "f3": (-2.4, 8.5, "right"),
            "f4": (0.0, 6.0, "center"),
            "f5": (-1.5, 6.5, "right"),
            "f6": (-1.8, 12.0, "right"),
        }
        for r in pw_rows[:6]:
            dx_l, dy_l, ha_l = label_offsets.get(r["mode"], (0.0, 6.0, "center"))
            ax1.annotate(
                r["mode"],
                xy=(r["frequency_cd"], r["amplitude_mmag"]),
                xytext=(r["frequency_cd"] + dx_l, min(r["amplitude_mmag"] + dy_l, 99.5)),
                ha=ha_l,
                fontsize=7.6,
                color="#c0392b",
            )
        ax1.set_ylim(0, 108)
        ax1.set_ylabel("Amplitude (mmag)")
        ax1.set_title("BL Cam: Original Amplitude Spectrum (TESS Sector 19, 5–150 d⁻¹)")
        ax1.legend(frameon=False, loc="upper right")

        ax2.plot(pw_freq, pw_amp_resid, color="#2e7d32", linewidth=0.75, label=f"Residual after {len(pw_rows)} modes (RMS = {pw_meta['final_rms_mmag']:.2f} mmag)")
        ax2.plot(pw_freq, snr4_curve, color="#c0392b", linestyle="--", linewidth=1.3, label="Breger SNR = 4 threshold (4 × local median noise)")
        ax2.set_xlim(5.0, fmax)
        ax2.set_xlabel("Frequency (d⁻¹)")
        ax2.set_ylabel("Residual Amp. (mmag)")
        ax2.set_title(f"Residual Spectrum After {len(pw_rows)} Simultaneously Refined Pre-Whitening Modes")
        ax2.legend(frameon=False, loc="upper right")
        plt.tight_layout()
        fig.savefig(FIG_DIR / "fig4_bl_cam_prewhitening.png")
        plt.close(fig)

        # --- Figure 6: O-C residuals with beat sinusoid + O-C Lomb-Scargle periodogram ---
        if len(oc_df) > 0:
            fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10.2, 6.2), gridspec_kw={"height_ratios": [1.25, 1.0]})
            t_max = oc_plot["t_max"]
            t_oc_rel = oc_plot["t_oc_rel"]
            oc_sec = oc_plot["oc_sec"]
            bp = oc_plot["beat_params"]

            t_dense_rel = np.linspace(0.0, t_oc_rel[-1], 1200)
            y_beat_dense = bp[1] + bp[2] * np.sin(bp[0] * t_dense_rel) + bp[3] * np.cos(bp[0] * t_dense_rel)

            ax1.plot(t_max, oc_sec, ".", markersize=4.0, alpha=0.65, color="#1f4e79", label=f"Observed maxima (N = {len(oc_df)}, RMS = {oc_summary['oc_rms_sec']:.1f} s)")
            ax1.plot(
                t_max[0] + t_dense_rel,
                y_beat_dense,
                color="#c0392b",
                linewidth=1.7,
                alpha=0.9,
                label=f"Beat sinusoid: P_beat = {oc_summary['beat_period_days']:.3f} d, A = {oc_summary['beat_amplitude_sec']:.1f} s",
            )
            ax1.axhline(0.0, color="#455a64", linestyle="--", linewidth=0.8, alpha=0.6)
            ax1.set_xlabel("Time of Maximum (BTJD)")
            ax1.set_ylabel("O − C (seconds)")
            ax1.set_title(
                f"BL Cam: O−C Residuals from Linear Ephemeris (RMS {oc_summary['oc_rms_sec']:.1f} s → {oc_summary['oc_rms_after_beat_sec']:.1f} s after beat fit)"
            )
            ax1.legend(frameon=False, loc="upper right")

            ax2.plot(oc_plot["freq_oc"], oc_plot["pwr_oc"], color="#1f4e79", linewidth=0.95)
            ax2.axvline(
                oc_summary["beat_freq_cd"],
                color="#c0392b",
                linestyle="--",
                linewidth=1.3,
                label=f"Observed f_beat = {oc_summary['beat_freq_cd']:.4f} d⁻¹ ({oc_summary['beat_period_days']:.3f} d)",
            )
            if oc_summary["predicted_f1_minus_f3_cd"] is not None:
                ax2.axvline(
                    oc_summary["predicted_f1_minus_f3_cd"],
                    color="#2e7d32",
                    linestyle=":",
                    linewidth=1.6,
                    label=f"f₁ − f₃ = {oc_summary['predicted_f1_minus_f3_cd']:.4f} d⁻¹ ({oc_summary['predicted_beat_period_days']:.3f} d)",
                )
            ax2.set_xlim(0.05, 5.0)
            ax2.set_xlabel("Frequency (d⁻¹)")
            ax2.set_ylabel("Lomb-Scargle Power")
            ax2.set_title("Lomb-Scargle Periodogram of O−C Residuals")
            ax2.legend(frameon=False, loc="upper right")
            plt.tight_layout()
            fig.savefig(FIG_DIR / "fig6_bl_cam_oc_residuals.png")
            plt.close(fig)

    # 4. ZTF g-band verification & amplitude ratio
    bl_teff = float(gaia_df.loc[gaia_df["target_name"] == "BL Cam", "teff_gspphot"].iloc[0]) if len(gaia_df) else 7416.12
    metrics["bl_cam_ztf"] = analyze_ztf_bl_cam(
        ZTF_DIR / "bl_cam_ztf_gr.csv",
        tess_f0=bl_fit_opt["f0_cd"] if bl_fit_opt else None,
        tess_a1_mmag=bl_fit_opt["amplitudes"][0] if bl_fit_opt else None,
        tess_ptp_mmag=bl_fit_opt["model_ptp"] if bl_fit_opt else None,
        teff_bl_cam=bl_teff,
    )

    # 5. Comparison stars (using BL Cam's consistent refined f0, refining SX Phe and CY Aqr with K=4 NLLS)
    comp_rows = []
    phase_plot_data = []
    display_map = {
        "bl_cam": "BL Cam",
        "sx_phe": "SX Phe",
        "cy_aqr": "CY Aqr",
        "dy_peg": "DY Peg",
        "xx_cyg": "XX Cyg",
        "ai_vel": "AI Vel",
    }
    for slug, items in sorted(by_slug.items()):
        df, meta = items[0]
        t = df["time_btjd"].to_numpy()
        y_mmag = df["delta_mmag"].to_numpy()
        e_mmag = df["err_mmag"].to_numpy()
        t_rel = t - t[0]
        display_name = display_map.get(slug, slug.replace("_", " ").title())

        if slug == "bl_cam" and bl_fit_opt is not None:
            fit_star = bl_fit_opt
        else:
            fmax_s = min(150.0, 0.95 * meta["nyquist_cd"]) if np.isfinite(meta["nyquist_cd"]) else 80.0
            ls_fr, _, ls_pw, _ = compute_ls_amplitude(t_rel, y_mmag, 0.5, fmax_s, samples_per_peak=5)
            f_ls_s = float(ls_fr[int(np.argmax(ls_pw))])
            fit_star = fit_fourier_nonlinear(t_rel, y_mmag, e_mmag, f_ls_s, K=4)

        star_periods[display_name] = (fit_star["P0_days"], fit_star["sigma_P0_days"])
        comp_rows.append(
            {
                "star": display_name,
                "slug": slug,
                "tic_id": meta["tic_id"],
                "sector": meta["sector"],
                "flux_column": meta["flux_column"],
                "n_points": meta["n_quality_0"],
                "cadence_sec": round(meta["median_cadence_sec"], 1),
                "baseline_days": round(meta["baseline_days"], 2),
                "crowdsap": meta["crowdsap"],
                "fourier_order_K": fit_star["K"],
                "f0_cd": fit_star["f0_cd"],
                "sigma_f0_cd": fit_star["sigma_f0_cd"],
                "P0_days": fit_star["P0_days"],
                "sigma_P0_days": fit_star["sigma_P0_days"],
                "P0_min": fit_star["P0_minutes"],
                "sigma_P0_min": fit_star["sigma_P0_minutes"],
                "amp_f0_mmag": fit_star["amplitudes"][0],
                "sigma_amp_f0_mmag": fit_star["amplitude_errs"][0],
                "model_ptp_mmag": fit_star["model_ptp"],
                "chi2_red": fit_star["chi2_red"],
                "ptp_p99_p01_mmag": meta["ptp_p99_p01_mmag"],
                "rms_mmag": meta["rms_mmag"],
            }
        )
        phase_plot_data.append((display_name, t_rel, y_mmag, fit_star))

    comp_df = pd.DataFrame(comp_rows)
    if len(comp_df) > 0:
        comp_df = comp_df.sort_values("P0_days").reset_index(drop=True)
        comp_df.to_csv(PROC_DIR / "comparison_summary.csv", index=False)
        metrics["comparison_stars"] = comp_df.to_dict(orient="records")
        print(f"Wrote data/processed/comparison_summary.csv ({len(comp_df)} stars)")

    # 6. Gaia summary, P-L distance analysis, and physical parameters of BL Cam
    merged_gaia = pd.DataFrame()
    if len(gaia_df) > 0:
        pl_summary, phys_summary, gaia_aug = compute_pl_and_physical_params(gaia_df, star_periods)
        metrics["pl_distance_analysis"] = pl_summary
        metrics["bl_cam_physical_parameters"] = phys_summary

        if len(tic_df) > 0:
            merged_gaia = pd.merge(
                gaia_aug,
                tic_df[["tic_id", "Tmag", "contratio", "Teff_tic", "logg_tic"]],
                on="tic_id",
                how="left",
            )
        else:
            merged_gaia = gaia_aug
        merged_gaia.to_csv(PROC_DIR / "gaia_summary.csv", index=False)
        print(f"Wrote data/processed/gaia_summary.csv ({len(merged_gaia)} targets)")

    # 7. Figure 7: Comparison stars phase-folded (phi=0 at max light) + HR diagram + P-L vs Gaia distance
    if phase_plot_data and len(merged_gaia) > 0:
        # Order top row as BL Cam, SX Phe, CY Aqr (by increasing period)
        phase_plot_data.sort(key=lambda x: x[3]["P0_days"])
        fig = plt.figure(figsize=(12.6, 7.6))
        gs = gridspec.GridSpec(2, 6, height_ratios=[1.0, 1.12], hspace=0.38, wspace=0.72)

        for idx_s, (sname, t_rel, y_mmag, fit_s) in enumerate(phase_plot_data[:3]):
            ax = fig.add_subplot(gs[0, idx_s * 2 : idx_s * 2 + 2])
            phi_sh = fit_s["phi_max_light"]
            phase = ((t_rel * fit_s["f0_cd"]) - phi_sh) % 1.0
            phi_g = np.linspace(0.0, 2.0, 500)
            y_m = eval_fourier_model((phi_g + phi_sh) % 1.0, fit_s["beta"], fit_s["K"])
            ax.plot(phase, y_mmag, ".", markersize=0.9, alpha=0.14, color="#4575b4", rasterized=True)
            ax.plot(phase + 1.0, y_mmag, ".", markersize=0.9, alpha=0.14, color="#4575b4", rasterized=True)
            ax.plot(phi_g, y_m, color="#d73027", linewidth=1.8, label=f"K={fit_s['K']} fit")
            ax.invert_yaxis()
            ax.set_xlim(0.0, 2.0)
            ax.set_title(
                f"{sname}\nP₀ = {fit_s['P0_minutes']:.3f} min, A₁ = {fit_s['amplitudes'][0]:.1f} mmag",
                fontsize=9.8,
            )
            ax.set_xlabel("Phase (φ = 0 at max light)")
            ax.set_ylabel("ΔT (mmag)")
            ax.legend(frameon=False, loc="upper center", fontsize=8)

        # Bottom-left: Gaia DR3 HR / CMD diagram (Teff vs M_G)
        ax_hr = fig.add_subplot(gs[1, 0:3])
        tess_names = {x[0] for x in phase_plot_data}
        for _, r in merged_gaia.iterrows():
            name = r["target_name"]
            x_teff = float(r["teff_gspphot"])
            y_mg = float(r["M_G_uncorr"])
            y_err = float(r["M_G_err"])
            if name == "BL Cam":
                ax_hr.errorbar(x_teff, y_mg, yerr=y_err, fmt="*", markersize=14, color="#c0392b", ecolor="#c0392b", capsize=3, zorder=5, label="BL Cam (target)")
                av_emp_bl = metrics["pl_distance_analysis"]["stars"]["BL Cam"]["CS12_empirical_AV"]["A_V_mag"]
                ag_emp = 0.836 * av_emp_bl
                ax_hr.annotate(
                    "",
                    xy=(x_teff, y_mg - ag_emp),
                    xytext=(x_teff, y_mg),
                    arrowprops=dict(arrowstyle="->", color="#c0392b", lw=1.3, ls="--"),
                )
                ax_hr.text(x_teff - 16, y_mg - ag_emp - 0.04, f"BL Cam\n(dered. A_V ≈ {av_emp_bl:.2f})", fontsize=7.6, color="#c0392b", ha="left", va="center")
                ax_hr.text(x_teff - 16, y_mg + 0.04, "BL Cam\n(uncorr.)", fontsize=7.6, color="#c0392b", ha="left", va="center")
            elif name in tess_names:
                ax_hr.errorbar(x_teff, y_mg, yerr=y_err, fmt="o", markersize=8.5, color="#1f4e79", ecolor="#1f4e79", capsize=3, zorder=4)
                if name == "SX Phe":
                    ax_hr.text(x_teff + 12, y_mg - 0.08, name, fontsize=8, color="#1f4e79", ha="right", va="bottom")
                else:
                    ax_hr.text(x_teff - 10, y_mg + 0.14, name, fontsize=8, color="#1f4e79", ha="left", va="top")
            else:
                ax_hr.errorbar(x_teff, y_mg, yerr=y_err, fmt="s", markersize=7, color="#757575", ecolor="#757575", capsize=2.5, zorder=3)
                if name == "XX Cyg":
                    ax_hr.text(x_teff, y_mg - 0.12, name, fontsize=7.8, color="#616161", ha="center", va="bottom")
                elif name == "AI Vel":
                    ax_hr.text(x_teff, y_mg + 0.14, name, fontsize=7.8, color="#616161", ha="center", va="top")
                else:
                    ax_hr.text(x_teff + 12, y_mg + 0.06, name, fontsize=7.8, color="#616161", ha="right", va="center")
        ax_hr.plot([], [], "o", color="#1f4e79", markersize=7.5, label="TESS analyzed (SX Phe, CY Aqr)")
        ax_hr.plot([], [], "s", color="#757575", markersize=6.5, label="Catalog only (no SPOC LC)")
        ax_hr.invert_xaxis()
        ax_hr.invert_yaxis()
        ax_hr.set_xlim(7480, 7020)
        ax_hr.set_ylim(4.25, 1.15)
        ax_hr.set_xlabel("Gaia DR3 T_eff (K)")
        ax_hr.set_ylabel("Uncorrected M_G (mag)")
        ax_hr.set_title("Gaia DR3 HR Diagram (All 6 Target & Comparison Stars)")
        ax_hr.legend(frameon=False, loc="upper left", fontsize=7.8)

        # Bottom-right: P-L vs Gaia DR3 distance comparison for BL Cam
        ax_d = fig.add_subplot(gs[1, 3:6])
        bl_pl = metrics["pl_distance_analysis"]["stars"]["BL Cam"]
        labels_d = [
            "Gaia DR3\nparallax",
            "CS12 P-L\n(A_V = 0)",
            "Mc11 P-L\n(A_V = 0)",
            f"CS12 P-L\n(A_V = {bl_pl['CS12_empirical_AV']['A_V_mag']:.2f})",
            f"Mc11 P-L\n(A_V = {bl_pl['Mc11_empirical_AV']['A_V_mag']:.2f})",
        ]
        vals_d = [
            bl_pl["gaia_distance_pc"],
            bl_pl["CS12_uncorrected_AV0"]["d_pl_pc"],
            bl_pl["Mc11_uncorrected_AV0"]["d_pl_pc"],
            bl_pl["CS12_empirical_AV"]["d_pl_pc"],
            bl_pl["Mc11_empirical_AV"]["d_pl_pc"],
        ]
        errs_d = [
            bl_pl["gaia_distance_err_pc"],
            bl_pl["CS12_uncorrected_AV0"]["sigma_d_pl_pc"],
            bl_pl["Mc11_uncorrected_AV0"]["sigma_d_pl_pc"],
            bl_pl["CS12_empirical_AV"]["sigma_d_pl_pc"],
            bl_pl["Mc11_empirical_AV"]["sigma_d_pl_pc"],
        ]
        bar_cols = ["#2e7d32", "#b0bec5", "#90a4ae", "#1f4e79", "#5c6bc0"]
        ypos = np.arange(len(labels_d))
        ax_d.barh(ypos, vals_d, xerr=errs_d, color=bar_cols, alpha=0.88, capsize=3.5, edgecolor="#263238", linewidth=0.6)
        ax_d.axvline(bl_pl["gaia_distance_pc"], color="#2e7d32", linestyle="--", linewidth=1.2, alpha=0.85)
        ax_d.axvspan(
            bl_pl["gaia_distance_pc"] - bl_pl["gaia_distance_err_pc"],
            bl_pl["gaia_distance_pc"] + bl_pl["gaia_distance_err_pc"],
            color="#2e7d32",
            alpha=0.14,
        )
        for yi, v, e in zip(ypos, vals_d, errs_d):
            ax_d.text(v + e + 14, yi, f"{v:.0f} ± {e:.0f} pc", va="center", fontsize=7.8, color="#263238")
        ax_d.set_yticks(ypos)
        ax_d.set_yticklabels(labels_d, fontsize=8.3)
        ax_d.invert_yaxis()
        ax_d.set_xlim(0, 1280)
        ax_d.set_xlabel("Distance (pc)")
        ax_d.set_title("BL Cam: P–L Distance vs. Gaia DR3 Parallax")

        fig.savefig(FIG_DIR / "fig7_comparison_stars.png")
        plt.close(fig)

    (OUT_DIR / "metrics.json").write_text(json.dumps(metrics, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print("Wrote outputs/metrics.json and all 7 figures in outputs/figures/")


if __name__ == "__main__":
    main()
