#!/usr/bin/env python3
"""
test_iga_from_cdhsa_common_modes_pspline.py
===========================================
Pipeline de Kramers-Moyal + IgA reconstruction para las series temporales
de los **modos comunes de CD-HSA**, con estimacion de deriva y difusion por
**P-splines penalizados** (Eilers-Marx) en lugar del estimador local
Nadaraya-Watson sobre bins.

Companero de ``test_iga_from_cdhsa_common_modes.py`` (ruta NW). Comparte con
el la carga de input (``load_input``/``_parse_modes``), la seleccion de
modos, el CK test, el outlier cleaning, la reconstruccion IgA y TODOS los
plots (incluido el potencial 2D con rotacional/streamlines y la trayectoria
latente x1 vs x2). Lo unico que cambia es la etapa de estimacion KM:

    NW pipeline:  optimal_bw -> extract_km_coefficients (kernel local)
    Este pipeline: PSplineKMEstimator (regresion penalizada global,
                   sin bandwidth, sin bins para el ajuste)

La estimacion P-splines ajusta globalmente los campos f(x) y D(x) desde los
pares consecutivos (X_i, X_{i+1}) con una base B-spline tensorial penalizada
(ver ``src/potential_reconstruction/pspline_estimator.py`` y el informe
``docs/potential_reconstruction_psplines.tex``), y luego evalua los campos
sobre una grilla uniforme de centros en el MISMO formato que la ruta NW:
``drift (D, n1..nD)``, ``diffusion (D, D, n1..nD)``, ``edges`` (centros).

Usage::

    # 2D: par de modos -- D=2 automatico (potential_2d*.png con
    # rotacional/streamlines + trayectoria latente x1 vs x2)
    python -m src.pipelines.test_iga_from_cdhsa_common_modes_pspline \\
        --input /ruta/common_mode_series_ss01_eyesclosed.npz \\
        --modes 1,2 --out-dir results/cdhsa_common_pspline

    # 1D: un modo
    python -m src.pipelines.test_iga_from_cdhsa_common_modes_pspline \\
        --input /ruta/common_mode_series_ss01_eyesclosed.npz \\
        --modes 3 --out-dir results/cdhsa_common_pspline

    # Hiperparametros P-splines ajustables:
    #   --n-basis 12 --lambda-drift 1e-2 --km-bins 50 ...

    # --modes tambien funciona sobre la cache de inyeccion
    # (cache_common_ssXX_<cond>_modes*.npz) seleccionando columnas.

Flujo:

    CARGA npz (+ seleccion de modos) -> trayectoria latente ->
    Chapman-Kolmogorov -> outlier cleaning (IQR-5) ->
    KM por P-splines (PSplineKMEstimator) -> densidad empirica ->
    potencial 1D por dimension + potencial multidimensional (IgA) ->
    save_potential + plots.

sfreq/dt provienen del propio npz (del run CD-HSA), no de ningun raw.
"""

from __future__ import annotations

import argparse
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ---------------------------------------------------------------------------
# Ensure package is importable
# ---------------------------------------------------------------------------
_SCRIPT_DIR = Path(__file__).resolve().parent
if str(_SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPT_DIR))

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.potential_reconstruction.km_tools_v2 import (
    extract_km_coefficients,
    plot_km_components,
    reconstruct_potential,
    reconstruct_potential_1D,
    plot_potential,
    plot_potential_2d,
    plot_potential_slice,
    plot_nonconservative_force_2d,
    plot_potential_combined_2d,
)
from src.potential_reconstruction.pspline_estimator import PSplineConfig

from src.latent_space_extraction.data_analysis_tools import outliers_cleaning

from src.latent_space_extraction.ck_test import chapman_kolmogorov_test

from src.utils.io import save_potential

from src.utils.config import CONFIGS, BASE_RESULTS_PATH

from src.plotters.trajectory_plots import plot_latent_trajectory
from src.plotters import (
    plot_latent_timeseries_zoom,
    plot_pipeline_energy_budget,
    plot_pipeline_flowchart,
)

# Reutilizar la carga de input del pipeline NW (fuente unica de verdad del
# formato cache/series y de la seleccion de modos por --modes).
from src.pipelines.test_iga_from_cdhsa_common_modes import (
    load_input,
    _parse_modes,
)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="KM (P-splines) + IgA potential reconstruction directly "
                    "from CD-HSA common-mode time series (.npz). No EEG, "
                    "no DB. Same interface as "
                    "test_iga_from_cdhsa_common_modes.py but drift/diffusion "
                    "are estimated with penalized P-splines instead of "
                    "Nadaraya-Watson kernels.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    # ---- Input ----
    parser.add_argument("--input", type=str, required=True,
                        help="Path to the exported .npz: either an IGA cache "
                             "(cache_common_ssXX_<cond>_modes*.npz: latent+meta) "
                             "or the full series file (common_mode_series.npz: "
                             "Y_raw/Y_center/Y_export+metadata).")
    # ---- Analysis ----
    parser.add_argument("--modes", type=str, default=None,
                        help="1-based CM indices to select (works for BOTH "
                             "formats: cache and series), e.g. '1,3'. "
                             "D = number of modes here. "
                             "Default: the modes already in the file.")
    parser.add_argument("--analysis-dim", type=int, default=None,
                        help="Number of latent dimensions for KM "
                             "(1 = univariate, 2 = pairwise). Default: "
                             "len(--modes) or all modes in the file.")
    parser.add_argument("--column", type=int, default=None,
                        help="If analysis-dim=1, which mode column to use "
                             "(0=first selected mode).")
    # ---- KM: grid + P-spline hyperparameters ----
    parser.add_argument("--km-bins", type=int, default=40,
                        help="Bins per dimension of the OUTPUT grid (centros "
                             "de celda evaluados; el ajuste P-spline es global "
                             "y NO depende de esta resolucion). (default 40)")
    parser.add_argument("--n-basis", type=int, default=8,
                        help="B-spline basis functions per dimension "
                             "(default 8)")
    parser.add_argument("--pspline-degree", type=int, default=3,
                        help="B-spline degree (default 3, cubico)")
    parser.add_argument("--penalty-order", type=int, default=2,
                        help="Order of the differencing penalty on "
                             "coefficients (default 2 = curvatura)")
    parser.add_argument("--lambda-drift", type=float, default=1e-3,
                        help="Smoothing penalty for the drift field "
                             "(anologo funcional del bandwidth NW; "
                             "menor = menos suave) (default 1e-3)")
    parser.add_argument("--lambda-diffusion", type=float, default=1e-3,
                        help="Smoothing penalty for the second-moment "
                             "fields (default 1e-3)")
    parser.add_argument("--domain-quantile", type=float, default=0.005,
                        help="Robust quantile for the fit domain (default "
                             "0.005 descarta colas con soporte pobre)")
    parser.add_argument("--domain-padding", type=float, default=0.05,
                        help="Fraction of robust range padded to each side "
                             "of the fit domain (default 0.05)")
    parser.add_argument("--grid-margin", type=float, default=0.30,
                        help="Extra margin per side of the OUTPUT grid so the "
                             "IgA density mask does not touch the border "
                             "(default 0.30, validado en 2D)")
    # ---- Save ----
    parser.add_argument("--save-potential", action="store_true", default=True)
    parser.add_argument("--no-save-potential", action="store_true")
    # ---- Output ----
    parser.add_argument("--out-dir", type=str, default=None,
                        help="Directory to save plots (default: BASE_RESULTS_PATH)")
    return parser.parse_args()


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------


def main() -> int:
    args = _parse_args()
    overall_t0 = time.time()

    save_potential_flag = args.save_potential and not args.no_save_potential

    input_path = Path(args.input).expanduser()
    if not input_path.is_file():
        print(f"[ERROR] No existe --input: {input_path}")
        return 1

    # -----------------------------------------------------------------
    # Output directory
    # -----------------------------------------------------------------
    out_base = Path(args.out_dir) if args.out_dir else Path(BASE_RESULTS_PATH)
    latent, info = load_input(input_path, args.modes)

    subj = info.get("subject")
    cond = info.get("condition")
    tag = (f"ss{subj:02d}_{cond}" if subj is not None and cond else
           input_path.stem.replace("cache_common_", "").replace("cache_", ""))
    modes_label = "".join(str(m) for m in (info.get("modes") or []))

    out_dir = out_base / "cdhsa_common_modes_pspline" / tag / f"modes{modes_label}"
    out_dir.mkdir(parents=True, exist_ok=True)

    sfreq = float(info.get("sfreq") or 100.0)
    dt = 1.0 / sfreq
    spec_label = "cdhsa_common_modes_pspline"

    print("=" * 70)
    print("  CD-HSA COMMON MODES -> KM (P-SPLINES) + IgA POTENTIAL RECONSTRUCTION")
    print("=" * 70)
    print(f"  Input               : {input_path} ({info['format']} format)")
    print(f"  Subject/condition   : {tag}")
    print(f"  Modes (CM, 1-based) : {info.get('modes')}")
    print(f"  L / depth           : {info.get('L')} / {info.get('depth')}")
    print(f"  sfreq / dt          : {sfreq:.2f} Hz / {dt:.4f} s")
    print(f"  Latent shape        : {latent.shape}  (rows=time, cols=modes)")
    print(f"  Estimator           : P-splines (n_basis={args.n_basis}, "
          f"degree={args.pspline_degree}, penalty_order={args.penalty_order})")

    n_samples, latent_dim = latent.shape

    # =====================================================================
    # 1. SELECT DIMENSION(S) FOR KM ANALYSIS
    # =====================================================================
    # D se deriva de --modes: 1 modo -> 1D, 2 modos -> 2D. --analysis-dim
    # solo sirve para recortar (analizar menos columnas de las cargadas);
    # si contradice al numero de modos se avisa y gana --modes.
    analysis_dim = args.analysis_dim if args.analysis_dim is not None else latent_dim
    if analysis_dim != latent_dim:
        print(f"\n  [WARN] --analysis-dim ({analysis_dim}) != modos cargados "
              f"({latent_dim}); usando {latent_dim} columnas de --modes.")
        analysis_dim = latent_dim

    if analysis_dim == 1:
        col = args.column if args.column is not None else 0
        if col >= latent_dim:
            print(f"[ERROR] column ({col}) must be < latent-dim ({latent_dim})")
            return 1
        data = latent[:, col:col + 1]
        print(f"\n  Using latent column {col} (CM{(info['modes'] or [col+1])[col]}) "
              f"for 1D KM analysis")
    else:
        data = latent[:, :analysis_dim]
        print(f"\n  Using first {analysis_dim} latent columns for KM analysis")

    # =====================================================================
    # 2. CHAPMAN-KOLMOGOROV TEST
    # =====================================================================
    print("\n" + "=" * 70)
    print("  STAGE 1: CHAPMAN-KOLMOGOROV TEST")
    print("=" * 70)

    ck_result = chapman_kolmogorov_test(
        data,
        dt=dt,
        n_bins=20,
        threshold=0.15,
        plot=True,
        out_dir=out_dir,
        verbose=True,
    )

    if not ck_result["is_markovian"]:
        print("\n  [WARN] Latent space is NOT Markovian. KM results may be invalid.")
    else:
        print(f"\n  [OK] Markovian at tau* = {ck_result['tau_star']:.4f} s "
              f"({ck_result['tau_star_idx']} steps)")

    D = analysis_dim
    print(f"  Data shape for KM  : {data.shape}")

    # Plot trayectoria latente (x1 vs x2 en D=2, como el pipeline gedai)
    try:
        plot_latent_trajectory(
            latent,
            out_dir=out_dir,
            method_name=f"{spec_label}_CM{'_'.join(str(m) for m in (info.get('modes') or []))}",
        )
    except Exception as e:
        print(f"  [WARN] Error en plot de trayectoria latente: {e}")

    # Plot latent time series
    fig_ts, axes = plt.subplots(D, 1, figsize=(14, 2.5 * D), squeeze=False)
    for d in range(D):
        ax = axes[d, 0]
        ax.plot(data[:, d], lw=0.5)
        mode_id = (info.get("modes") or [d + 1])[d]
        ax.set_title(f"Common mode CM{mode_id}")
        ax.set_xlabel("sample")
        ax.set_ylabel("amplitude")
    plt.tight_layout()
    fig_ts.savefig(out_dir / "latent_timeseries.png", dpi=150)
    plt.close(fig_ts)
    print(f"  Saved latent_timeseries.png")

    try:
        plot_latent_timeseries_zoom(latent, sfreq=sfreq, out_dir=out_dir)
        print("  Saved latent_timeseries_zoom.png")
    except Exception as e:
        print(f"  [WARN] Error en plot de zoom latente: {e}")

    # =====================================================================
    # 3. OUTLIER CLEANING
    # =====================================================================
    print("\n" + "=" * 70)
    print("  STAGE 2: OUTLIER CLEANING (IQR-5)")
    print("=" * 70)

    data = outliers_cleaning(data, method="iqr", threshold=5)

    fig_ts, axes = plt.subplots(D, 1, figsize=(14, 2.5 * D), squeeze=False)
    for d in range(D):
        ax = axes[d, 0]
        ax.plot(data[:, d], lw=0.5)
        mode_id = (info.get("modes") or [d + 1])[d]
        ax.set_title(f"Common mode CM{mode_id} (after outlier cleaning)")
        ax.set_xlabel("sample")
        ax.set_ylabel("amplitude")
    plt.tight_layout()
    fig_ts.savefig(out_dir / "latent_timeseries_cleaned.png", dpi=150)
    plt.close(fig_ts)
    print(f"  Saved latent_timeseries_cleaned.png")

    # =====================================================================
    # 4. CONFIGURATION
    # =====================================================================
    config = CONFIGS['base_2D_model'].copy()
    config.update({
        "model_name": f"cdhsa_common_pspline_{tag}_modes{modes_label}_d{D}",
        "D": D,
        "bins": [args.km_bins] * D,
        "drift_components": list(range(D)),
        "diff_components": [(i, i) for i in range(D)] if D == 1
                           else [(i, j) for i in range(D) for j in range(i, D)],
        "degree": 2,
    })
    # Hiperparametros P-splines (se propagan en la config para trazabilidad)
    pspline_config = {
        "n_basis": args.n_basis,
        "degree": args.pspline_degree,
        "penalty_order": args.penalty_order,
        "lambda_drift": args.lambda_drift,
        "lambda_diffusion": args.lambda_diffusion,
        "domain_quantile": args.domain_quantile,
        "domain_padding": args.domain_padding,
        "grid_margin": args.grid_margin,
    }
    config["estimation_method"] = "p_splines"
    config["pspline"] = pspline_config
    # Validacion temprana de la config P-spline (antes del fit)
    try:
        PSplineConfig.from_any(pspline_config)
    except (ValueError, TypeError) as e:
        print(f"[ERROR] Config P-spline invalida: {e}")
        return 1
    print(f"\n  KM config (IgA): bins={config['bins']}, degree={config['degree']}")
    print(f"  P-spline config : {pspline_config}")

    # =====================================================================
    # 5. KM ESTIMATION POR P-SPLINES (sin bandwidth optimization)
    # =====================================================================
    print("\n" + "=" * 70)
    print("  STAGE 3: KM COEFFICIENT ESTIMATION -- P-SPLINES (global, no BW)")
    print("=" * 70)
    print("  (El ajuste es una regresion B-spline penalizada sobre pares "
          "consecutivos;\n   no hay bandwidth que optimizar como en la ruta "
          "Nadaraya-Watson.)")

    drift, diffusion, edges, est_info = extract_km_coefficients(
        data,
        bins=config["bins"],
        dt=dt,
        estimation_method="p_splines",
        pspline_config=pspline_config,
        return_estimation_info=True,
    )

    print(f"\n  Drift shape    : {drift.shape}")
    print(f"  Diffusion shape: {diffusion.shape}")
    print(f"  Bins (grid)    : {[len(e) for e in edges]}")
    print(f"  n_basis={est_info['n_basis']}, degree={est_info['degree']}, "
          f"penalty_order={est_info['penalty_order']}, "
          f"K={est_info['n_coefficients']} coeficientes")
    print(f"  lambda_drift={est_info['lambda_drift']:.2e}, "
          f"lambda_diffusion={est_info['lambda_diffusion']:.2e}, "
          f"grid_margin={est_info['grid_margin']:.2f}")
    print(f"  Dominio robusto: "
          f"[{np.round(est_info['domain_lo'], 3).tolist()} .. "
          f"{np.round(est_info['domain_hi'], 3).tolist()}]")
    print(f"  Drift RMSE por dim : {np.round(est_info['drift_rmse'], 4).tolist()}")
    print(f"  Drift R2 por dim   : {np.round(est_info['drift_r2'], 4).tolist()}")
    print(f"  D estimada: min eig (mediana)="
          f"{est_info['diffusion_min_eigenvalue_median']:.3e}, "
          f"cond (mediana)={est_info['diffusion_condition_median']:.1f}, "
          f"cond (max)={est_info['diffusion_condition_max']:.1f}")

    # =====================================================================
    # 6. EMPIRICAL DENSITY
    # =====================================================================
    print("\n" + "=" * 70)
    print("  STAGE 4: EMPIRICAL DENSITY")
    print("=" * 70)

    hist_edges = []
    for d in range(D):
        c = edges[d]
        half = (c[1] - c[0]) / 2.0 if len(c) > 1 else 0.5
        e = np.concatenate([[c[0] - half], c + half])
        hist_edges.append(e)

    density, _ = np.histogramdd(data, bins=hist_edges)
    density = density.astype(float)
    print(f"  Density shape: {density.shape}")

    # =====================================================================
    # 7. PLOT KM COMPONENTS
    # =====================================================================
    print("\n" + "=" * 70)
    print("  STAGE 5: PLOT KM COMPONENTS")
    print("=" * 70)

    figs_km = plot_km_components(
        drift, diffusion, edges,
        drift_components=config["drift_components"],
        diff_components=config["diff_components"],
        fixed_coords=None,
        theoretical=None,
        figsize=(12, 8),
    )
    for key, fname in [("drift", "km_components_drift.png"),
                       ("diffusion", "km_components_diffusion.png")]:
        fig_km = figs_km.get(key)
        if fig_km is None:
            continue

        fig_km.suptitle(
            f"{config['model_name'].upper()} -- KM components (P-splines)",
            fontsize=14,
        )
        fig_km.tight_layout(rect=[0, 0, 1, 0.95])
        fig_km.savefig(out_dir / fname, dpi=150)
        plt.close(fig_km)
    print(f"  Saved km components figures: km_components_drift.png, km_components_diffusion.png")

    # =====================================================================
    # 8. 1D POTENTIAL RECONSTRUCTION
    # =====================================================================
    print("\n" + "=" * 70)
    print("  STAGE 6: 1D POTENTIAL RECONSTRUCTION (IgA)")
    print("=" * 70)

    U_rec_1d = reconstruct_potential_1D(
        drift, diffusion, edges,
        density=density,
        degree=config["degree"],
    )

    fig_pot_1d = plot_potential(
        U_rec_1d, edges,
        theoretical=None,
        component_labels=[f"CM{(info['modes'] or [j + 1])[j]}" for j in range(D)],
        figsize=(5 * D, 4),
    )
    plt.suptitle(
        f"{config['model_name'].upper()} -- Reconstructed 1D potential (IgA, P-splines)"
    )
    plt.tight_layout()
    fig_pot_1d.savefig(out_dir / "potential_1d.png", dpi=150)
    plt.close(fig_pot_1d)
    print(f"  Saved potential_1d.png")

    # =====================================================================
    # 9. FULL MULTIDIMENSIONAL POTENTIAL RECONSTRUCTION
    # =====================================================================
    print("\n" + "=" * 70)
    print("  STAGE 7: FULL MULTIDIMENSIONAL POTENTIAL (IgA)")
    print("=" * 70)

    result_iga = reconstruct_potential(
        drift, diffusion, edges,
        density=density,
        method="iga",
        return_full=True,
        degree=config["degree"],
        decompose_helmholtz=True,
        density_threshold=0.01,
        rtol=1e-6,
        atol=1e-12,
        compute_stream_function=True,
    )

    U_rec = result_iga["potential"]
    print(f"\n  Reconstructed potential shape: {U_rec.shape}")
    print(f"  Method: Galerkin-B-spline (degree={config['degree']})")

    # Quality metrics
    rank_D = result_iga["rank_D"]
    condition_D = result_iga["condition_D"]
    frac_low_rank = np.mean(rank_D < D) if np.any(~np.isnan(rank_D)) else 0.0
    print(f"  Fraction cells with rank_D < {D}: {frac_low_rank:.2%}")
    print(f"  Condition D (median): {np.nanmedian(condition_D):.2e}")
    print(f"  Condition D (max)   : {np.nanmax(condition_D):.2e}")

    # Helmholtz metrics
    if "eta" in result_iga:
        eta = result_iga["eta"]
        is_eq = result_iga["is_equilibrium"]
        print(f"  Non-equilibrium metric eta: {eta:.4f}")
        print(f"  Detailed balance? {is_eq} (threshold eta < 0.1)")

    # =====================================================================
    # 9b. GUARDAR DATOS DEL POTENCIAL
    # =====================================================================
    if save_potential_flag:
        print("\n" + "-" * 50)
        print("  SAVING POTENTIAL DATA FOR POST-PROCESSING")
        print("-" * 50)

        metadata = {
            "source": "cdhsa_common_modes_pspline",
            "input_file": str(input_path),
            "subject": info.get("subject"),
            "task": info.get("condition"),
            "modes": info.get("modes"),
            "L": info.get("L"),
            "depth": info.get("depth"),
            "sfreq": sfreq,
            "latent_dim": latent_dim,
            "analysis_dim": D,
            "column": args.column if D == 1 else None,
            "estimation_method": "p_splines",
            "pspline_config": pspline_config,
            "pspline_diagnostics": {
                k: v for k, v in est_info.items()
                if k not in ("domain_lo", "domain_hi")
            },
        }

        potential_path = save_potential(
            result_iga=result_iga,
            edges=edges,
            density=density,
            config=config,
            out_dir=out_dir,
            metadata=metadata,
            filename="potential_data.npz",
        )
        print(f"  Potential data saved: {potential_path}")

    # =====================================================================
    # 10. PLOT POTENCIAL 2D / SLICES (D >= 2)
    # =====================================================================
    print("\n" + "=" * 70)
    print("  STAGE 8: PLOT POTENCIAL 2D / SLICES")
    print("=" * 70)

    if D == 2:
        fig_pot_2d = plot_potential_2d(
            U_rec, edges,
            title_est=f"{config['model_name'].upper()} -- Reconstructed (P-splines)",
            figsize=(12, 5),
            unify_colorbar=True,
            align_minima=True,
            align_to_zero=True,
            crop_to_valid=True,
            show_streamlines=False,
            stream_function=result_iga.get('stream_function'),
            reconstructed_field=result_iga.get('reconstructed_field'),
        )
        if fig_pot_2d is None:
            fig_pot_2d = plt.gcf()
        fig_pot_2d.savefig(out_dir / "potential_2d.png", dpi=150)
        plt.close(fig_pot_2d)
        print("  Saved potential_2d.png")

        fig_pot_2d = plot_potential_2d(
            U_rec, edges,
            title_est=f"{config['model_name'].upper()} -- Reconstructed (P-splines)",
            figsize=(12, 5),
            unify_colorbar=True,
            align_minima=True,
            align_to_zero=True,
            crop_to_valid=True,
            stream_function=result_iga.get('stream_function'),
            reconstructed_field=result_iga.get('reconstructed_field'),
        )
        if fig_pot_2d is None:
            fig_pot_2d = plt.gcf()
        fig_pot_2d.savefig(out_dir / "potential_2d_streamlines.png", dpi=150)
        plt.close(fig_pot_2d)
        print("  Saved potential_2d_streamlines.png")

        if "residual" in result_iga:
            residual = result_iga["residual"]
            r_norm = np.sqrt(np.nansum(residual**2, axis=0))
            x_c, y_c = edges
            X, Y = np.meshgrid(x_c, y_c, indexing="ij")
            fig_res = plt.figure(figsize=(6, 5))
            plt.contourf(X, Y, np.nan_to_num(r_norm, nan=0), levels=20, cmap="magma")
            plt.colorbar(label="||r||")
            plt.xlabel("x")
            plt.ylabel("y")
            plt.title(f"Residuo Helmholtz (no-equilibrio) -- {config['model_name'].upper()}")
            plt.axis("equal")
            plt.tight_layout()
            fig_res.savefig(out_dir / "potential_2d_residual.png", dpi=150)
            plt.close(fig_res)
            print("  Saved potential_2d_residual.png")

        if result_iga.get('nonconservative_force') is not None:
            fig_v = plot_nonconservative_force_2d(
                result_iga['nonconservative_force'], edges,
                title=f"Fuerza no-conservativa v = f + D·∇U — {config['model_name'].upper()}",
                crop_to_valid=True,
            )
            fig_v.savefig(out_dir / "potential_2d_nonconservative_force.png", dpi=150)
            plt.close(fig_v)
            print("  Saved potential_2d_nonconservative_force.png")

        if (result_iga.get('reconstructed_field') is not None
                or result_iga.get('nonconservative_force') is not None):
            fig_comb = plot_potential_combined_2d(
                U_rec, edges,
                stream_function=result_iga.get('stream_function'),
                nonconservative_force=result_iga.get('nonconservative_force'),
                reconstructed_field=result_iga.get('reconstructed_field'),
                title=f"{config['model_name'].upper()} — U (fondo) + v (flechas rojas) + streamlines (blanco)",
                crop_to_valid=True,
            )
            fig_comb.savefig(out_dir / "potential_2d_combined.png", dpi=150)
            plt.close(fig_comb)
            print("  Saved potential_2d_combined.png")

    elif D >= 3:
        dim_pairs = [(i, j) for i in range(min(D, 3)) for j in range(i + 1, min(D, 3))]
        for dims in dim_pairs:
            fig_slice = plot_potential_slice(
                U_rec, edges, dims=dims,
                fixed_coords={d: 0.0 for d in range(D) if d not in dims},
                title=f"{config['model_name'].upper()} -- Reconstructed (slice x{dims[0]+1}-x{dims[1]+1})",
                figsize=(12, 5),
                unify_colorbar=True,
                align_minima=True,
                align_to_zero=True,
                crop_to_valid=True,
            )
            if fig_slice is None:
                fig_slice = plt.gcf()
            fname = f"potential_slice_x{dims[0]+1}_x{dims[1]+1}.png"
            fig_slice.savefig(out_dir / fname, dpi=150)
            plt.close(fig_slice)
            print(f"  Saved {fname}")
    else:
        print("  (Skipping 2D/slice plots for D=1)")

    # =====================================================================
    # 11. SUMMARY
    # =====================================================================
    try:
        plot_pipeline_energy_budget(
            X_filtered=None,
            meta={"pipeline": {"stage1": "hankel",
                                "stage2": "cdhsa_common_modes",
                                "stage3": "pspline_km_iga"},
                  "export": info},
            latent=latent, out_dir=out_dir,
        )
        print("  Saved pipeline_energy_budget.png")
    except Exception as e:
        print(f"  [WARN] Error en plot energy budget: {e}")

    try:
        plot_pipeline_flowchart(
            meta={"pipeline": {"stage1": "hankel",
                               "stage2": "cdhsa_common_modes",
                               "stage3": "pspline_km_iga"}},
            out_dir=out_dir,
            l_freq=1.0, h_freq=40.0,
            n_channels=19, sfreq=sfreq,
        )
        print("  Saved pipeline_flowchart.png")
    except Exception as e:
        print(f"  [WARN] Error en plot flowchart: {e}")

    total_time = time.time() - overall_t0
    print("\n" + "=" * 70)
    print("  PIPELINE COMPLETED SUCCESSFULLY")
    print("=" * 70)
    print(f"  Input              : {input_path}")
    print(f"  Subject/condition  : {tag}")
    print(f"  Modes (CM)         : {info.get('modes')}")
    print(f"  Estimator          : P-splines (n_basis={args.n_basis}, "
          f"lambda_drift={args.lambda_drift:g}, "
          f"lambda_diffusion={args.lambda_diffusion:g})")
    print(f"  Analysis dim       : {D}"
          + (f" (column {args.column})" if D == 1 and args.column is not None else ""))
    print(f"  Total wall-clock   : {total_time:.1f} s")
    print(f"  Output saved to    : {out_dir.absolute()}")
    if save_potential_flag:
        print(f"  Potential data     : {out_dir / 'potential_data.npz'}")

    return 0


if __name__ == "__main__":
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        sys.exit(main())
