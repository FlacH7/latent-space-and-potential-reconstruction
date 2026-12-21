#!/usr/bin/env python3
"""
test_iga_from_cdhsa_common_modes.py
====================================
Pipeline de Kramers-Moyal + IgA reconstruction para las **series
temporales de los modos comunes de CD-HSA** (paso A6), SIN cargar EEG
ni base de datos.

A diferencia de ``test_iga_from_eeg_latent_test_retest_gedai.py`` y
companeros (que necesitan el raw EEG de la DB para su Stage 0), este
pipeline toma directamente el ``.npz`` exportado por
``export_common_mode_timeseries.py`` (repo CD-HSA) y reconstruye el
potencial de los modos seleccionados.

Formatos de entrada aceptados (autodetectados por las claves del npz)
---------------------------------------------------------------------
1. **Cache de inyeccion** (``cache_common_ssXX_<cond>_modes....npz``):
   claves ``latent`` (K, n_sel) + ``meta`` (dict). Es la cache que el
   pipeline gedai cargaria con ``--cache-file``.
2. **Series completas** (``common_mode_series.npz``): claves
   ``Y_raw``/``Y_center`` (r0, K) + ``Y_export`` (n_sel, K) + metadatos.
   Con ``--modes 1,3`` se re-seleccionan modos de ``Y_center``
   (re-escalados a z-score) SIN regenerar el export.

Usage::

    # 1D: potencial de UN modo (D=1 automatico)
    python -m src.pipelines.test_iga_from_cdhsa_common_modes \\
        --input /ruta/common_mode_series.npz --modes 3 \\
        --out-dir results/cdhsa_common

    # 2D: par de modos -- NO hace falta --analysis-dim (D=2 automatico).
    # Genera potential_2d*.png (con rotacional/streamlines) y la
    # trayectoria latente x1 vs x2 (latent_trajectory_2d_*.png).
    python -m src.pipelines.test_iga_from_cdhsa_common_modes \\
        --input /ruta/common_mode_series.npz --modes 1,2 \\
        --out-dir results/cdhsa_common

    # --modes tambien funciona sobre la cache (selecciona columnas):
    python -m src.pipelines.test_iga_from_cdhsa_common_modes \\
        --input /ruta/iga_caches/cache_common_ss01_eyesclosed_modes12345.npz \\
        --modes 1,2 --out-dir results/cdhsa_common

Flujo (identico al pipeline gedai desde el punto donde ya hay latente):

    CARGA npz (+ seleccion de modos) -> trayectoria latente ->
    Chapman-Kolmogorov -> outlier cleaning (IQR-5) ->
    KM (optimal_bw + extract_km_coefficients) -> densidad empirica ->
    potencial 1D por dimension + potencial multidimensional (IgA) ->
    save_potential + plots.

D se determina solo: D = numero de modos de --modes (o los del npz).
--analysis-dim sigue disponible para recortar (p.ej. analizar solo la
primera columna), pero si contradice a --modes se avisa y se usa --modes.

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
from src.potential_reconstruction.bw_optimization import optimal_bw

from src.latent_space_extraction.data_analysis_tools import outliers_cleaning

from src.latent_space_extraction.ck_test import chapman_kolmogorov_test

from src.utils.io import save_potential

from src.utils.config import CONFIGS, BASE_RESULTS_PATH

from src.plotters.trajectory_plots import plot_latent_trajectory
from src.plotters import (
    plot_latent_timeseries_zoom,
    plot_pipeline_energy_budget,
    plot_pipeline_flowchart,
    setup_plotting_style,
)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="KM + IgA potential reconstruction directly from "
                    "CD-HSA common-mode time series (.npz). No EEG, no DB.",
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
    # ---- KM params ----
    parser.add_argument("--km-bins", type=int, default=40,
                        help="Bins per dimension for KM estimation (default 40)")
    # ---- Save ----
    parser.add_argument("--save-potential", action="store_true", default=True)
    parser.add_argument("--no-save-potential", action="store_true")
    # ---- Output ----
    parser.add_argument("--out-dir", type=str, default=None,
                        help="Directory to save plots (default: BASE_RESULTS_PATH)")
    return parser.parse_args()


# ---------------------------------------------------------------------------
# Input loading (cache or series formats)
# ---------------------------------------------------------------------------


def _parse_modes(modes_arg: str | None, r0: int) -> list[int] | None:
    """Parsear '--modes' ('1,3') a lista 1-based ordenada unica."""
    if modes_arg is None:
        return None
    try:
        modes = sorted({int(x) for x in modes_arg.split(",")})
    except ValueError:
        raise ValueError(f"--modes debe ser como '1,3', got: {modes_arg!r}")
    if modes[0] < 1 or modes[-1] > r0:
        raise ValueError(f"--modes fuera de rango 1..{r0}")
    return modes


def load_input(
    path: Path,
    modes_arg: str | None,
) -> tuple[np.ndarray, dict]:
    """Cargar el npz exportado y devolver (latent (K, D), info dict).

    Formato cache  -> latent directo (ya escalado por el export).
    Formato series -> seleccion de modos desde Y_center + z-score
                      (identico al escalado del export con --scale zscore).

    En ambos casos ``--modes`` selecciona columnas (1-based, orden
    ascendente), asi que ``--modes 1,2`` produce D=2 en cualquier formato.
    """
    with np.load(path, allow_pickle=True) as z:
        keys = set(z.files)

        # ------------------------------------------------------------------
        # Formato 1: cache de inyeccion (latent + meta)
        # ------------------------------------------------------------------
        if "latent" in keys and "meta" in keys:
            latent_full = np.asarray(z["latent"], dtype=float)
            meta = z["meta"].item()
            exp = meta.get("export", {}) if isinstance(meta, dict) else {}
            sel = meta.get("selected_indices") if isinstance(meta, dict) else None
            # r0 = total de modos comunes disponibles en el run CD-HSA
            r0 = (latent_full.shape[1] if not (isinstance(sel, list) and sel)
                  else max(max(sel), latent_full.shape[1]))

            modes = _parse_modes(modes_arg, r0)
            if modes is not None:
                # Mapa modo 1-based -> columna de latent_full: la cache trae
                # las columnas de selected_indices (1-based, ascendente).
                col_of = {m: i for i, m in enumerate(sel)} \
                    if isinstance(sel, list) and sel \
                    else {i + 1: i for i in range(latent_full.shape[1])}
                missing = [m for m in modes if m not in col_of]
                if missing:
                    raise ValueError(
                        f"--modes {missing} no estan en la cache "
                        f"(selected_indices={sel}). Usa el archivo de series "
                        "common_mode_series_ssXX_<cond>.npz para elegir "
                        "cualquier modo 1..r0."
                    )
                cols = [col_of[m] for m in modes]
                latent = np.ascontiguousarray(latent_full[:, cols])
            else:
                latent = latent_full
                modes = list(sel) if isinstance(sel, list) and sel \
                    else list(range(1, latent_full.shape[1] + 1))

            info = {
                "format": "cache",
                "subject": exp.get("subject"),
                "condition": exp.get("condition"),
                "sfreq": (exp.get("sfreq")
                          or (meta.get("preprocessing", {}).get("sfreq")
                              if isinstance(meta, dict) else None)),
                "modes": modes,
                "L": exp.get("L"),
                "depth": exp.get("depth"),
            }
            return latent, info

        # ------------------------------------------------------------------
        # Formato 2: series completas (Y_raw/Y_center/Y_export + metadata)
        # ------------------------------------------------------------------
        if "Y_center" in keys or "Y_export" in keys:
            Y_center = np.asarray(z["Y_center"], dtype=float) \
                if "Y_center" in keys else None
            Y_export = np.asarray(z["Y_export"], dtype=float)
            r0 = int(z["r0"]) if "r0" in keys else Y_center.shape[0] \
                if Y_center is not None else Y_export.shape[0]
            sel_idx0 = [int(v) - 1 for v in z["selected_idx0"]] \
                if "selected_idx0" in keys else list(range(Y_export.shape[0]))

            modes = _parse_modes(modes_arg, r0)
            if modes is not None:
                if Y_center is None:
                    raise ValueError(
                        "--modes requiere Y_center en el npz de series."
                    )
                sel_idx0 = [m - 1 for m in modes]
                Y = Y_center[sel_idx0, :]
                # z-score (igual que el export con --scale zscore)
                sd = Y.std(axis=1, keepdims=True)
                sd[sd == 0] = 1.0
                latent = (Y / sd).T
            else:
                latent = Y_export.T
                modes = [sel_idx0[j] + 1 for j in range(Y_export.shape[0])]
            info = {
                "format": "series",
                "subject": int(z["subject"]) if "subject" in keys else None,
                "condition": str(z["condition"]) if "condition" in keys else None,
                "sfreq": float(z["sfreq"]) if "sfreq" in keys else 100.0,
                "modes": modes,
                "L": int(z["L"]) if "L" in keys else None,
                "depth": int(z["depth"]) if "depth" in keys else None,
            }
            return np.ascontiguousarray(latent), info

    raise ValueError(
        f"{path} no es ni cache (latent+meta) ni series (Y_center/Y_export). "
        "Genera el archivo con export_common_mode_timeseries.py (repo CD-HSA)."
    )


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

    out_dir = out_base / "cdhsa_common_modes" / tag / f"modes{modes_label}"
    out_dir.mkdir(parents=True, exist_ok=True)

    sfreq = float(info.get("sfreq") or 100.0)
    dt = 1.0 / sfreq
    spec_label = "cdhsa_common_modes"

    print("=" * 70)
    print("  CD-HSA COMMON MODES -> KM + IgA POTENTIAL RECONSTRUCTION")
    print("=" * 70)
    print(f"  Input              : {input_path} ({info['format']} format)")
    print(f"  Subject/condition   : {tag}")
    print(f"  Modes (CM, 1-based): {info.get('modes')}")
    print(f"  L / depth          : {info.get('L')} / {info.get('depth')}")
    print(f"  sfreq / dt         : {sfreq:.2f} Hz / {dt:.4f} s")
    print(f"  Latent shape       : {latent.shape}  (rows=time, cols=modes)")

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
        "model_name": f"cdhsa_common_{tag}_modes{modes_label}_d{D}",
        "D": D,
        "bins": [args.km_bins] * D,
        "drift_components": list(range(D)),
        "diff_components": [(i, i) for i in range(D)],
        "degree": 2,
    })
    print(f"\n  KM config: {config}")

    # =====================================================================
    # 5. BANDWIDTH OPTIMISATION
    # =====================================================================
    print("\n" + "=" * 70)
    print("  STAGE 3: BANDWIDTH OPTIMISATION")
    print("=" * 70)

    result_bw = optimal_bw(
        data=data,
        bins=config["bins"],
        dt=dt,
        p=2,
        kernel="epanechnikov",
        theoretical=None,
        sigma_smooth=1.0,
        n_candidates=30,
        n_jobs=-1 if D + config["degree"] <= 4 else 1,
        plot=True,
        auto_weight=True,
    )
    bw_opt = result_bw["optimal_bw"]
    print(f"\n  Optimal bandwidth: {bw_opt:.4f}")
    print(f"  Drift error: {result_bw['error_drift'][result_bw['optimal_idx']]:.4f}")
    print(f"  Diffusion error: {result_bw['error_diff'][result_bw['optimal_idx']]:.4f}")

    if "fig" in result_bw:
        result_bw["fig"].savefig(out_dir / "bw_optimisation.png", dpi=150)
        plt.close(result_bw["fig"])

    # =====================================================================
    # 6. ESTIMATE KM COEFFICIENTS
    # =====================================================================
    print("\n" + "=" * 70)
    print("  STAGE 4: KM COEFFICIENT ESTIMATION")
    print("=" * 70)

    drift, diffusion, edges = extract_km_coefficients(
        data,
        bins=config["bins"],
        p=2,
        bw=bw_opt,
        kernel="epanechnikov",
        dt=dt,
        sigma_smooth=1.0,
        density_threshold=0.01,
    )

    print(f"\n  Drift shape    : {drift.shape}")
    print(f"  Diffusion shape: {diffusion.shape}")
    print(f"  Bins           : {[len(e) for e in edges]}")

    # =====================================================================
    # 7. EMPIRICAL DENSITY
    # =====================================================================
    print("\n" + "=" * 70)
    print("  STAGE 5: EMPIRICAL DENSITY")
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
    # 8. PLOT KM COMPONENTS
    # =====================================================================
    print("\n" + "=" * 70)
    print("  STAGE 6: PLOT KM COMPONENTS")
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

        fig_km.suptitle("...", fontsize=14)
        fig_km.tight_layout(rect=[0, 0, 1, 0.95])
        fig_km.savefig(out_dir / fname, dpi=150)
        plt.close(fig_km)
    print(f"  Saved km components figures: km_components_drift.png, km_components_diffusion.png")

    # =====================================================================
    # 9. 1D POTENTIAL RECONSTRUCTION
    # =====================================================================
    print("\n" + "=" * 70)
    print("  STAGE 7: 1D POTENTIAL RECONSTRUCTION (IgA)")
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
        f"{config['model_name'].upper()} -- Reconstructed 1D potential (IgA)"
    )
    plt.tight_layout()
    fig_pot_1d.savefig(out_dir / "potential_1d.png", dpi=150)
    plt.close(fig_pot_1d)
    print(f"  Saved potential_1d.png")

    # =====================================================================
    # 10. FULL MULTIDIMENSIONAL POTENTIAL RECONSTRUCTION
    # =====================================================================
    print("\n" + "=" * 70)
    print("  STAGE 8: FULL MULTIDIMENSIONAL POTENTIAL (IgA)")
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
    # 10b. GUARDAR DATOS DEL POTENCIAL
    # =====================================================================
    if save_potential_flag:
        print("\n" + "-" * 50)
        print("  SAVING POTENTIAL DATA FOR POST-PROCESSING")
        print("-" * 50)

        metadata = {
            "source": "cdhsa_common_modes",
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
    # 11. PLOT POTENCIAL 2D / SLICES (D >= 2)
    # =====================================================================
    print("\n" + "=" * 70)
    print("  STAGE 9: PLOT POTENCIAL 2D / SLICES")
    print("=" * 70)

    if D == 2:
        fig_pot_2d = plot_potential_2d(
            U_rec, edges,
            title_est=f"{config['model_name'].upper()} -- Reconstructed",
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
            title_est=f"{config['model_name'].upper()} -- Reconstructed",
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
    # 12. SUMMARY
    # =====================================================================
    try:
        plot_pipeline_energy_budget(
            X_filtered=None,
            meta={"pipeline": {"stage1": "hankel",
                                "stage2": "cdhsa_common_modes",
                                "stage3": "top_n"},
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
                               "stage3": "top_n"}},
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
    print(f"  Subject/condition   : {tag}")
    print(f"  Modes (CM)         : {info.get('modes')}")
    print(f"  Analysis dim       : {D}"
          + (f" (column {args.column})" if D == 1 and args.column is not None else ""))
    print(f"  Total wall-clock    : {total_time:.1f} s")
    print(f"  Output saved to     : {out_dir.absolute()}")
    if save_potential_flag:
        print(f"  Potential data      : {out_dir / 'potential_data.npz'}")

    return 0


if __name__ == "__main__":
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        sys.exit(main())
