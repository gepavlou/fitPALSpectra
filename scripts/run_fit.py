from __future__ import annotations

import shutil
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_PATH = PROJECT_ROOT / "src"
if str(SRC_PATH) not in sys.path:
    sys.path.insert(0, str(SRC_PATH))

import numpy as np

from pals.config import load_config
from pals.fit import fit_augmented_lagrangian, fit_unconstrained, run_lm_refinement
from pals.model import model_spectrum_from_params, residuals_active
from pals.parameters import build_params_from_config
from pals.plots import (
    plot_correlation_heatmap,
    plot_extracted_window,
    plot_fit,
    plot_fit_interactive,
    plot_full_spectrum,
)
from pals.preprocess import choose_fit_window, load_spectrum_file, prepare_fit_arrays
from pals.reports import (
    build_curve_json,
    build_fit_json,
    build_matrix_json,
    build_text_report,
    create_run_output_dir,
    ensure_output_dir,
    export_csv_row,
    export_fit_curve,
    export_json,
    export_matrix,
    export_text_report,
)


def main():
    project_root = PROJECT_ROOT
    cfg_path = project_root / "configs" / "pals.ini"
    cfg = load_config(cfg_path)

    data_file = cfg["general"]["data_file"]
    spectrum_path = project_root / "data" / data_file

    window_size = cfg.getint("preprocess", "window_size", fallback=101)
    threshold = cfg.getint("preprocess", "threshold", fallback=100)
    dt = cfg.getfloat("preprocess", "dt")

    fit_start_mode = cfg["preprocess"].get("fit_start_mode", "auto_fraction").lower()
    fit_start_fraction = cfg["preprocess"].getfloat("fit_start_fraction", fallback=2 / 3)

    manual_start = cfg["preprocess"].getint("manual_start_channel", fallback=None)
    manual_peak = cfg["preprocess"].getint("manual_peak_channel", fallback=None)
    manual_end = cfg["preprocess"].getint("manual_end_channel", fallback=None)

    use_header = cfg.getboolean("io", "use_header_metadata", fallback=False)

    channel_numbers, channel_counts, metadata = load_spectrum_file(
        spectrum_path,
        use_header_metadata=use_header
    )

    dt = cfg.getfloat("preprocess", "dt", fallback=None)

    if use_header and "dt" in metadata:
        dt = metadata["dt"]    

    if use_header and metadata:
        print("\nLoaded metadata:")
        for k, v in metadata.items():
            print(f"  {k}: {v}")

    start_channel, peak_channel, end_channel = choose_fit_window(
        channel_counts=channel_counts,
        fit_start_mode=fit_start_mode,
        window_size=window_size,
        threshold=threshold,
        start_fraction=fit_start_fraction,
        manual_start=manual_start,
        manual_peak=manual_peak,
        manual_end=manual_end,
    )

    print(f"start={start_channel}, peak={peak_channel}, end={end_channel}")

    time, y, dy, n = prepare_fit_arrays(
        channel_counts=channel_counts,
        dt=dt,
        start_channel=start_channel,
        peak_channel=peak_channel,
        end_channel=end_channel,
        min_dy=1.0,
    )

    params, ia, k_s, k_0, k_g, labels = build_params_from_config(cfg)

    use_constraints = cfg["fit"].getboolean("use_constraints", False)

    if use_constraints:
        p_coarse, chi2_coarse, dofs_coarse = fit_augmented_lagrangian(
            params,
            ia,
            time,
            y,
            dy,
            n,
            dt,
            k_s,
            k_0,
            k_g,
            cfg,
        )
    else:
        p_coarse, chi2_coarse, dofs_coarse = fit_unconstrained(
            params,
            ia,
            time,
            y,
            dy,
            n,
            dt,
            k_s,
            k_0,
            k_g,
            cfg,
        )

    use_lm = cfg["fit"].getboolean("use_lm_refinement", False)

    if use_lm:
        print("\n=== Running LM/TRF refinement ===")
        p_optimized, sigma_params, cov_matrix, corr_matrix = run_lm_refinement(
            p_coarse,
            ia,
            time,
            y,
            dy,
            n,
            dt,
            k_s,
            k_0,
            k_g,
            cfg,
        )
    else:
        print("\n=== Skipping LM refinement ===")
        p_optimized = p_coarse.copy()
        sigma_params = np.zeros_like(ia, dtype=float)
        cov_matrix = None
        corr_matrix = None

    f_model, _, _ = model_spectrum_from_params(
        params=p_optimized,
        time=time,
        y=y,
        dt=dt,
        k_s=k_s,
        k_0=k_0,
        k_g=k_g,
    )

    res_pure = residuals_active(
        p_optimized[ia == 1],
        p_optimized,
        ia,
        time,
        y,
        dy,
        n,
        dt,
        k_s,
        k_0,
        k_g,
    )
    final_chi_squared = np.sum(res_pure**2)
    dofs = n - np.sum(ia)

    report_str = build_text_report(
        labels,
        p_optimized,
        sigma_params,
        ia,
        final_chi_squared,
        dofs,
    )

    print(report_str)

    output_dir = create_run_output_dir(project_root, spectrum_path)
    print(f"Saving outputs to: {output_dir}")    

    txt_path = output_dir / "fit.txt"
    csv_path = project_root / "outputs" / "all_fits_summary.csv"  # keep global summary
    curve_path = output_dir / "curve.txt"
    cov_path = output_dir / "covariance.txt"
    corr_path = output_dir / "correlation.txt"

    full_plot_path = output_dir / "full.png"
    full_plot_pdf_path = output_dir / "full.pdf"
    extracted_plot_path = output_dir / "extracted.png"
    extracted_plot_pdf_path = output_dir / "extracted.pdf"
    fit_png_path = output_dir / "fit.png"
    fit_pdf_path = output_dir / "fit.pdf"
    shutil.copy(cfg_path, output_dir / "pals_used.ini")

    fit_json_path = output_dir / "fit.json"
    curve_json_path = output_dir / "curve.json"
    cov_json_path = output_dir / "covariance.json"
    corr_json_path = output_dir / "correlation.json"    
    fit_html_log_path = output_dir / "fit_interactive_log.html"
    fit_html_lin_path = output_dir / "fit_interactive_linear.html"
    corr_heatmap_path = output_dir / "correlation_heatmap_active.png"
    corr_heatmap_pdf_path = output_dir / "correlation_heatmap_active.pdf"

    export_json(
        fit_json_path,
        build_fit_json(labels, p_optimized, sigma_params, ia, final_chi_squared, dofs),
    )

    export_json(
        curve_json_path,
        build_curve_json(time, y, f_model, dy),
    )

    if use_lm:
        export_json(
            cov_json_path,
            build_matrix_json(labels, ia, sigma_params, cov_matrix, kind="covariance"),
        )
        export_json(
            corr_json_path,
            build_matrix_json(labels, ia, sigma_params, corr_matrix, kind="correlation"),
        )

    for path in [
        txt_path,
        csv_path,
        curve_path,
        cov_path,
        corr_path,
        full_plot_path,
        full_plot_pdf_path,
        extracted_plot_path,
        extracted_plot_pdf_path,
        fit_png_path,
        fit_pdf_path,
        corr_heatmap_path,
        corr_heatmap_pdf_path,
    ]:
        ensure_output_dir(path)

    export_text_report(txt_path, report_str)
    export_csv_row(
        csv_path,
        data_file,
        labels,
        p_optimized,
        sigma_params,
        ia,
        final_chi_squared,
        dofs,
    )
    export_fit_curve(curve_path, time, y, f_model, dy)

    if use_lm:
        export_matrix(cov_path, cov_matrix)
        export_matrix(corr_path, corr_matrix)
        plot_correlation_heatmap(
            corr_matrix=corr_matrix,
            labels=labels,
            ia=ia,
            output_path=corr_heatmap_path,
            output_pdf=corr_heatmap_pdf_path,
            title="Correlation matrix",
            active_only=True,
            show=False,
        )

    plot_full_spectrum(
        channel_numbers=channel_numbers,
        channel_counts=channel_counts,
        output_path=full_plot_path,
        output_pdf=full_plot_pdf_path,
        title=spectrum_path.name,
        show=True,
    )

    plot_extracted_window(
        channel_numbers=channel_numbers,
        channel_counts=channel_counts,
        start_channel=start_channel,
        peak_channel=peak_channel,
        end_channel=end_channel,
        output_path=extracted_plot_path,
        output_pdf=extracted_plot_pdf_path,
        title=spectrum_path.name,
        show=True,
    )

    plot_fit(
        time=time,
        y=y,
        f_model=f_model,
        output_png=fit_png_path,
        output_pdf=fit_pdf_path,
        show=True,
    )

    plot_fit_interactive(time, y, f_model, fit_html_log_path, log_y=True)
    plot_fit_interactive(time, y, f_model, fit_html_lin_path, log_y=False)    


if __name__ == "__main__":
    main()