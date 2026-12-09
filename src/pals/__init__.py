__version__ = "1.0.1"

from .config import load_config, parse_list
from .parameters import (
    build_param_labels,
    build_params_from_config,
    unpack_params,
    pack_active_to_full,
    lifetime_order_permutation,
    sort_components_by_lifetime,
)
from .preprocess import (
    load_spectrum_file,
    choose_fit_window,
    prepare_fit_arrays,
    detect_window_gaussian,
)
from .model import (
    psi,
    build_M_matrices,
    model_spectrum,
    model_spectrum_from_params,
    objective,
    residuals_active,
    residual_vector,
    set_statistic,
    get_statistic,
    compute_constraints,
)
from .fit import (
    build_bounds_from_config,
    parameters_at_bounds,
    fit_unconstrained,
    augmented_objective,
    fit_augmented_lagrangian,
    residuals_active_augmented,
    compute_covariance_and_correlation,
    run_lm_refinement,
)
from .reports import (
    software_versions,
    build_text_report,
    export_text_report,
    export_csv_row,
    export_fit_curve,
    export_matrix,
    ensure_output_dir,
)
from .plots import (
    plot_full_spectrum,
    plot_extracted_window,
    plot_fit,
)

from .reports import (
    build_fit_json,
    build_curve_json,
    build_matrix_json,
    create_run_output_dir,
    export_json,
)
from .plots import plot_fit_interactive, plot_correlation_heatmap, plot_simulated_spectrum

__all__ = [
    "load_config",
    "parse_list",
    "build_param_labels",
    "build_params_from_config",
    "unpack_params",
    "pack_active_to_full",
    "lifetime_order_permutation",
    "sort_components_by_lifetime",
    "load_spectrum_file",
    "choose_fit_window",
    "prepare_fit_arrays",
    "detect_window_gaussian",
    "psi",
    "build_M_matrices",
    "model_spectrum",
    "model_spectrum_from_params",
    "objective",
    "residuals_active",
    "residual_vector",
    "set_statistic",
    "get_statistic",
    "compute_constraints",
    "build_bounds_from_config",
    "parameters_at_bounds",
    "fit_unconstrained",
    "augmented_objective",
    "fit_augmented_lagrangian",
    "residuals_active_augmented",
    "compute_covariance_and_correlation",
    "run_lm_refinement",
    "software_versions",
    "build_text_report",
    "export_text_report",
    "export_csv_row",
    "export_fit_curve",
    "export_matrix",
    "ensure_output_dir",
    "plot_full_spectrum",
    "plot_extracted_window",
    "plot_fit",
    "build_fit_json",
    "build_curve_json",
    "build_matrix_json",
    "create_run_output_dir",
    "export_json",
    "plot_fit_interactive",
    "plot_correlation_heatmap",
    "plot_simulated_spectrum",
]