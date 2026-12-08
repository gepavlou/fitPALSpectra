from __future__ import annotations

import csv
import json
import os
from datetime import datetime
from pathlib import Path

import numpy as np


def create_run_output_dir(project_root: Path, spectrum_path: Path) -> Path:
    """
    Create a unique output directory for this run:
        outputs/<spectrum_stem>_<YYYYMMDD_HHMMSS>/
    """
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    spectrum_name = spectrum_path.stem

    out_dir = project_root / "outputs" / f"{spectrum_name}_{timestamp}"
    out_dir.mkdir(parents=True, exist_ok=True)

    return out_dir


def software_versions() -> dict:
    """
    Versions of fitPALSpectra, Python and the libraries used in a run
    (written to environment.json in every output directory).
    """
    import platform
    from importlib import metadata

    from . import __version__

    versions = {
        "fitPALSpectra": __version__,
        "python": platform.python_version(),
        "platform": platform.platform(),
    }
    for dist in ("numpy", "scipy", "matplotlib", "pandas", "plotly"):
        try:
            versions[dist] = metadata.version(dist)
        except metadata.PackageNotFoundError:
            versions[dist] = "not installed"
    return versions


def build_text_report(labels, params, sigma, ia, chi2, dofs, statistic="neyman", software=None,
                      at_bounds=None) -> str:
    lines = []
    lines.append("PALS fit results")
    lines.append("================\n")
    if software:
        lines.append(
            f"Software:     fitPALSpectra {software['fitPALSpectra']}, Python {software['python']}, "
            f"NumPy {software['numpy']}, SciPy {software['scipy']}"
        )
    if statistic == "poisson":
        lines.append("Statistic:    Poisson deviance (likelihood chi^2); 'Chi^2' below is the deviance")
    else:
        lines.append("Statistic:    chi^2 with data weights d_i = max(sqrt(y_i), 1)")
    lines.append(f"Chi^2:        {chi2:.6f}")
    lines.append(f"DOF:          {dofs}")
    lines.append(f"Chi^2_red:    {chi2 / dofs:.6f}\n")
    if at_bounds:
        lines.append("WARNING:      parameters on a bound: " + ", ".join(at_bounds))
        lines.append("              their uncertainties are not valid; try other start values or wider [bounds]\n")
    lines.append("Parameters:")
    lines.append("  name                value         error        fitted")
    lines.append("  ----                -----         -----        ------")

    for name, val, err, flag in zip(labels, params, sigma, ia):
        lines.append(f"  {name:18s} {val:12.6g}  {err:12.6g}    {int(flag)}")

    return "\n".join(lines)


def export_text_report(path, report_str) -> None:
    path = Path(path)
    with open(path, "w", encoding="utf-8") as f:
        f.write(report_str)


def export_csv_row(path, data_file, labels, params, sigma, ia, chi2, dofs) -> None:
    path = Path(path)
    file_exists = path.exists()

    with open(path, "a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)

        if not file_exists:
            header = ["file", "chi2", "chi2_red", "dofs"]
            for name in labels:
                header.append(name)
                header.append(name + "_err")
                header.append(name + "_fitted")
            writer.writerow(header)

        row = [data_file, chi2, chi2 / dofs, dofs]
        for val, err, flag in zip(params, sigma, ia):
            row.append(val)
            row.append(err)
            row.append(int(flag))

        writer.writerow(row)


def export_fit_curve(path, time, y, f_model, dy) -> None:
    path = Path(path)
    residuals = (np.asarray(y, dtype=float) - np.asarray(f_model, dtype=float)) / np.asarray(dy, dtype=float)
    arr = np.column_stack([time, y, f_model, residuals])
    header = "time_ns data_counts fit_counts residuals_normalized"
    np.savetxt(path, arr, header=header)


def export_matrix(path, matrix) -> None:
    path = Path(path)
    np.savetxt(path, np.asarray(matrix, dtype=float))


def ensure_output_dir(path) -> None:
    """
    Ensure that the parent directory of a file path exists.
    """
    path = Path(path)
    if path.parent and not path.parent.exists():
        os.makedirs(path.parent, exist_ok=True)


def _to_serializable(obj):
    """
    Convert NumPy objects into plain Python types for JSON export.
    """
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.floating, np.integer)):
        return obj.item()
    return obj


def export_json(path, data) -> None:
    """
    Export arbitrary structured data as pretty JSON.
    """
    path = Path(path)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False, default=_to_serializable)


def build_fit_json(labels, params, sigma, ia, chi2, dofs, at_bounds=None):
    """
    Structured JSON version of the fit report.
    """
    return {
        "chi2": float(chi2),
        "dofs": int(dofs),
        "chi2_red": float(chi2 / dofs),
        "parameters_at_bounds": list(at_bounds or []),
        "parameters": [
            {
                "name": str(name),
                "value": float(val),
                "error": float(err),
                "fitted": int(flag),
            }
            for name, val, err, flag in zip(labels, params, sigma, ia)
        ],
    }


def build_curve_json(time, y, f_model, dy):
    """
    Structured JSON export of fitted curve data.
    """
    time = np.asarray(time, dtype=float)
    y = np.asarray(y, dtype=float)
    f_model = np.asarray(f_model, dtype=float)
    dy = np.asarray(dy, dtype=float)

    residuals = (y - f_model) / dy

    return {
        "columns": ["time_ns", "data_counts", "fit_counts", "residuals_normalized"],
        "data": [
            [float(t), float(yy), float(ff), float(rr)]
            for t, yy, ff, rr in zip(time, y, f_model, residuals)
        ],
    }


def build_matrix_json(labels, ia, sigma, matrix, kind="covariance"):
    """
    Structured JSON for covariance/correlation matrices.

    Includes both:
    - full matrix (including fixed parameters)
    - active-only matrix (fitted parameters only)
    """
    labels = list(labels)
    ia = np.asarray(ia, dtype=int)
    sigma = np.asarray(sigma, dtype=float)
    matrix = np.asarray(matrix, dtype=float)

    active_idx = np.where(ia == 1)[0]

    return {
        "kind": str(kind),
        "labels_full": labels,
        "fitted_flags": ia.tolist(),
        "errors_full": sigma.tolist(),
        "matrix_full": matrix.tolist(),
        "active_indices": active_idx.tolist(),
        "labels_active": [labels[i] for i in active_idx],
        "errors_active": [float(sigma[i]) for i in active_idx],
        "matrix_active": matrix[np.ix_(active_idx, active_idx)].tolist(),
    }