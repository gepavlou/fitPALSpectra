from __future__ import annotations

import json
import shutil
import sys
from datetime import datetime
from pathlib import Path

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_PATH = PROJECT_ROOT / "src"
if str(SRC_PATH) not in sys.path:
    sys.path.insert(0, str(SRC_PATH))

from pals.config import load_config, parse_list
from pals.model import model_spectrum
from pals.plots import plot_simulated_spectrum
from pals.reports import export_json, software_versions


def make_output_dir(project_root: Path, sim_name: str) -> Path:
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = project_root / "outputs" / f"simulated_{sim_name}_{timestamp}"
    out_dir.mkdir(parents=True, exist_ok=True)
    return out_dir


def save_spectrometer_style_file(
    path: Path,
    title: str,
    dt: float,
    header_meta3: str,
    fwhm_guess: float,
    counts: np.ndarray,
    values_per_line: int = 10,
) -> None:
    with open(path, "w", encoding="utf-8") as f:
        f.write(f"{title}\n")
        f.write(f"{dt:.12g}\n")
        f.write(f"{header_meta3}\n")
        f.write(f"{fwhm_guess:.12g}\n")

        for i in range(0, len(counts), values_per_line):
            row = counts[i:i + values_per_line]
            f.write("\t" + "\t".join(str(int(x)) for x in row) + "\t\n")


def main():
    cfg_path = PROJECT_ROOT / "configs" / "simulate.ini"
    cfg = load_config(cfg_path)

    sim_name = cfg["simulation"].get("name", "test")
    random_seed = cfg["simulation"].getint("random_seed", fallback=None)
    n_channels = cfg["simulation"].getint("n_channels")
    dt = cfg["simulation"].getfloat("dt")
    total_counts = cfg["simulation"].getfloat("total_counts")
    background = cfg["simulation"].getfloat("background")
    peak_channel = cfg["simulation"].getint("peak_channel")
    header_meta3 = cfg["simulation"].get("header_meta3", "2")

    rng = np.random.default_rng(random_seed)

    k_g = cfg["irf"].getint("k_g")
    fwhm = np.array(parse_list(cfg["irf"]["fwhm"]), dtype=float)
    shift = np.array(parse_list(cfg["irf"]["shift"]), dtype=float)
    omega = np.array(parse_list(cfg["irf"]["omega"]), dtype=float)

    use_source = cfg["source"].getboolean("use_source", fallback=True)
    s_source = cfg["source"].getfloat("s_source") if use_source else 0.0
    tau_source = np.array(parse_list(cfg["source"]["tau"]), dtype=float) if use_source else np.zeros(0)
    I_source = np.array(parse_list(cfg["source"]["intensity"]), dtype=float) if use_source else np.zeros(0)
    k_s = len(tau_source)

    s_sample = cfg["sample"].getfloat("s_sample")
    tau_sample = np.array(parse_list(cfg["sample"]["tau"]), dtype=float)
    I_sample = np.array(parse_list(cfg["sample"]["intensity"]), dtype=float)
    k_0 = len(tau_sample)

    # Normalize user-provided fractions defensively.
    if k_s > 0:
        I_source = I_source / np.sum(I_source)
    I_sample = I_sample / np.sum(I_sample)

    s_total = s_source + s_sample
    if s_total <= 0:
        raise ValueError("s_source + s_sample must be positive.")
    s_source /= s_total
    s_sample /= s_total

    omega = omega / np.sum(omega)

    # Channel convention matching the fitter:
    # channel numbers are 1-based; time=0 at peak_channel.
    channel_numbers = np.arange(1, n_channels + 1)
    time = (channel_numbers - peak_channel) * dt

    s_p = fwhm / (2.0 * np.sqrt(2.0 * np.log(2.0)))

    # Build a unit-normalized model shape by calling model_spectrum with
    # arbitrary y/background and then extracting the decay part.
    dummy_y = np.ones_like(time, dtype=float)

    shape_counts, _ = model_spectrum(
        time=time,
        dt=dt,
        y=dummy_y,
        s_source=s_source,
        I_j_source=I_source,
        lifetime_source=tau_source,
        k_s=k_s,
        s_sample=s_sample,
        I_j=I_sample,
        lifetime=tau_sample,
        k_0=k_0,
        T_0=0.0,
        Delta_p=shift,
        omega_p=omega,
        s_p=s_p,
        k_g=k_g,
        BG=0.0,
    )

    shape = np.asarray(shape_counts, dtype=float)
    shape_sum = np.sum(shape)

    if shape_sum <= 0 or not np.isfinite(shape_sum):
        raise RuntimeError("Simulated model shape has invalid total area.")

    shape /= shape_sum

    expected_counts = total_counts * shape + background

    noise_model = cfg["noise"].get("model", "poisson").lower()

    if noise_model == "poisson":
        counts = rng.poisson(expected_counts)
    elif noise_model == "none":
        counts = np.rint(expected_counts).astype(int)
    else:
        raise ValueError(f"Unknown noise model: {noise_model}")

    out_dir = make_output_dir(PROJECT_ROOT, sim_name)

    spectrum_path = out_dir / f"{sim_name}.txt"
    truth_path = out_dir / "truth.json"
    config_used_path = out_dir / "simulate_used.ini"

    title = f"SIMULATED_{sim_name},total_counts_{total_counts:.6g}"

    save_spectrometer_style_file(
        path=spectrum_path,
        title=title,
        dt=dt,
        header_meta3=header_meta3,
        fwhm_guess=float(fwhm[0]),
        counts=counts,
    )

    truth = {
        "simulation": {
            "name": sim_name,
            "random_seed": random_seed,
            "n_channels": n_channels,
            "dt": dt,
            "total_counts_signal_only": total_counts,
            "background_counts_per_channel": background,
            "peak_channel": peak_channel,
            "noise_model": noise_model,
        },
        "source": {
            "use_source": use_source,
            "s_source": float(s_source),
            "tau": tau_source.tolist(),
            "intensity": I_source.tolist(),
        },
        "sample": {
            "s_sample": float(s_sample),
            "tau": tau_sample.tolist(),
            "intensity": I_sample.tolist(),
        },
        "irf": {
            "k_g": k_g,
            "fwhm": fwhm.tolist(),
            "shift": shift.tolist(),
            "omega": omega.tolist(),
        },
        "derived": {
            "shape_sum_before_normalization": float(shape_sum),
            "total_expected_counts_including_background": float(np.sum(expected_counts)),
            "total_observed_counts": int(np.sum(counts)),
        },
    }

    with open(truth_path, "w", encoding="utf-8") as f:
        json.dump(truth, f, indent=2)

    shutil.copy(cfg_path, config_used_path)
    export_json(out_dir / "environment.json", software_versions())

    plot_path = out_dir / f"{sim_name}.png"

    plot_simulated_spectrum(
        channel_numbers=channel_numbers,
        counts=counts,
        expected_counts=expected_counts,
        output_path=plot_path,
        title=title,
        show=False,
    )

    print("Simulation complete.")
    print(f"Saved spectrum: {spectrum_path}")
    print(f"Saved truth:    {truth_path}")
    print(f"Saved config:   {config_used_path}")
    print(f"Saved plot:     {plot_path}")


if __name__ == "__main__":
    main()