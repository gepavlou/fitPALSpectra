from __future__ import annotations

from pathlib import Path

import numpy as np
from scipy.optimize import curve_fit


def _gaussian(x, A, mu, sigma, C):
    return A * np.exp(-(x - mu) ** 2 / (2.0 * sigma ** 2)) + C


def detect_window_gaussian(
    channel_counts: np.ndarray,
    window_size: int = 101,
    threshold: float = 100,
    gauss_window: int = 80,
    gauss_n_sigma: float = 3.0,
) -> tuple[int, int, int]:
    """
    Automatic window detection using a Gaussian fit to the prompt peak.

    Returns:
        (start_idx, peak_idx, end_idx) in 0-based indices.
    """
    n = len(channel_counts)
    pk = int(np.argmax(channel_counts))

    left = max(pk - gauss_window, 0)
    right = min(pk + gauss_window, n - 1)

    x = np.arange(left, right + 1, dtype=float)
    y = channel_counts[left:right + 1].astype(float)

    A0 = y.max() - y.min()
    mu0 = float(pk)
    sigma0 = max(gauss_window / 4.0, 1.0)
    C0 = y.min()
    p0 = (A0, mu0, sigma0, C0)

    try:
        popt, _ = curve_fit(_gaussian, x, y, p0=p0, maxfev=5000)
        _, mu, sigma, _ = popt
        mu = np.clip(mu, 0, n - 1)
        sigma = max(abs(sigma), 1.0)
    except Exception:
        mu = float(pk)
        sigma = max(gauss_window / 4.0, 1.0)

    peak_idx = int(round(mu))
    start_idx = max(int(round(mu - gauss_n_sigma * sigma)), 0)

    cmean = np.convolve(channel_counts, np.ones(window_size), "valid") / window_size
    end_idx = n - 1
    for i in range(len(cmean) - 1, -1, -1):
        if cmean[i] >= threshold:
            end_idx = i + window_size // 2
            break
    end_idx = min(end_idx, n - 1)

    if end_idx <= start_idx:
        end_idx = n - 1

    return start_idx, peak_idx, end_idx

def load_spectrum_file(filename, use_header_metadata=False):
    filename = Path(filename)
    with open(filename, "r", encoding="utf-8") as f:
        lines = f.readlines()

    metadata = {}

    if use_header_metadata and len(lines) >= 4:
        try:
            metadata["title"] = lines[0].strip()
            metadata["dt"] = float(lines[1].strip())
            metadata["meta3"] = lines[2].strip()
            metadata["fwhm_guess"] = float(lines[3].strip())
        except Exception:
            metadata = {}

        data_start = 4
    else:
        data_start = 0

    channel_counts = np.array(
        [int(count) for line in lines[data_start:] for count in line.split()],
        dtype=int,
    )

    channel_numbers = np.arange(1, len(channel_counts) + 1, dtype=int)

    return channel_numbers, channel_counts, metadata

def choose_fit_window(
    channel_counts: np.ndarray,
    fit_start_mode: str = "auto_fraction",
    window_size: int = 101,
    threshold: float = 100,
    start_fraction: float = 2 / 3,
    manual_start: int | None = None,
    manual_peak: int | None = None,
    manual_end: int | None = None,
) -> tuple[int, int, int]:
    """
    Decide the fitting window and peak channel.

    Returns:
        start_channel, peak_channel, end_channel (all 1-based)
    """
    n_channels = len(channel_counts)
    mode = fit_start_mode.lower()

    if mode == "manual_channels":
        if manual_start is None or manual_peak is None or manual_end is None:
            raise ValueError("manual_channels mode requires manual_start, manual_peak, manual_end.")
        start_channel = int(manual_start)
        peak_channel = int(manual_peak)
        end_channel = int(manual_end)

    elif mode == "auto_fraction":
        peak_idx = int(np.argmax(channel_counts))
        peak_value = channel_counts[peak_idx]
        target = start_fraction * peak_value

        auto_start_idx = 0
        for i in range(peak_idx, -1, -1):
            if channel_counts[i] <= target:
                auto_start_idx = i
                break

        cmean = np.convolve(channel_counts, np.ones(window_size), "valid") / window_size
        end_idx = 0
        for i in range(len(cmean) - 1, -1, -1):
            if cmean[i] >= threshold:
                end_idx = i + window_size // 2
                break

        start_channel = auto_start_idx + 1
        peak_channel = peak_idx + 1
        end_channel = end_idx + 1

    elif mode == "auto_gaussian":
        start_idx, peak_idx, end_idx = detect_window_gaussian(
            channel_counts=channel_counts,
            window_size=window_size,
            threshold=threshold,
        )
        start_channel = start_idx + 1
        peak_channel = peak_idx + 1
        end_channel = end_idx + 1

    else:
        raise ValueError(f"Unknown fit_start_mode: {fit_start_mode}")

    start_channel = max(1, start_channel)
    end_channel = min(end_channel, n_channels)

    if end_channel <= start_channel:
        end_channel = n_channels

    return start_channel, peak_channel, end_channel


def prepare_fit_arrays(
    channel_counts: np.ndarray,
    dt: float,
    start_channel: int,
    peak_channel: int,
    end_channel: int,
    min_dy: float = 1.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """
    Build time, y, dy arrays for the selected fit window.

    Returns:
        time, y, dy, n
    """
    start_idx = start_channel - 1
    end_idx_excl = end_channel

    y = channel_counts[start_idx:end_idx_excl].astype(float)
    n = len(y)

    dy = np.sqrt(np.abs(y))
    dy = np.maximum(dy, float(min_dy))

    k = np.arange(start_channel, start_channel + n, dtype=float)
    time = (k - peak_channel) * dt

    return time, y, dy, n