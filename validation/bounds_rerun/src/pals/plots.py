from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import plotly.graph_objects as go


PAPER_RC = {
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "axes.labelsize": 16,
    "axes.titlesize": 16,
    "xtick.labelsize": 13,
    "ytick.labelsize": 13,
    "legend.fontsize": 13,
    "figure.titlesize": 16,
    "axes.linewidth": 1.1,
    "xtick.direction": "in",
    "ytick.direction": "in",
    "xtick.top": True,
    "ytick.right": True,
    "savefig.bbox": "tight",
}


def _label_to_mathtext(label: str) -> str:
    """
    Convert internal parameter labels into compact mathtext labels for plots.
    Falls back to a readable text label if the pattern is unknown.
    """
    if label == "s_source":
        return r"$s_{\mathrm{src}}$"
    if label == "s_sample":
        return r"$s_{\mathrm{samp}}$"
    if label == "T0":
        return r"$T_0$"
    if label == "BG":
        return r"$B$"

    if label.startswith("I_source_"):
        idx = label.split("_")[-1]
        return rf"$I^{{\mathrm{{src}}}}_{{{idx}}}$"
    if label.startswith("tau_source_"):
        idx = label.split("_")[-1]
        return rf"$\tau^{{\mathrm{{src}}}}_{{{idx}}}$"
    if label.startswith("I_sample_"):
        idx = label.split("_")[-1]
        return rf"$I^{{\mathrm{{samp}}}}_{{{idx}}}$"
    if label.startswith("tau_sample_"):
        idx = label.split("_")[-1]
        return rf"$\tau^{{\mathrm{{samp}}}}_{{{idx}}}$"
    if label.startswith("Delta_p_"):
        idx = label.split("_")[-1]
        return rf"$\Delta_{{{idx}}}$"
    if label.startswith("omega_p_"):
        idx = label.split("_")[-1]
        return rf"$\omega_{{{idx}}}$"
    if label.startswith("FWHM_p_"):
        idx = label.split("_")[-1]
        return rf"$\mathrm{{FWHM}}_{{{idx}}}$"

    return label.replace("_", " ")


def plot_full_spectrum(channel_numbers, channel_counts, output_path, output_pdf=None, title=None, show=True):
    output_path = Path(output_path)
    output_pdf = Path(output_pdf) if output_pdf is not None else None

    with plt.rc_context(PAPER_RC):
        fig, ax = plt.subplots(figsize=(8.0, 5.2))
        ax.plot(channel_numbers, channel_counts, linestyle="none", marker=".", markersize=2.0, color="black")
        ax.set_xlabel("Channel")
        ax.set_ylabel("Counts")
        ax.set_yscale("log")
        ax.grid(True, which="both", alpha=0.25)
        if title is not None:
            ax.set_title(title)
        fig.savefig(output_path, dpi=300)
        if output_pdf is not None:
            fig.savefig(output_pdf)

        if show:
            plt.show(block=False)
            plt.pause(0.01)
        else:
            plt.close(fig)


def plot_extracted_window(
    channel_numbers,
    channel_counts,
    start_channel,
    peak_channel,
    end_channel,
    output_path,
    output_pdf=None,
    title=None,
    show=True,
):
    output_path = Path(output_path)
    output_pdf = Path(output_pdf) if output_pdf is not None else None

    channel_numbers = np.asarray(channel_numbers)
    channel_counts = np.asarray(channel_counts)
    inside = (channel_numbers >= start_channel) & (channel_numbers <= end_channel)

    with plt.rc_context(PAPER_RC):
        fig, ax = plt.subplots(figsize=(8.0, 5.2))
        ax.plot(
            channel_numbers[~inside],
            channel_counts[~inside],
            linestyle="none",
            marker=".",
            markersize=1.8,
            color="0.70",
            label="Excluded channels",
        )
        ax.plot(
            channel_numbers[inside],
            channel_counts[inside],
            linestyle="none",
            marker=".",
            markersize=2.0,
            color="black",
            label="Fit window",
        )

        ax.axvline(x=peak_channel, color="#009E73", linewidth=1.3, label="Peak channel")
        ax.axvline(x=start_channel, color="#D55E00", linewidth=1.3, label="Window limits")
        ax.axvline(x=end_channel, color="#D55E00", linewidth=1.3)

        ax.set_xlabel("Channel")
        ax.set_ylabel("Counts")
        ax.set_yscale("log")
        ax.grid(True, which="both", alpha=0.25)
        ax.legend(frameon=False, loc="best")
        if title is not None:
            ax.set_title(title)
        fig.savefig(output_path, dpi=300)
        if output_pdf is not None:
            fig.savefig(output_pdf)

        if show:
            plt.show(block=False)
            plt.pause(0.01)
        else:
            plt.close(fig)


def plot_fit(time, y, f_model, output_png, output_pdf=None, show=True):
    output_png = Path(output_png)
    output_pdf = Path(output_pdf) if output_pdf is not None else None

    with plt.rc_context(PAPER_RC):
        fig, ax = plt.subplots(figsize=(8.0, 5.2))
        ax.plot(time, y, linestyle="none", marker=".", markersize=3.0, color="black", label="Data")
        ax.plot(time, f_model, color="#D55E00", linewidth=2.0, label="Fit")
        ax.set_xlabel(r"Time $t$ (ns)")
        ax.set_ylabel("Counts")
        ax.set_yscale("log")
        ax.grid(True, which="both", alpha=0.25)
        ax.legend(frameon=False, loc="best")
        fig.savefig(output_png, dpi=300)

        if output_pdf is not None:
            fig.savefig(output_pdf)

        if show:
            plt.show(block=False)
            plt.pause(0.01)
        else:
            plt.close(fig)


def plot_correlation_heatmap(
    corr_matrix,
    labels,
    ia,
    output_path,
    output_pdf=None,
    title="Correlation matrix",
    active_only=True,
    show=False,
):
    """
    Save a paper-friendly heatmap of the fitted-parameter correlation matrix.

    By default only active/fitted parameters are shown. This avoids zero rows/columns
    from fixed parameters and makes the plot much more readable.
    """
    output_path = Path(output_path)
    output_pdf = Path(output_pdf) if output_pdf is not None else None
    corr_matrix = np.asarray(corr_matrix, dtype=float)
    labels = list(labels)
    ia = np.asarray(ia, dtype=int)

    if active_only:
        idx = np.where(ia == 1)[0]
        matrix = corr_matrix[np.ix_(idx, idx)]
        plot_labels = [_label_to_mathtext(labels[i]) for i in idx]
    else:
        matrix = corr_matrix
        plot_labels = [_label_to_mathtext(label) for label in labels]

    matrix = np.clip(matrix, -1.0, 1.0)

    size = max(5.5, 0.55 * len(plot_labels) + 2.2)
    with plt.rc_context(PAPER_RC):
        fig, ax = plt.subplots(figsize=(size, size))
        im = ax.imshow(matrix, cmap="RdBu_r", vmin=-1.0, vmax=1.0, interpolation="nearest")

        ax.set_xticks(np.arange(len(plot_labels)))
        ax.set_yticks(np.arange(len(plot_labels)))
        ax.set_xticklabels(plot_labels, rotation=45, ha="right", rotation_mode="anchor")
        ax.set_yticklabels(plot_labels)
        ax.tick_params(top=False, bottom=True, labeltop=False, labelbottom=True)
        ax.set_title(title)

        cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        cbar.set_ticks([-1.0, -0.5, 0.0, 0.5, 1.0])

        fig.savefig(output_path, dpi=300)
        if output_pdf is not None:
            fig.savefig(output_pdf)

        if show:
            plt.show(block=False)
            plt.pause(0.01)
        else:
            plt.close(fig)


def plot_simulated_spectrum(channel_numbers, counts, expected_counts, output_path, title=None, show=False):
    """Save a paper-friendly diagnostic plot for synthetic spectra."""
    output_path = Path(output_path)

    with plt.rc_context(PAPER_RC):
        fig, ax = plt.subplots(figsize=(8.0, 5.2))
        ax.plot(channel_numbers, counts, linestyle="none", marker=".", markersize=2.0, color="black", label="Simulated data")
        ax.plot(channel_numbers, expected_counts, color="#D55E00", linewidth=2.0, label="Noiseless expectation")
        ax.set_xlabel("Channel")
        ax.set_ylabel("Counts")
        ax.set_yscale("log")
        ax.grid(True, which="both", alpha=0.25)
        ax.legend(frameon=False, loc="best")
        if title is not None:
            ax.set_title(title)
        fig.savefig(output_path, dpi=300)

        if show:
            plt.show(block=False)
            plt.pause(0.01)
        else:
            plt.close(fig)


def plot_fit_interactive(time, y, f_model, output_html, log_y=True):
    output_html = Path(output_html)

    fig = go.Figure()

    fig.add_trace(
        go.Scatter(
            x=time,
            y=y,
            mode="markers",
            name="data",
            marker=dict(size=4),
        )
    )

    fig.add_trace(
        go.Scatter(
            x=time,
            y=f_model,
            mode="lines",
            name="fit",
        )
    )

    fig.update_layout(
        title="PALS fit",
        xaxis_title="Time (ns)",
        yaxis_title="Counts",
        template="plotly_white",
    )

    if log_y:
        fig.update_yaxes(type="log")

    fig.write_html(output_html, include_plotlyjs="cdn")
