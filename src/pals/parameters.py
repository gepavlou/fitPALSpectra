from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from .config import parse_list


@dataclass(frozen=True)
class ParameterSizes:
    k_s: int
    k_0: int
    k_g: int


def build_param_labels(k_s: int, k_0: int, k_g: int) -> list[str]:
    labels: list[str] = []
    labels.append("s_source")
    labels += [f"I_source_{j+1}" for j in range(k_s)]
    labels += [f"tau_source_{j+1}" for j in range(k_s)]
    labels.append("s_sample")
    labels += [f"I_sample_{j+1}" for j in range(k_0)]
    labels += [f"tau_sample_{j+1}" for j in range(k_0)]
    labels.append("T0")
    labels += [f"Delta_p_{p+1}" for p in range(k_g)]
    labels += [f"omega_p_{p+1}" for p in range(k_g)]
    labels += [f"FWHM_p_{p+1}" for p in range(k_g)]
    labels.append("BG")
    return labels


def build_params_from_config(cfg) -> tuple[np.ndarray, np.ndarray, int, int, int, list[str]]:
    """
    Build:
      - params: full parameter vector
      - ia: fit flags (1 = fit, 0 = fixed)
      - k_s, k_0, k_g
      - labels
    """

    # ----- IRF -----
    k_g = cfg.getint("irf", "k_g")
    fwhm = np.array(parse_list(cfg["irf"]["fwhm"]), dtype=float)
    shift = np.array(parse_list(cfg["irf"]["shift"]), dtype=float)
    omega = np.array(parse_list(cfg["irf"]["omega"]), dtype=float)

    fit_fwhm = np.array(parse_list(cfg["irf"]["fit_fwhm"], int), dtype=int)
    fit_shift = np.array(parse_list(cfg["irf"]["fit_shift"], int), dtype=int)
    fit_omega = np.array(parse_list(cfg["irf"]["fit_omega"], int), dtype=int)

    if not (len(fwhm) == len(shift) == len(omega) == k_g):
        raise ValueError("IRF arrays must all have length k_g.")

    if not (len(fit_fwhm) == len(fit_shift) == len(fit_omega) == k_g):
        raise ValueError("IRF fit-flag arrays must all have length k_g.")

    # ----- SOURCE -----
    use_source = cfg.get("source", "use_source", fallback="yes").lower() in ("yes", "true", "1")
    k_s = cfg.getint("source", "k_s") if use_source else 0

    if k_s > 0:
        I_j_source = np.array(parse_list(cfg["source"]["intensity"]), dtype=float)
        tau_source = np.array(parse_list(cfg["source"]["tau"]), dtype=float)
        fit_I_source = np.array(parse_list(cfg["source"]["fit_intensity"], int), dtype=int)
        fit_tau_source = np.array(parse_list(cfg["source"]["fit_tau"], int), dtype=int)

        if not (len(I_j_source) == len(tau_source) == k_s):
            raise ValueError("Source intensity/tau arrays must have length k_s.")
        if not (len(fit_I_source) == len(fit_tau_source) == k_s):
            raise ValueError("Source fit-flag arrays must have length k_s.")
    else:
        I_j_source = np.zeros(0, dtype=float)
        tau_source = np.zeros(0, dtype=float)
        fit_I_source = np.zeros(0, dtype=int)
        fit_tau_source = np.zeros(0, dtype=int)

    # ----- SAMPLE -----
    k_0 = cfg.getint("sample", "k_0")
    I_j = np.array(parse_list(cfg["sample"]["intensity"]), dtype=float)
    tau = np.array(parse_list(cfg["sample"]["tau"]), dtype=float)
    fit_I = np.array(parse_list(cfg["sample"]["fit_intensity"], int), dtype=int)
    fit_tau = np.array(parse_list(cfg["sample"]["fit_tau"], int), dtype=int)

    if not (len(I_j) == len(tau) == k_0):
        raise ValueError("Sample intensity/tau arrays must have length k_0.")
    if not (len(fit_I) == len(fit_tau) == k_0):
        raise ValueError("Sample fit-flag arrays must have length k_0.")

    # ----- MIXTURE -----
    s_source = cfg.getfloat("mixture", "s_source")
    s_sample = cfg.getfloat("mixture", "s_sample")
    fit_s_source = cfg.getint("mixture", "fit_s_source")
    fit_s_sample = cfg.getint("mixture", "fit_s_sample")

    # ----- BACKGROUND -----
    BG = cfg.getfloat("background", "BG")
    fit_BG = cfg.getint("background", "fit_BG")

    # ----- T0 -----
    T0 = cfg.getfloat("T0", "T0")
    fit_T0 = cfg.getint("T0", "fit_T0")

    params_list: list[float] = []
    ia_list: list[int] = []

    params_list.append(s_source)
    ia_list.append(fit_s_source)

    params_list.extend(I_j_source.tolist())
    ia_list.extend(fit_I_source.tolist())

    params_list.extend(tau_source.tolist())
    ia_list.extend(fit_tau_source.tolist())

    params_list.append(s_sample)
    ia_list.append(fit_s_sample)

    params_list.extend(I_j.tolist())
    ia_list.extend(fit_I.tolist())

    params_list.extend(tau.tolist())
    ia_list.extend(fit_tau.tolist())

    params_list.append(T0)
    ia_list.append(fit_T0)

    params_list.extend(shift.tolist())
    ia_list.extend(fit_shift.tolist())

    params_list.extend(omega.tolist())
    ia_list.extend(fit_omega.tolist())

    # Important: keep storing FWHM, not sigma, to preserve current behavior.
    params_list.extend(fwhm.tolist())
    ia_list.extend(fit_fwhm.tolist())

    params_list.append(BG)
    ia_list.append(fit_BG)

    params = np.array(params_list, dtype=float)
    ia = np.array(ia_list, dtype=int)
    labels = build_param_labels(k_s, k_0, k_g)

    if len(params) != len(labels) or len(params) != len(ia):
        raise RuntimeError("Internal error: parameter vector, labels, and fit flags differ in length.")

    return params, ia, k_s, k_0, k_g, labels


def unpack_params(params: np.ndarray, k_s: int, k_0: int, k_g: int) -> dict[str, Any]:
    """
    Unpack the full parameter vector into named fields.
    """
    params = np.asarray(params, dtype=float)

    idx = 0
    s_source = params[idx]
    idx += 1

    I_j_source = params[idx:idx + k_s]
    idx += k_s

    lifetime_source = params[idx:idx + k_s]
    idx += k_s

    s_sample = params[idx]
    idx += 1

    I_j = params[idx:idx + k_0]
    idx += k_0

    lifetime = params[idx:idx + k_0]
    idx += k_0

    T_0 = params[idx]
    idx += 1

    Delta_p = params[idx:idx + k_g]
    idx += k_g

    omega_p = params[idx:idx + k_g]
    idx += k_g

    fwhm = params[idx:idx + k_g]
    idx += k_g

    BG = params[idx]
    idx += 1

    if idx != len(params):
        raise ValueError(
            f"Parameter unpacking consumed {idx} entries, but params has length {len(params)}."
        )

    s_p = fwhm / (2.0 * np.sqrt(2.0 * np.log(2.0)))

    return {
        "s_source": s_source,
        "I_j_source": I_j_source,
        "lifetime_source": lifetime_source,
        "s_sample": s_sample,
        "I_j": I_j,
        "lifetime": lifetime,
        "T_0": T_0,
        "Delta_p": Delta_p,
        "omega_p": omega_p,
        "fwhm": fwhm,
        "s_p": s_p,
        "BG": BG,
    }


def pack_active_to_full(p_active: np.ndarray, p_all: np.ndarray, ia: np.ndarray) -> np.ndarray:
    """
    Insert active parameters into the full parameter vector.
    """
    full = np.array(p_all, dtype=float, copy=True)
    full[np.asarray(ia) == 1] = np.asarray(p_active, dtype=float)
    return full


def lifetime_order_permutation(params, k_s, k_0, k_g, sort_source=True, sort_sample=True):
    """
    Return the index array perm such that params[perm] lists the source and
    the sample components in order of increasing lifetime, each intensity
    moving with its lifetime. The same perm reorders the fit flags, the
    uncertainties and the rows/columns of the covariance and correlation
    matrices, so that all reported quantities stay consistent.
    """
    p = np.asarray(params, dtype=float)
    perm = np.arange(len(p))

    idx_s_source = 0
    idx_I_source = 1
    idx_tau_source = idx_I_source + k_s

    idx_s_sample = idx_tau_source + k_s
    idx_I_sample = idx_s_sample + 1
    idx_tau_sample = idx_I_sample + k_0

    if sort_source and k_s > 1:
        order = np.argsort(p[idx_tau_source:idx_tau_source + k_s], kind="stable")
        perm[idx_I_source:idx_I_source + k_s] = idx_I_source + order
        perm[idx_tau_source:idx_tau_source + k_s] = idx_tau_source + order

    if sort_sample and k_0 > 1:
        order = np.argsort(p[idx_tau_sample:idx_tau_sample + k_0], kind="stable")
        perm[idx_I_sample:idx_I_sample + k_0] = idx_I_sample + order
        perm[idx_tau_sample:idx_tau_sample + k_0] = idx_tau_sample + order

    return perm


def sort_components_by_lifetime(params, k_s, k_0, k_g, sort_source=True, sort_sample=True):
    """
    Return a copy of params where source/sample components are sorted
    by increasing lifetime, with intensities reordered consistently.
    """
    perm = lifetime_order_permutation(params, k_s, k_0, k_g, sort_source, sort_sample)
    return np.array(params, dtype=float, copy=True)[perm]