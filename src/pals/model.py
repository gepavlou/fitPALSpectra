from __future__ import annotations

import numpy as np
from scipy.special import erfc

from .parameters import pack_active_to_full, unpack_params


# ---------------------------------------------------------------------------
# Fit statistic
# ---------------------------------------------------------------------------
# "neyman"  : chi^2 with data-based weights d_i = max(sqrt(y_i), 1)  (default,
#             original behaviour)
# "poisson" : Poisson maximum likelihood via the deviance
#             D = 2 * sum[f_i - y_i + y_i ln(y_i / f_i)]
#             (Baker-Cousins likelihood chi^2). The signed deviance residuals
#             r_i = sign(y_i - f_i) * sqrt(2 [f_i - y_i + y_i ln(y_i / f_i)])
#             satisfy sum r_i^2 = D, so every optimizer, the TRF refinement and
#             the Jacobian-based covariance use the likelihood without further
#             changes. Unlike data-based weights, it does not bias low-count
#             channels (e.g. the background) downwards.
_VALID_STATISTICS = ("neyman", "poisson")
_STATISTIC = "neyman"


def set_statistic(name: str) -> None:
    """Select the fit statistic used by residuals_active() and objective()."""
    global _STATISTIC
    name = str(name).strip().lower()
    if name not in _VALID_STATISTICS:
        raise ValueError(f"Unknown fit statistic '{name}'; use one of {_VALID_STATISTICS}.")
    _STATISTIC = name


def get_statistic() -> str:
    return _STATISTIC


def residual_vector(y, f_model, dy):
    """Residuals whose sum of squares is the selected fit statistic."""
    y = np.asarray(y, dtype=float)
    f_model = np.asarray(f_model, dtype=float)
    if _STATISTIC == "neyman":
        return (y - f_model) / np.asarray(dy, dtype=float)
    # Poisson deviance residuals
    f = np.maximum(f_model, 1e-12)
    with np.errstate(divide="ignore", invalid="ignore"):
        ylogyf = np.where(y > 0, y * np.log(np.where(y > 0, y, 1.0) / f), 0.0)
    dev = np.maximum(2.0 * (f - y + ylogyf), 0.0)
    return np.sign(y - f) * np.sqrt(dev)


def psi(u, tau, s):
    """
    Vectorized version of Ψ(u; tau, s).

    Parameters
    ----------
    u : scalar or array-like
        Time shift.
    tau : float
        Lifetime.
    s : float
        Gaussian sigma.

    Returns
    -------
    np.ndarray
        Psi evaluated at u.
    """
    u = np.asarray(u, dtype=float)
    tau = float(tau)
    s = float(s)

    expo = -u / tau + 0.5 * (s**2) / (tau**2)
    #expo = np.clip(expo, -700, 700)   # avoid overflow
    term1 = np.exp(expo)
    term2 = erfc((s**2 - u * tau) / (np.sqrt(2.0) * s * tau))
    term3 = erfc(u / (np.sqrt(2.0) * s))

    out = 0.5 * (term1 * term2 + term3)
    #out = np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)
    return out

def build_M_matrices(
    time,
    dt,
    T_0,
    Delta_p,
    omega_p,
    s_p,
    lifetime_source,
    lifetime_sample,
    k_s,
    k_0,
    k_g,
):
    """
    Build source and sample component matrices.

    Returns
    -------
    M_source : ndarray, shape (n_time, k_s)
    M_sample : ndarray, shape (n_time, k_0)
    """
    time = np.asarray(time, dtype=float)
    Delta_p = np.asarray(Delta_p, dtype=float)
    omega_p = np.asarray(omega_p, dtype=float)
    s_p = np.asarray(s_p, dtype=float)
    lifetime_source = np.asarray(lifetime_source, dtype=float)
    lifetime_sample = np.asarray(lifetime_sample, dtype=float)

    n = len(time)

    M_source = np.zeros((n, k_s), dtype=float)
    M_sample = np.zeros((n, k_0), dtype=float)

    for p in range(k_g):
        u_lo = time - T_0 - Delta_p[p]
        u_hi = time + dt - T_0 - Delta_p[p]

        for j in range(k_s):
            M_source[:, j] += omega_p[p] * (
                psi(u_lo, lifetime_source[j], s_p[p])
                - psi(u_hi, lifetime_source[j], s_p[p])
            )

        for j in range(k_0):
            M_sample[:, j] += omega_p[p] * (
                psi(u_lo, lifetime_sample[j], s_p[p])
                - psi(u_hi, lifetime_sample[j], s_p[p])
            )

    return M_source, M_sample


def model_spectrum(
    time,
    dt,
    y,
    s_source,
    I_j_source,
    lifetime_source,
    k_s,
    s_sample,
    I_j,
    lifetime,
    k_0,
    T_0,
    Delta_p,
    omega_p,
    s_p,
    k_g,
    BG,
):
    """
    Build the model spectrum using PAScual-style global normalization.

    Returns
    -------
    f : ndarray
        Model counts.
    N : float
        Global normalization.
    """
    y = np.asarray(y, dtype=float)
    I_j_source = np.asarray(I_j_source, dtype=float)
    lifetime_source = np.asarray(lifetime_source, dtype=float)
    I_j = np.asarray(I_j, dtype=float)
    lifetime = np.asarray(lifetime, dtype=float)

    M_source, M_sample = build_M_matrices(
        time=time,
        dt=dt,
        T_0=T_0,
        Delta_p=Delta_p,
        omega_p=omega_p,
        s_p=s_p,
        lifetime_source=lifetime_source,
        lifetime_sample=lifetime,
        k_s=k_s,
        k_0=k_0,
        k_g=k_g,
    )

    S_source = M_source @ I_j_source if k_s > 0 else 0.0
    S_sample = M_sample @ I_j

    shape = s_source * S_source + s_sample * S_sample

    num = np.sum(y - BG)
    denom = np.sum(shape)

    if np.isclose(denom, 0.0):
        # The source/sample shape vanishes (e.g. all intensities ~ 0, which a global
        # search such as dual annealing can visit inside the bounds). The profiled
        # normalization is then undefined; use the background-only model, which gives
        # a finite but very poor fit statistic, so the optimizer simply moves away.
        # (Previously this raised ZeroDivisionError and aborted the whole fit.)
        N = 0.0
    else:
        N = num / denom
    f = BG + N * shape

    return f, N


def model_spectrum_from_params(params, time, y, dt, k_s, k_0, k_g):
    """
    Convenience wrapper: unpack parameter vector and build the model.

    Returns
    -------
    f_model : ndarray
    N : float
    unpacked : dict
        The unpacked parameter dictionary.
    """
    p = unpack_params(params, k_s, k_0, k_g)

    f_model, N = model_spectrum(
        time=time,
        dt=dt,
        y=y,
        s_source=p["s_source"],
        I_j_source=p["I_j_source"],
        lifetime_source=p["lifetime_source"],
        k_s=k_s,
        s_sample=p["s_sample"],
        I_j=p["I_j"],
        lifetime=p["lifetime"],
        k_0=k_0,
        T_0=p["T_0"],
        Delta_p=p["Delta_p"],
        omega_p=p["omega_p"],
        s_p=p["s_p"],
        k_g=k_g,
        BG=p["BG"],
    )

    return f_model, N, p


def objective(
    p_active,
    p_all,
    ia,
    time,
    y,
    dy,
    n,
    dt,
    k_s,
    k_0,
    k_g,
):
    """
    Chi-squared objective using normalized residuals.
    """
    params = pack_active_to_full(p_active, p_all, ia)

    f_model, _, _ = model_spectrum_from_params(
        params=params,
        time=time,
        y=y,
        dt=dt,
        k_s=k_s,
        k_0=k_0,
        k_g=k_g,
    )

    residuals = residual_vector(y, f_model, dy)
    return np.sum(residuals**2)


def residuals_active(
    p_active,
    p_all,
    ia,
    time,
    y,
    dy,
    n,
    dt,
    k_s,
    k_0,
    k_g,
):
    """
    Normalized residual vector for the currently active parameters.
    """
    params = pack_active_to_full(p_active, p_all, ia)

    f_model, _, _ = model_spectrum_from_params(
        params=params,
        time=time,
        y=y,
        dt=dt,
        k_s=k_s,
        k_0=k_0,
        k_g=k_g,
    )

    return residual_vector(y, f_model, dy)


def compute_constraints(params, k_s, k_0, k_g):
    """
    Equality constraints used in the augmented-Lagrangian and LM workflows.

    Returns
    -------
    ndarray, shape (4,)
        h = [
            sum(I_sample) - 1,
            sum(I_source) - 1,      (or 0 if no source)
            s_source + s_sample - 1,
            sum(omega_p) - 1
        ]
    """
    p = unpack_params(params, k_s, k_0, k_g)

    h1 = np.sum(p["I_j"]) - 1.0
    h2 = np.sum(p["I_j_source"]) - 1.0 if k_s > 0 else 0.0
    h3 = p["s_source"] + p["s_sample"] - 1.0
    h4 = np.sum(p["omega_p"]) - 1.0

    return np.array([h1, h2, h3, h4], dtype=float)