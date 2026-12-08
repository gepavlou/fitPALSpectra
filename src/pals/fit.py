from __future__ import annotations

import inspect

import numpy as np
from scipy.optimize import dual_annealing, least_squares, minimize

from .model import compute_constraints, objective, residuals_active
from .parameters import pack_active_to_full


def _dual_annealing_seed(cfg) -> dict:
    """
    Optional reproducible random state for dual annealing.

    [fit] seed = <integer> makes dual-annealing runs reproducible; if absent or
    'none', SciPy draws a fresh random state (original behaviour). SciPy >= 1.15
    names the argument 'rng', older versions 'seed'.
    """
    raw = cfg["fit"].get("seed", "none").strip().lower()
    if raw in ("", "none"):
        return {}
    seed = int(raw)
    if "rng" in inspect.signature(dual_annealing).parameters:
        return {"rng": seed}
    return {"seed": seed}


def build_bounds_from_config(cfg, k_s: int, k_0: int, k_g: int, ia: np.ndarray):
    """
    Build per-parameter bounds from the [bounds] section.

    Returns
    -------
    bounds_all : list[tuple[float, float]] | None
        Bounds for the full parameter vector.
    bounds_active : list[tuple[float, float]] | None
        Bounds only for active parameters (ia == 1).
    """
    if "bounds" not in cfg:
        return None, None

    b = cfg["bounds"]

    s_source_min = b.getfloat("s_source_min", 0.0)
    s_source_max = b.getfloat("s_source_max", 1.0)
    s_sample_min = b.getfloat("s_sample_min", 0.0)
    s_sample_max = b.getfloat("s_sample_max", 1.0)

    I_source_min = b.getfloat("I_source_min", 0.0)
    I_source_max = b.getfloat("I_source_max", 1.0)
    I_sample_min = b.getfloat("I_sample_min", 0.0)
    I_sample_max = b.getfloat("I_sample_max", 1.0)

    tau_source_min = b.getfloat("tau_source_min", 0.01)
    tau_source_max = b.getfloat("tau_source_max", 100.0)
    tau_min = b.getfloat("tau_min", 0.01)
    tau_max = b.getfloat("tau_max", 100.0)

    T0_min = b.getfloat("T0_min", -1.0)
    T0_max = b.getfloat("T0_max", 1.0)

    Delta_min = b.getfloat("Delta_min", -0.5)
    Delta_max = b.getfloat("Delta_max", 0.5)

    omega_min = b.getfloat("omega_min", 0.0)
    omega_max = b.getfloat("omega_max", 2.0)

    fwhm_min = b.getfloat("fwhm_min", 0.01)
    fwhm_max = b.getfloat("fwhm_max", 1.0)

    BG_min = b.getfloat("BG_min", 0.0)
    BG_max = b.getfloat("BG_max", 1e9)

    lower: list[float] = []
    upper: list[float] = []

    # s_source
    lower.append(s_source_min)
    upper.append(s_source_max)

    # I_j_source
    for _ in range(k_s):
        lower.append(I_source_min)
        upper.append(I_source_max)

    # tau_source
    for _ in range(k_s):
        lower.append(tau_source_min)
        upper.append(tau_source_max)

    # s_sample
    lower.append(s_sample_min)
    upper.append(s_sample_max)

    # I_j
    for _ in range(k_0):
        lower.append(I_sample_min)
        upper.append(I_sample_max)

    # tau
    for _ in range(k_0):
        lower.append(tau_min)
        upper.append(tau_max)

    # T0
    lower.append(T0_min)
    upper.append(T0_max)

    # Delta_p
    for _ in range(k_g):
        lower.append(Delta_min)
        upper.append(Delta_max)

    # omega_p
    for _ in range(k_g):
        lower.append(omega_min)
        upper.append(omega_max)

    # fwhm
    for _ in range(k_g):
        lower.append(fwhm_min)
        upper.append(fwhm_max)

    # BG
    lower.append(BG_min)
    upper.append(BG_max)

    if len(lower) != len(upper):
        raise RuntimeError("Internal error: lower/upper bounds length mismatch.")

    bounds_all = list(zip(lower, upper))
    bounds_active = [bnd for bnd, flag in zip(bounds_all, ia) if flag == 1]

    return bounds_all, bounds_active


def parameters_at_bounds(params, ia, labels, cfg, k_s: int, k_0: int, k_g: int, rtol: float = 1e-6):
    """
    Names of the fitted parameters that ended on a lower or upper bound of [bounds].

    A parameter on a bound is not at an interior minimum: its uncertainty from the
    covariance matrix is not valid, and other start values (or seeds) or wider bounds
    may give a better fit.
    """
    bounds_all, _ = build_bounds_from_config(cfg, k_s, k_0, k_g, ia)
    if bounds_all is None:
        return []
    at_bounds = []
    for name, value, flag, (lo, hi) in zip(labels, params, ia, bounds_all):
        tol = rtol * max(1.0, abs(lo), abs(hi))
        if flag == 1 and (abs(value - lo) <= tol or abs(value - hi) <= tol):
            at_bounds.append(str(name))
    return at_bounds


def fit_unconstrained(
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
):
    """
    Run the coarse fit without explicit constraints.

    Supported methods
    -----------------
    - nelder-mead
    - powell
    - dual_annealing
    """
    method = cfg["fit"].get("method", "nelder-mead").lower()
    maxiter = cfg["fit"].getint("maxiter", 2000)

    # Bounds are used by every method (Nelder-Mead included), so no optimizer can
    # leave the physical parameter region defined in [bounds].
    _, bounds_active = build_bounds_from_config(cfg, k_s, k_0, k_g, ia)
    if bounds_active is None and method == "dual_annealing":
        raise ValueError("Dual Annealing requires a [bounds] section.")

    p_active0 = np.asarray(params, dtype=float)[np.asarray(ia) == 1]

    if method in ("nelder-mead", "powell"):
        scipy_method = "Nelder-Mead" if method == "nelder-mead" else "Powell"

        minimize_kwargs = {
            "method": scipy_method,
            "options": {"maxiter": maxiter, "disp": True},
        }
        if bounds_active is not None:
            minimize_kwargs["bounds"] = bounds_active

        res = minimize(
            objective,
            p_active0,
            args=(params, ia, time, y, dy, n, dt, k_s, k_0, k_g),
            **minimize_kwargs,
        )

        p_opt = pack_active_to_full(res.x, params, ia)

    elif method == "dual_annealing":
        if bounds_active is None:
            raise ValueError("dual_annealing requires bounds.")

        res = dual_annealing(
            objective,
            bounds=bounds_active,
            args=(params, ia, time, y, dy, n, dt, k_s, k_0, k_g),
            **_dual_annealing_seed(cfg),
        )

        p_opt = pack_active_to_full(res.x, params, ia)

    else:
        raise ValueError(f"Unknown fit method: {method}")

    res_pure = residuals_active(
        p_opt[np.asarray(ia) == 1],
        p_opt,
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
    chi2 = np.sum(res_pure**2)
    dofs = n - np.sum(ia)

    return p_opt, chi2, dofs


def augmented_objective(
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
    lambdas,
    rho,
):
    """
    Augmented-Lagrangian objective:
        chi2 + 0.5 * rho * ||h + lambda/rho||^2
    """
    params = pack_active_to_full(p_active, p_all, ia)

    chi2 = objective(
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
    )

    h = compute_constraints(params, k_s, k_0, k_g)
    penalty = 0.5 * rho * np.sum((h + np.asarray(lambdas, dtype=float) / rho) ** 2)

    return chi2 + penalty


def fit_augmented_lagrangian(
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
):
    """
    Run coarse fitting with augmented-Lagrangian constraint handling.
    """
    method = cfg["fit"].get("method", "nelder-mead").lower()
    maxiter = cfg["fit"].getint("maxiter", 2000)
    max_outer = cfg["fit"].getint("max_outer", 5)
    rho = cfg["fit"].getfloat("rho0", 1000.0)

    # Bounds are used by every method (Nelder-Mead included), so no optimizer can
    # leave the physical parameter region defined in [bounds].
    _, bounds_active = build_bounds_from_config(cfg, k_s, k_0, k_g, ia)
    if bounds_active is None and method == "dual_annealing":
        raise ValueError("Dual Annealing requires a [bounds] section.")

    p_all = np.asarray(params, dtype=float).copy()
    p_active = p_all[np.asarray(ia) == 1]

    # h = [sum(I_sample)-1, sum(I_source)-1, s_source+s_sample-1, sum(omega)-1]
    lambdas = np.zeros(4, dtype=float)

    for _ in range(max_outer):
        if method in ("nelder-mead", "powell"):
            scipy_method = "Nelder-Mead" if method == "nelder-mead" else "Powell"

            minimize_kwargs = {
                "method": scipy_method,
                "options": {"maxiter": maxiter, "disp": True},
            }
            if bounds_active is not None:
                minimize_kwargs["bounds"] = bounds_active

            res = minimize(
                augmented_objective,
                p_active,
                args=(p_all, ia, time, y, dy, n, dt, k_s, k_0, k_g, lambdas, rho),
                **minimize_kwargs,
            )
            p_active_new = res.x

        elif method == "dual_annealing":
            if bounds_active is None:
                raise ValueError("dual_annealing requires bounds.")

            res = dual_annealing(
                augmented_objective,
                bounds=bounds_active,
                args=(p_all, ia, time, y, dy, n, dt, k_s, k_0, k_g, lambdas, rho),
                **_dual_annealing_seed(cfg),
            )
            p_active_new = res.x

        else:
            raise ValueError(f"Unknown fit method: {method}")

        p_all = pack_active_to_full(p_active_new, p_all, ia)

        h = compute_constraints(p_all, k_s, k_0, k_g)
        lambdas = lambdas + rho * h

        if np.max(np.abs(h)) < 1e-10:
            print("Augmented Lagrangian: constraints satisfied, stopping.")
            break

        if np.max(np.abs(h)) > 5e-4:
            rho *= 20.0

        p_active = p_all[np.asarray(ia) == 1]

    res_pure = residuals_active(
        p_all[np.asarray(ia) == 1],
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
    )
    chi2 = np.sum(res_pure**2)
    dofs = n - np.sum(ia)

    return p_all, chi2, dofs


def residuals_active_augmented(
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
    lm_weight,
    use_constraints,
):
    """
    Residual vector for the TRF refinement.

    If constraints are enabled, append:
        sqrt(lm_weight) * h
    """
    data_res = residuals_active(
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
    )

    if not use_constraints:
        return data_res

    params = pack_active_to_full(p_active, p_all, ia)
    h = compute_constraints(params, k_s, k_0, k_g)
    constraint_res = np.sqrt(lm_weight) * h

    return np.concatenate([data_res, constraint_res])


def compute_covariance_and_correlation(ls_result, ia, n_points: int):
    """
    Compute uncertainties, covariance matrix, and correlation matrix
    from a least-squares result.

    Parameters
    ----------
    ls_result : OptimizeResult
        Result returned by scipy.optimize.least_squares.
    ia : ndarray
        Fit flags (1 = active, 0 = fixed).
    n_points : int
        Total number of residual entries used in least_squares.
        This is:
            n
        or
            n + 4
        if constraint residuals were appended.

    Returns
    -------
    sigma_full : ndarray
    cov_full : ndarray
    corr_full : ndarray
    """
    J = ls_result.jac
    r = ls_result.fun

    n_free = J.shape[1]
    dofs = n_points - n_free
    chi2 = np.sum(r**2)

    if dofs <= 0:
        raise ValueError("Non-positive degrees of freedom in covariance calculation.")

    sigma2 = chi2 / dofs

    JTJ = J.T @ J
    cond_number = np.linalg.cond(JTJ)
    print(f"Condition number of JTJ: {cond_number:.3e}")    
#    try:
#        cov_active = np.linalg.inv(JTJ) * sigma2
#    except np.linalg.LinAlgError:
#        cov_active = np.full((n_free, n_free), np.nan, dtype=float)
    cov_active = np.linalg.pinv(JTJ, rcond=1e-12) * sigma2
   
    sigma_active = np.sqrt(np.diag(cov_active))

    dim = len(ia)
    cov_full = np.zeros((dim, dim), dtype=float)
    corr_full = np.zeros((dim, dim), dtype=float)

    active_idx = np.where(np.asarray(ia) == 1)[0]
    for a_i, i in enumerate(active_idx):
        for a_j, j in enumerate(active_idx):
            cov_full[i, j] = cov_active[a_i, a_j]

    for i in range(dim):
        for j in range(dim):
            if cov_full[i, i] > 0 and cov_full[j, j] > 0:
                corr_full[i, j] = cov_full[i, j] / np.sqrt(cov_full[i, i] * cov_full[j, j])
            else:
                corr_full[i, j] = 0.0

    sigma_full = np.sqrt(np.diag(cov_full))
    return sigma_full, cov_full, corr_full


def run_lm_refinement(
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
):
    """
    Bounded trust-region-reflective (TRF) least-squares refinement after the
    coarse optimization (the name is historical: the method is TRF, not
    Levenberg-Marquardt). Returns the refined parameters and their
    uncertainties, covariance and correlation.
    """
    max_nfev = cfg["fit"].getint("lm_max_nfev", 2000)
    use_constraints = cfg["fit"].getboolean("use_constraints", False)
    lm_weight = cfg["fit"].getfloat("lm_weight", 1e6)

    p0_active = np.asarray(p_coarse, dtype=float)[np.asarray(ia) == 1]

    _, bounds_active = build_bounds_from_config(cfg, k_s, k_0, k_g, ia)

    if bounds_active is not None:
        lower = np.array([b[0] for b in bounds_active], dtype=float)
        upper = np.array([b[1] for b in bounds_active], dtype=float)
    else:
        lower = np.full_like(p0_active, -np.inf, dtype=float)
        upper = np.full_like(p0_active,  np.inf, dtype=float)

    p0_active = np.clip(p0_active, lower, upper)    

    ls_result = least_squares(
        residuals_active_augmented,
        p0_active,
        args=(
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
            lm_weight,
            use_constraints,
        ),
        method="trf",
        max_nfev=max_nfev,
        bounds=(lower, upper),
    )

    p_refined = pack_active_to_full(ls_result.x, p_coarse, ia)

    n_points = n + (4 if use_constraints else 0)
    sigma_params, cov_full, corr_full = compute_covariance_and_correlation(
        ls_result,
        ia,
        n_points=n_points,
    )

    return p_refined, sigma_params, cov_full, corr_full