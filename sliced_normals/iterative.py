"""SOS coefficient blocks with repeated full-matrix gradient enrichment."""

import time

import numpy as np
import pandas as pd
from scipy.optimize import OptimizeResult

from .adaptive import (
    _AdaptiveProblem, _extra_polynomials, _projected_gradient,
    _psi_second_moment,
)
from .features import _normalize_sample_weight
from .optimization import estimate_primal_B


def _matrix_diagnostics(data_moment, H, probabilities, atoms, coefficients,
                        coefficient_floor, chunk_size):
    gradient = data_moment - _psi_second_moment(H, probabilities, chunk_size)
    gradient = (gradient + gradient.T) / 2
    eigenvalues, eigenvectors = np.linalg.eigh(gradient)
    gram = (atoms * coefficients) @ atoms.T
    gram = (gram + gram.T) / 2
    # The initial atoms form an orthonormal basis in psi coordinates and retain
    # their coefficient floor. The full feasible cone is therefore floor*I+PSD.
    floor = coefficient_floor * np.eye(len(gram))
    values, vectors = np.linalg.eigh(gram - gradient - floor)
    projection = floor + (vectors * np.maximum(values, 0)) @ vectors.T
    residual = float(np.linalg.norm(gram - projection, ord="fro"))
    return gradient, eigenvalues, eigenvectors, gram, residual


def _new_directions(eigenvalues, eigenvectors, existing, tolerance, count):
    """Inspect all negative directions before limiting the selected batch."""
    selected = []
    for index in np.flatnonzero(eigenvalues < -tolerance):
        vector = eigenvectors[:, index].copy()
        # Collinear vectors define the same squared polynomial. Linear
        # dependence alone is allowed: the rank-one matrices may still differ.
        if np.any(np.abs(existing.T @ vector) >= 1 - 1e-10):
            continue
        if selected and np.any(np.abs(np.asarray(selected) @ vector) >= 1 - 1e-10):
            continue
        if vector[np.argmax(np.abs(vector))] < 0:
            vector *= -1
        selected.append(vector)
        if len(selected) == count:
            break
    return np.column_stack(selected) if selected else np.empty((len(existing), 0))


def estimate_iterative_sos_B(
        data, degree=2, n_grid=10000, *, sample_weight=None,
        basis="eigen", covariance_regularization=1e-8, min_coefficient=1e-6,
        sos_steps=10, max_rounds=60, add_per_round=3, max_added=60,
        min_gradient_norm=1e-5, matrix_gradient_tolerance=1e-4,
        direction_tolerance=1e-6, max_time=None,
        integration_sampler=None, integration_points=None, proposal_log_density=None,
        random_state=None, chunk_size=8192, n_audit=None, audit_batches=2,
        verbosity=1, return_info=False):
    """Fit an SN by alternating short SOS fits and gradient-based additions.

    Start with constant plus FMLE-whitened polynomial atoms, then repeatedly:
    (1) take at most sos_steps L-BFGS-B coefficient iterations; (2) evaluate the
    FULL data-minus-model feature-moment gradient; (3) append up to add_per_round
    nonduplicate negative-eigenvalue directions at ZERO coefficient. Continue
    from all existing coefficients, including when the short coefficient fit
    has not converged. New atoms do not raise the polynomial degree.

    This is an additional fitter; estimate_primal_B, estimate_optimal_B and
    estimate_adaptive_primal_B retain their existing behavior. Unlike the older
    adaptive fitter, this method does not fully fit the initial primal, require
    coefficient convergence before enrichment, or use fresh-batch acceptance
    gates. All optimization uses the SAME training quadrature. Independent final
    audits report numerical uncertainty without affecting selection.

    Parameters
    ----------
    data : DataFrame or array, shape (n_observations, n_variables)
        Finite observations. All rows, including zero-weight rows, define the
        same padded fitting box as the other estimators.
    degree, n_grid : int
        Maximum monomial degree and number of training proposal draws.
    sample_weight : array, optional
        Nonnegative finite positional observation weights, normalized internally.
        None gives equal weights. Weights enter FMLE, likelihood and gradient
        moments; they are not weights on numerical integration draws.
    basis, covariance_regularization, min_coefficient
        Initial whitening decomposition, feature-scaled covariance ridge and
        positive floor on the initial atoms. Added coefficients may be zero.
        The initial constant atom has no effect on the normalized density.
    sos_steps, max_rounds : int
        Maximum coefficient iterations per block and number of blocks. L-BFGS
        memory restarts at block boundaries, but coefficients never reset.
    add_per_round, max_added : int
        Maximum batch size and total retained added atoms. At the cap, coefficient
        blocks continue until coefficient convergence or the round/time limit.
        No unused zero-coefficient batch is appended after the last block.
    min_gradient_norm : float
        Infinity-norm tolerance for the coefficient projected gradient.
    matrix_gradient_tolerance : float
        Frobenius-norm tolerance for Theta-proj(Theta-G) on the full cone
        Theta >= min_coefficient*I in fixed whitened feature coordinates.
    direction_tolerance : float
        Negative matrix eigenvalues must be below minus this threshold.
        Inspect the whole negative eigenspace before limiting the selected batch.
    max_time : float or None
        Optional fitting time budget in seconds, checked between SOS blocks.
    integration_sampler : callable, optional
        sampler(rng, count) -> (points, log_q), returning ALL independent draws
        and their normalized full proposal densities, including outside-box draws.
        Defaults to uniform box sampling; the callback also supplies fresh audits.
    integration_points, proposal_log_density : arrays, optional
        Override training draws together. All draws remain in the denominator;
        outside-box points contribute zero. Fresh audits still use the callback
        or uniform default, not the supplied training array.
    random_state, chunk_size
        Integration seed/Generator and temporary feature/moment block size.
        The retained caches still require O(n_grid * number_of_atoms) memory.
    n_audit, audit_batches
        Draws per independent final audit and number of batches (zero disables).
    verbosity, return_info
        Print block progress; optionally return (B, info).

    Returns
    -------
    B, or (B, info)
        Existing monomial order, B=(info.polynomials*info.coefficients) @
        info.polynomials.T. info.gram_matrix is the equivalent matrix in the
        invertible fixed whitened coordinates. Atom count is feature_count plus
        at most max_added. Coefficient and full matrix stationarity are reported
        SEPARATELY; success requires both, on this fixed numerical objective.
        Neither stationarity nor audit ESS certifies continuous normalization,
        predictive accuracy or sampling convergence. Early dictionary/time/round
        limits and detected unbounded quadrature are explicitly reported.
    """
    n_audit = n_grid if n_audit is None else n_audit
    for name, value, minimum in [
            ("sos_steps", sos_steps, 1), ("max_rounds", max_rounds, 0),
            ("add_per_round", add_per_round, 1), ("max_added", max_added, 0),
            ("chunk_size", chunk_size, 1), ("n_audit", n_audit, 1),
            ("audit_batches", audit_batches, 0)]:
        if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)) or value < minimum:
            raise ValueError(f"{name} must be an integer >= {minimum}")
    for name, value, strict in [("matrix_gradient_tolerance", matrix_gradient_tolerance, True),
                                 ("direction_tolerance", direction_tolerance, False)]:
        if not np.isfinite(value) or value < 0 or (strict and value == 0):
            raise ValueError(f"{name} must be finite and {'positive' if strict else 'nonnegative'}")
    if max_time is not None and (not np.isfinite(max_time) or max_time <= 0):
        raise ValueError("max_time must be None or finite and positive")
    if integration_sampler is not None and not callable(integration_sampler):
        raise ValueError("integration_sampler must be callable")
    if (integration_points is None) != (proposal_log_density is None):
        raise ValueError("Supply integration_points and proposal_log_density together")
    values = np.asarray(data, dtype=float)
    if values.ndim != 2 or len(values) < 2 or not values.shape[1] or not np.isfinite(values).all():
        raise ValueError("data must contain at least two finite rows and one variable")
    weights = _normalize_sample_weight(sample_weight, len(values))
    if weights is None:
        weights = np.full(len(values), 1 / len(values))
    bounds = np.stack((values.min(0) - .01 * np.abs(values.min(0)),
                       values.max(0) + .01 * np.abs(values.max(0))))
    volume = float(np.prod(bounds[1] - bounds[0]))
    if not np.isfinite(volume) or volume <= 0:
        raise ValueError("data must define a positive finite integration box")
    # Validate the integration count before generating any draws.
    if isinstance(n_grid, (bool, np.bool_)) or not isinstance(n_grid, (int, np.integer)) or n_grid < 1:
        raise ValueError("n_grid must be a positive integer")
    rng = np.random.default_rng(random_state)
    if integration_points is None:
        if integration_sampler is None:
            integration_points = rng.uniform(*bounds, size=(n_grid, values.shape[1]))
            proposal_log_density = np.full(n_grid, -np.log(volume))
        else:
            integration_points, proposal_log_density = integration_sampler(rng, n_grid)
            if np.shape(integration_points) != (n_grid, values.shape[1]) or np.shape(proposal_log_density) != (n_grid,):
                raise ValueError("integration_sampler returned incorrect training shapes")
    started = time.perf_counter()
    _, baseline = estimate_primal_B(
        pd.DataFrame(values), degree=degree, n_grid=n_grid, sample_weight=weights,
        basis=basis, covariance_regularization=covariance_regularization,
        min_coefficient=min_coefficient, max_iterations=0,
        min_gradient_norm=min_gradient_norm, integration_points=integration_points,
        proposal_log_density=proposal_log_density, verbosity=0, return_info=True)
    problem = _AdaptiveProblem(values, weights, degree, baseline.basis.copy(), bounds,
                               integration_sampler, rng, chunk_size,
                               dict(max_iterations=sos_steps, min_gradient_norm=min_gradient_norm))
    cache = problem.cache(integration_points, proposal_log_density)
    del integration_points, proposal_log_density
    size = problem.count + 1
    transform = np.column_stack((np.eye(size)[:, 0], baseline.basis))
    # Keep h_1,...,h_r,1 in this order to share the stable centered evaluator.
    initial_atoms = np.column_stack((np.eye(size)[:, 1:], np.eye(size)[:, 0]))
    atoms = initial_atoms.copy()
    model = dict(coefficients=np.ones(size), directions=np.eye(size)[:, :1])
    initial_model = dict(coefficients=model['coefficients'].copy(), directions=model['directions'].copy())
    initial_stats = problem.evaluate(cache, model)
    data_squares = np.column_stack((problem.H_data ** 2, np.ones(len(values))))
    grid_squares = np.column_stack((cache['H'] ** 2, np.ones(len(cache['H']))))
    log_measure = -cache['log_q'] - np.log(cache['total_draws'])
    history, iterations = [], 0
    stop = "Reached the SOS block limit"
    nfev = 0
    for block in range(1, max_rounds + 1):
        if max_time is not None and time.perf_counter() - started >= max_time:
            stop = "Reached the fitting time limit between SOS blocks"
            break
        lower = np.r_[np.full(size, min_coefficient), np.zeros(len(atoms.T) - size)]
        previous = model['coefficients'].copy()
        old_nll = -problem.evaluate(cache, model)['mean_log_likelihood']
        try:
            result = problem.refit(data_squares, grid_squares, log_measure, previous, lower)
        except ValueError as error:
            if "unbounded" not in str(error):
                raise
            stop = "Detected unbounded training quadrature; retained the last finite model"
            break
        iterations += int(result.nit)
        nfev += int(result.get('nfev', 0))
        if np.isfinite(result.fun) and result.fun <= old_nll + 1e-12 * max(1, abs(old_nll)):
            model['coefficients'] = result.x.copy()
        stats = problem.evaluate(cache, model)
        jac = weights @ data_squares - stats['probabilities'] @ grid_squares
        projected = _projected_gradient(model['coefficients'], jac, lower)
        coefficient_norm = float(np.linalg.norm(projected, ord=np.inf))
        G, eigenvalues, eigenvectors, gram, matrix_norm = _matrix_diagnostics(
            problem.data_moment, cache['H'], stats['probabilities'], atoms,
            model['coefficients'], min_coefficient, chunk_size)
        row = dict(round=block, sos_iterations=int(result.nit), total_sos_iterations=iterations,
                   terms=len(atoms.T), training_NLL=-stats['mean_log_likelihood'],
                   projected_gradient_norm=coefficient_norm,
                   matrix_projected_gradient_norm=matrix_norm,
                   minimum_matrix_eigenvalue=float(eigenvalues[0]),
                   negative_directions=int(np.count_nonzero(eigenvalues < -direction_tolerance)),
                   added_terms=0, total_added=len(atoms.T) - size,
                   optimizer_status=str(result.message), elapsed_seconds=time.perf_counter() - started)
        coefficient_met = coefficient_norm <= min_gradient_norm
        if coefficient_met and matrix_norm <= matrix_gradient_tolerance:
            stop = "Coefficient and full matrix projected-gradient tolerances attained"
        elif coefficient_met and len(atoms.T) - size >= max_added:
            stop = "Coefficient tolerance attained at dictionary cap; full matrix directions remain"
        elif block < max_rounds:
            slots = min(add_per_round, max_added - (len(atoms.T) - size))
            candidate = (_new_directions(eigenvalues, eigenvectors, atoms,
                                        direction_tolerance, slots)
                         if slots > 0 else np.empty((size, 0)))
            if candidate.shape[1]:
                data_extra = _extra_polynomials(problem.H_data, candidate) ** 2
                grid_extra = _extra_polynomials(cache['H'], candidate) ** 2
                atoms = np.column_stack((atoms, candidate))
                model['directions'] = np.column_stack((model['directions'], candidate))
                model['coefficients'] = np.r_[model['coefficients'], np.zeros(candidate.shape[1])]
                data_squares = np.column_stack((data_squares, data_extra))
                grid_squares = np.column_stack((grid_squares, grid_extra))
                row['added_terms'] = candidate.shape[1]
                row['total_added'] = len(atoms.T) - size
        row['reason'] = (stop if block == max_rounds or stop != "Reached the SOS block limit"
                         else "Continue SOS/enrichment blocks")
        history.append(row)
        if verbosity:
            print(f"SOS block {block}: NLL {row['training_NLL']:.8g}, "
                  f"{row['total_added']} added terms, matrix residual {matrix_norm:.3g}.", flush=True)
        if stop != "Reached the SOS block limit":
            break

    stats = problem.evaluate(cache, model)
    lower = np.r_[np.full(size, min_coefficient), np.zeros(len(atoms.T) - size)]
    jac = weights @ data_squares - stats['probabilities'] @ grid_squares
    projected = _projected_gradient(model['coefficients'], jac, lower)
    coefficient_norm = float(np.linalg.norm(projected, ord=np.inf))
    G, eigenvalues, _, gram, matrix_norm = _matrix_diagnostics(
        problem.data_moment, cache['H'], stats['probabilities'], atoms,
        model['coefficients'], min_coefficient, chunk_size)
    polynomials = transform @ atoms
    B = (polynomials * model['coefficients']) @ polynomials.T
    B = (B + B.T) / 2
    coefficient_met = coefficient_norm <= min_gradient_norm
    matrix_met = matrix_norm <= matrix_gradient_tolerance
    info = OptimizeResult(
        x=model['coefficients'].copy(), coefficients=model['coefficients'].copy(),
        polynomials=polynomials, basis=polynomials.copy(), sos_directions=atoms.copy(),
        directions=atoms[:, size:].copy(), baseline_basis=baseline.basis.copy(),
        feature_transform=transform, feature_mean=problem.feature_mean.copy(),
        gram_matrix=gram, matrix_gradient=G, matrix_gradient_eigenvalues=eigenvalues,
        initial_B=transform @ transform.T, initial_fun=-initial_stats['mean_log_likelihood'],
        initial_term_count=size, added_terms=len(atoms.T) - size,
        active_added_terms=int(np.count_nonzero(model['coefficients'][size:] > 1e-12)),
        fun=-stats['mean_log_likelihood'], jac=jac, projected_gradient=projected,
        projected_gradient_norm=coefficient_norm, gradient_tolerance_met=coefficient_met,
        matrix_projected_gradient_norm=matrix_norm, matrix_gradient_tolerance_met=matrix_met,
        success=bool(coefficient_met and matrix_met), message=stop,
        search_stopping_reason=stop, history=history, nit=iterations, nfev=nfev,
        integration_bounds=bounds, log_partition=stats['log_partition'],
        integration_ess=stats['integration_ess'], integration_sample_count=cache['total_draws'],
        integration_in_bounds_count=len(cache['H']), effective_sample_size=float(1 / (weights @ weights)),
        fitting_seconds=time.perf_counter() - started, audit=[])
    del cache, data_squares, grid_squares
    audit_started = time.perf_counter()
    for batch in range(audit_batches):
        fresh = problem.fresh_cache(n_audit)
        row = dict(batch=batch + 1)
        for name, current in [('initial', initial_model), ('iterative', model)]:
            summary = problem.evaluate(fresh, current)
            row[name] = {key:value for key,value in summary.items() if key != 'probabilities'}
        row['likelihood_gain'] = row['iterative']['mean_log_likelihood'] - row['initial']['mean_log_likelihood']
        info.audit.append(row)
    info.audit_seconds = time.perf_counter() - audit_started
    if verbosity:
        print(stop, flush=True)
    return (B, info) if return_info else B
