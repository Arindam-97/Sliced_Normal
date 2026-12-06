"""Fit two Sliced Normal subgroups and estimate their dependence."""

from numbers import Integral

import numpy as np
import pandas as pd
from scipy.optimize import OptimizeResult
from scipy.special import logsumexp
from scipy.stats import qmc

from .features import Features, _normalize_sample_weight
from .optimization import estimate_primal_B


def _monomial_powers(dimension, degree):
    """Yield the package's lexicographic feature order without invalid powers."""
    if dimension == 1:
        yield from ((power,) for power in range(degree + 1))
    else:
        for power in range(degree + 1):
            for tail in _monomial_powers(dimension - 1, degree - power):
                yield (power, *tail)


def _uniform_design(low, high, count, rng):
    sequence = qmc.Sobol(len(low), scramble=True, seed=rng)
    unit_points = sequence.random_base2((int(count) - 1).bit_length())[:count]
    return qmc.scale(unit_points, low, high)


def _base_energy(left, right):
    return 0.5 * (np.einsum("ij,ij->i", left, left)
                  + np.einsum("ij,ij->i", right, right))


def _project(block, limit):
    left, singular_values, right = np.linalg.svd(block, full_matrices=False)
    return (left * np.minimum(singular_values, limit)) @ right


def _solve_block(objective, initial, limit, tolerance, max_iterations):
    """Accelerated projected gradient with backtracking and monotone restart."""
    current = trial = initial
    value, gradient = objective(current)
    momentum, step = 1.0, 1.0
    residual = np.linalg.norm(current - _project(current - gradient, limit))
    iterations = 0
    for iteration in range(1, max_iterations + 1):
        if residual <= tolerance:
            break
        slack = 1e-13 * max(1.0, abs(value))
        while True:
            trial_value, trial_gradient = (
                (value, gradient) if trial is current else objective(trial))
            for _ in range(60):
                candidate = _project(trial - step * trial_gradient, limit)
                difference = candidate - trial
                new_value, new_gradient = objective(candidate)
                upper = (trial_value + np.sum(trial_gradient * difference)
                         + np.sum(difference ** 2) / (2 * step))
                if new_value <= upper + slack:
                    break
                step *= 0.5
            else:
                raise RuntimeError("Cross-block projected-gradient line search failed")
            if new_value <= value + slack:
                break
            if trial is current:
                raise RuntimeError("Cross-block projected-gradient step failed to decrease the objective")
            trial, momentum = current, 1.0

        next_momentum = (1 + np.sqrt(1 + 4 * momentum ** 2)) / 2
        trial = candidate + ((momentum - 1) / next_momentum) * (candidate - current)
        current, value, gradient = candidate, new_value, new_gradient
        momentum, step = next_momentum, step * 1.08
        residual = np.linalg.norm(current - _project(current - gradient, limit))
        iterations = iteration
    return current, float(value), float(residual), iterations


def _fit_subgroup(values, joint_points, weights, low, high, degree, count,
                  min_coefficient, max_iterations, tolerance, rng):
    design = _uniform_design(low, high, count, rng)
    _, fit = estimate_primal_B(
        values, degree=degree, n_grid=count, sample_weight=weights,
        min_coefficient=min_coefficient, max_iterations=max_iterations,
        min_gradient_norm=tolerance, verbosity=0, return_info=True,
        integration_points=design,
        proposal_log_density=np.full(count, -np.log(high - low).sum()),
    )
    # These whitened coordinates reproduce the fitted subgroup energy.
    # They differ from the Cholesky coordinates only by an orthogonal rotation.
    factor = fit.basis * np.sqrt(2 * fit.coefficients)
    observed = Features(pd.DataFrame(values), degree).to_numpy()[:, 1:]
    integrated = Features(pd.DataFrame(joint_points), degree).to_numpy()[:, 1:]
    center = weights @ observed
    return ((observed - center) @ factor[1:],
            (integrated - center) @ factor[1:], factor, fit)


def estimate_cross_block_B(
        data, groups, degree=2, n_grid=16384, *, sample_weight=None,
        n_subgroup_grid=None, min_coefficient=1e-4, subgroup_max_iterations=1500,
        subgroup_tolerance=1e-6, max_iterations=2500, min_gradient_norm=1e-6,
        margin=1e-4, integration_points=None, proposal_log_density=None,
        random_state=None, return_info=False):
    """Fit a joint Sliced Normal using two groups of variables.

    Parameters
    ----------
    data : DataFrame or array of shape (n_samples, n_variables)
        Numeric observations. Column positions define the feature order.
    groups : pair of sequences of int
        Two nonempty groups of zero-based column positions that partition data.
    degree, n_grid : int
        Subgroup polynomial degree and joint integration count. The default
        integration design is scrambled Sobol over the padded data box.
    sample_weight : array of shape (n_samples,), optional
        Nonnegative observation weights used in the subgroup and joint fits.
    n_subgroup_grid : int, optional
        Integration count per subgroup. Defaults to n_grid.
    min_coefficient, subgroup_max_iterations, subgroup_tolerance :
        Coefficient floor, iteration limit and projected-gradient tolerance
        for each primal subgroup fit.
    max_iterations, min_gradient_norm : int, float
        Iteration budget and projected-gradient tolerance for the cross block.
    margin : float
        Constrain the whitened cross block's operator norm to 1 - margin.
        A positive margin keeps the assembled feature precision positive definite.
    integration_points, proposal_log_density : arrays, optional
        Points and their log proposal densities for joint integration. Keep all
        draws, including points outside the box. The proposal must cover the box.
        Subgroups still use their own uniform integration designs.
    random_state : int or numpy.random.Generator, optional
        Seed or generator for the integration designs.
    return_info : bool
        Return (B, info) with the joint training likelihood, projected-gradient
        residual, subgroup fits, and whitened cross block.

    Returns
    -------
    B : ndarray
        Gram matrix in the usual constant-inclusive feature order. Its energy
        uses the subgroup polynomials and their cross products. The subgroup
        coefficients stay fixed while fitting the cross block.
    """
    for name, value in (("degree", degree), ("n_grid", n_grid),
                        ("max_iterations", max_iterations)):
        if isinstance(value, (bool, np.bool_)) or not isinstance(value, Integral) or value < 1:
            raise ValueError(f"{name} must be a positive integer")
    if n_subgroup_grid is None:
        n_subgroup_grid = n_grid
    if (isinstance(n_subgroup_grid, (bool, np.bool_))
            or not isinstance(n_subgroup_grid, Integral) or n_subgroup_grid < 1):
        raise ValueError("n_subgroup_grid must be a positive integer")
    if not np.isfinite(min_gradient_norm) or min_gradient_norm <= 0:
        raise ValueError("min_gradient_norm must be finite and positive")
    if not np.isfinite(margin) or not 0 < margin < 1:
        raise ValueError("margin must be strictly between zero and one")
    values = np.asarray(data, dtype=float)
    if (values.ndim != 2 or len(values) < 2 or values.shape[1] < 2
            or not np.isfinite(values).all()):
        raise ValueError("data must have at least two rows and two finite numeric columns")
    try:
        groups = tuple(tuple(group) for group in groups)
    except TypeError as error:
        raise ValueError("groups must contain two sequences of column positions") from error
    columns = [column for group in groups for column in group]
    if (len(groups) != 2 or not all(groups)
            or any(isinstance(c, (bool, np.bool_)) or not isinstance(c, Integral) for c in columns)
            or sorted(columns) != list(range(values.shape[1]))):
        raise ValueError("groups must partition the columns into two nonempty groups")

    weights = _normalize_sample_weight(sample_weight, len(values))
    if weights is None:
        weights = np.full(len(values), 1 / len(values))
    minimum, maximum = values.min(axis=0), values.max(axis=0)
    low = minimum - 0.01 * np.abs(minimum)
    high = maximum + 0.01 * np.abs(maximum)
    widths = high - low
    if not np.isfinite(widths).all() or np.any(widths <= 0):
        raise ValueError("data must define a positive finite integration box")
    rng = np.random.default_rng(random_state)

    if (integration_points is None) != (proposal_log_density is None):
        raise ValueError("Supply integration_points and proposal_log_density together")
    if integration_points is None:
        points = _uniform_design(low, high, n_grid, rng)
        log_q = np.full(n_grid, -np.log(widths).sum())
    else:
        points = np.asarray(integration_points, dtype=float)
        log_q = np.asarray(proposal_log_density, dtype=float)
        if (points.ndim != 2 or not len(points) or points.shape[1] != values.shape[1]
                or not np.isfinite(points).all() or log_q.shape != (len(points),)
                or not np.isfinite(log_q).all()):
            raise ValueError("Supply finite integration rows and one log density per draw")
    inside = np.all((points >= low) & (points <= high), axis=1)
    if not inside.any():
        raise ValueError("No integration points lie inside the fitting box")
    joint_points = points[inside]
    models = [
        _fit_subgroup(values[:, group], joint_points[:, group], weights,
                      low[list(group)], high[list(group)], degree, n_subgroup_grid,
                      min_coefficient, subgroup_max_iterations, subgroup_tolerance, rng)
        for group in groups
    ]
    (left_obs, left_grid, left_factor, left_fit), (
        right_obs, right_grid, right_factor, right_fit) = models
    empirical = (left_obs.T * weights) @ right_obs
    log_base_mass = -log_q[inside] - np.log(len(points)) - _base_energy(left_grid, right_grid)
    data_base_energy = weights @ _base_energy(left_obs, right_obs)
    if not (np.isfinite(empirical).all() and np.isfinite(log_base_mass).all()
            and np.isfinite(data_base_energy)):
        raise ValueError("Cross-block energies are not finite; rescale the input or reduce degree")

    def log_mass(block):
        return log_base_mass - np.einsum("ij,ij->i", left_grid @ block, right_grid)

    def objective(block):
        mass = log_mass(block)
        log_z = logsumexp(mass)
        probabilities = np.exp(mass - log_z)
        gradient = empirical - (left_grid.T * probabilities) @ right_grid
        return float(data_base_energy + np.sum(empirical * block) + log_z), gradient

    initial = np.zeros_like(empirical)
    block, value, residual, iterations = _solve_block(
        objective, initial, 1 - margin, min_gradient_norm, max_iterations)

    row_index = {power: i for i, power in enumerate(_monomial_powers(values.shape[1], degree))}
    left_size, right_size = block.shape
    transform = np.zeros((len(row_index), left_size + right_size))
    for group, factor, offset in zip(groups, (left_factor, right_factor), (0, left_size)):
        for row, subgroup_power in enumerate(_monomial_powers(len(group), degree)):
            power = [0] * values.shape[1]
            for column, p in zip(group, subgroup_power):
                power[column] = p
            transform[row_index[tuple(power)], offset:offset + factor.shape[1]] = factor[row]
    precision = np.block([[np.eye(left_size), block], [block.T, np.eye(right_size)]])
    factor = transform @ np.linalg.cholesky(precision) / np.sqrt(2.0)
    B = factor @ factor.T
    if not return_info:
        return B

    mass = log_mass(block)
    log_partition = logsumexp(mass)
    probabilities = np.exp(mass - log_partition)
    cross_met = residual <= min_gradient_norm
    subgroups_met = left_fit.gradient_tolerance_met and right_fit.gradient_tolerance_met
    return B, OptimizeResult(
        x=block, whitened_cross_block=block, factor=factor, groups=groups,
        fun=value, nit=iterations, log_partition=float(log_partition),
        projected_gradient_norm=residual, gradient_tolerance_met=cross_met,
        subgroup_results=(left_fit, right_fit), subgroup_tolerances_met=subgroups_met,
        success=bool(cross_met and subgroups_met),
        integration_bounds=np.stack((low, high)),
        integration_sample_count=len(points), integration_in_bounds_count=len(joint_points),
        integration_ess=float(1 / (probabilities @ probabilities)),
    )
