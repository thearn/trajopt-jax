"""Diagonal regularization must shift every reconstructed KKT equation consistently."""

import numpy as np
import pytest
from test_standard import DoubleIntegrator

from trajopt_jax import ipm
from trajopt_jax._jax import jnp
from trajopt_jax.events import Leg, Point
from trajopt_jax.stages import Stages


def problem():
    return Stages(DoubleIntegrator(), np.zeros(3), np.ones(1), (Leg((Point(10.0, None, None, tol=1e-3),), max_s=30.0),), segments=2)


@pytest.mark.parametrize('bad', ['shape', 'matrix', 'zero', 'negative', 'nan', 'infinite', 'overflow', 'underflow'])
def test_invalid_metric_is_refused_at_public_entry_points(bad):
    prob = problem()
    scales = np.ones(prob.nx + prob.nu)
    if bad == 'shape':
        scales = scales[:-1]
    elif bad == 'matrix':
        scales = scales[:, None]
    else:
        scales[0] = {'zero': 0, 'negative': -1, 'nan': np.nan, 'infinite': np.inf, 'overflow': 1e-200, 'underflow': 1e200}[bad]
    with pytest.raises(ValueError, match='regularization_scales'):
        ipm.make_step(prob, False, 1e-6, regularization_scales=scales)
    X, U = prob.path_seed(3.0)
    with pytest.raises(ValueError, match='regularization_scales'):
        ipm.solve(prob, X, U, prob.x0(X[0, -1]), max_iter=1, verbose=False, regularization_scales=scales)


def test_all_one_metric_preserves_default_native_state_and_cache_identity():
    prob = problem()
    X, U = prob.path_seed(3.0)
    x0 = prob.x0(X[0, -1])
    baseline = ipm.solve(prob, X, U, x0, max_iter=2, verbose=False)
    scales = np.ones(prob.nx + prob.nu)
    explicit = ipm.solve(prob, X, U, x0, max_iter=2, verbose=False, regularization_scales=scales)
    for name in baseline.state:
        np.testing.assert_array_equal(baseline.state[name], explicit.state[name], err_msg=name)
    keys = {key[-1] for key in ipm._STEPS if key[0] == id(prob)}
    assert keys == {None, tuple(scales)}


def test_nonuniform_metric_satisfies_independent_shifted_kkt():
    prob = problem()
    X, U = prob.path_seed(3.0)
    state = ipm.initial_state(prob, X, U, prob.x0(X[0, -1]))
    scales = np.linspace(0.5, 5.0, prob.nx + prob.nu)
    opts = ipm._StepOptions(False, 1e-6, None, (4.0, 4.0), 'loop', 'exact', None, 'adaptive', regularization_scales=tuple(scales))
    step = ipm._Step(prob, opts)
    k = step._kkt(state)
    q = -jnp.concatenate([k['rx'][:-1], k['ru']], axis=1)
    qN = -k['rx'][-1]
    rhs = (q, qN, -k['cd'], jnp.zeros(prob.nx).at[step.fixed].set(-k['c0']), k['Hr'])
    shift = 10.0
    (dx, du, L, lam0, nu), ok = step._solve_at(k, shift, rhs)
    assert bool(ok)
    # Reconstruct the uneliminated equations without the solver's metric matrices.
    weights = jnp.asarray(1.0 / scales**2)
    Q = k['Qs'] + shift * jnp.diag(weights)
    QN = k['QN'] + shift * jnp.diag(weights[: prob.nx])
    z = jnp.concatenate([dx[:-1], du], axis=1)
    base = jnp.einsum('kij,kj->ki', Q, z) + q
    rx = base[:, : prob.nx].at[1:].add(L[:-1]) - jnp.einsum('kji,kj->ki', k['A'], L)
    rx = rx.at[0, step.fixed].add(lam0[step.fixed]) + jnp.einsum('kji,kj->ki', k['Hx'], nu)
    ru = base[:, prob.nx :] - jnp.einsum('kji,kj->ki', k['B'], L) + jnp.einsum('kji,kj->ki', k['Hu'], nu)
    rn = QN @ dx[-1] + qN + L[-1]
    rd = dx[1:] - jnp.einsum('kij,kj->ki', k['A'], dx[:-1]) - jnp.einsum('kij,kj->ki', k['B'], du) + k['cd']
    rh = jnp.einsum('kij,kj->ki', k['Hx'], dx[:-1]) + jnp.einsum('kij,kj->ki', k['Hu'], du) + k['Hr']
    for residual in (rx, ru, rn, rd, rh, dx[0, step.fixed] + k['c0']):
        np.testing.assert_allclose(residual, 0.0, atol=1e-9, rtol=0)
