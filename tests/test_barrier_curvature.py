"""Barrier Schur curvature must obey the stage budget without changing the Newton step."""

import numpy as np
import pytest
from test_standard import Brachistochrone, DoubleIntegrator

from trajopt_jax import ipm
from trajopt_jax._jax import jax, jnp
from trajopt_jax.events import Leg, Point
from trajopt_jax.stages import Stages


@pytest.mark.parametrize('chunk', [None, 1, 4, 8])
def test_barrier_curvature_matches_weighted_constraint_norm_and_derivatives(chunk):
    rng = np.random.default_rng(23)
    H = rng.normal(size=(7, 5, 5))
    H = 0.5 * (H + H.transpose(0, 2, 1))
    Gx, Gu = rng.normal(size=(7, 11, 3)), rng.normal(size=(7, 11, 2))
    d, z = rng.uniform(0.01, 2.0, size=(7, 11)), rng.normal(size=(7, 5))
    assembly = jax.jit(ipm.chunked(ipm._barrier_curvature, chunk))
    actual = assembly(jnp.asarray(H), jnp.asarray(Gx), jnp.asarray(Gu), jnp.asarray(d))
    residual = np.einsum('kji,ki->kj', Gx, z[:, :3]) + np.einsum('kji,ki->kj', Gu, z[:, 3:])
    np.testing.assert_allclose(np.einsum('ki,kij,kj->k', z, np.asarray(actual) - H, z), np.sum(d * residual**2, axis=1), rtol=1e-12, atol=1e-12)

    def energy(gx, gu, weights):
        matrix = assembly(jnp.asarray(H), gx, gu, weights)
        return jnp.einsum('ki,kij,kj->', jnp.asarray(z), matrix, jnp.asarray(z))

    dx, du, dd = jax.grad(energy, argnums=(0, 1, 2))(jnp.asarray(Gx), jnp.asarray(Gu), jnp.asarray(d))
    expected = 2.0 * d[:, :, None] * residual[:, :, None] * z[:, None, :]
    np.testing.assert_allclose(dx, expected[:, :, :3], rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(du, expected[:, :, 3:], rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(dd, residual**2, rtol=1e-12, atol=1e-12)


def test_chunked_native_step_matches_unbounded_barrier_assembly():
    problem = Stages(DoubleIntegrator(), np.zeros(3), np.ones(1), (Leg((Point(10.0, None, None, tol=1e-3),), max_s=30.0),), segments=4)
    X, U = problem.path_seed(3.0)
    x0 = problem.x0(X[0, -1])
    full = ipm.solve(problem, X, U, x0, max_iter=4, verbose=False, chunk=None)
    bounded = ipm.solve(problem, X, U, x0, max_iter=4, verbose=False, chunk=3)
    assert full.status == bounded.status
    for key in full.state:
        np.testing.assert_allclose(full.state[key], bounded.state[key], rtol=1e-10, atol=1e-10, err_msg=key)


def test_compact_inequality_kkt_matches_full_jacobians():
    problem = Stages(Brachistochrone(), np.zeros(4), np.array([0.5]), (Leg((Point(10.0, -5.0, None, tol=1e-3),), max_s=30.0),), segments=4)
    X, U = problem.path_seed(5.0)
    state = ipm.initial_state(problem, X, U, problem.x0(X[0, -1]))
    rng = np.random.default_rng(31)
    state['v'] = jnp.asarray(rng.uniform(0.01, 0.3, state['v'].shape))
    state['lam'] = jnp.asarray(rng.normal(0.0, 0.2, state['lam'].shape))
    state['nuh'] = jnp.asarray(rng.normal(0.0, 0.2, state['nuh'].shape))
    options = ipm._StepOptions(False, 1e-6, None, (4.0, 4.0), 'loop', 'exact', None, 'adaptive')
    full = ipm._Step(problem, options)._kkt(state)
    bounded = ipm._Step(problem, options._replace(chunk=3))._kkt(state)
    for key in ('Qs', 'QN', 'rx', 'ru', 'gx', 'gu', 'stat', 'feas', 'comp', 'complementarity'):
        np.testing.assert_allclose(full[key], bounded[key], rtol=1e-12, atol=1e-12, err_msg=key)
