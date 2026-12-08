"""Standard optimal-control problems with closed-form optima, through the transcription (trajopt_jax.stages) and the
interior-point solver: the minimum-time double integrator and the brachistochrone."""

from __future__ import annotations

import math
import os

os.environ.setdefault('JAX_PLATFORMS', 'cpu')

import numpy as np  # noqa: E402
import pytest  # noqa: E402
from scipy.optimize import brentq  # noqa: E402

from trajopt_jax import ipm  # noqa: E402
from trajopt_jax._jax import Array, jax, jnp  # noqa: E402
from trajopt_jax.events import Leg, Point  # noqa: E402
from trajopt_jax.specs import ControlSpec, PathConstraint, StateSpec  # noqa: E402
from trajopt_jax.stages import Stages  # noqa: E402

G = 9.81


class _Base:
    outputs = ('zero',)
    data_width = 0
    seed_integrated = ('cost',)
    angles = ()
    constraints: tuple[PathConstraint, ...] = ()

    def params(self) -> np.ndarray:
        return jnp.zeros(0)


class DoubleIntegrator(_Base):
    """x'' = a, |a| <= 1, from rest; the cost is time."""

    states = (StateSpec('x', 'm', 10.0), StateSpec('v', 'm/s', 1.0), StateSpec('cost', 's', 10.0))
    controls = (ControlSpec('a', -1.0, 1.0),)

    def rhs(self, s, u, u_rate, p, data):  # noqa: ANN001, ANN201 - the model protocol
        return jnp.stack([s[1], u[0], jnp.ones(())]), jnp.zeros(1)

    def pose(self, s):  # noqa: ANN001, ANN201 - the model protocol
        return jnp.stack([s[0], 0.0, 0.0]), jnp.stack([s[1], 0.0, 0.0])

    def state_from(self, pos: np.ndarray, vel: np.ndarray, base: np.ndarray) -> np.ndarray:
        out = np.array(base, float)
        out[:2] = pos[0], vel[0]
        return out


class Brachistochrone(_Base):
    """A bead from rest under gravity, x' = v sin(theta), y' = -v cos(theta), v' = g cos(theta); the cost is time."""

    states = (StateSpec('x', 'm', 10.0), StateSpec('y', 'm', 10.0), StateSpec('v', 'm/s', 10.0), StateSpec('cost', 's', 10.0))
    controls = (ControlSpec('theta', 0.0, math.pi),)

    def rhs(self, s, u, u_rate, p, data):  # noqa: ANN001, ANN201 - the model protocol
        th = u[0]
        return jnp.stack([s[2] * jnp.sin(th), -s[2] * jnp.cos(th), G * jnp.cos(th), jnp.ones(())]), jnp.zeros(1)

    def pose(self, s):  # noqa: ANN001, ANN201 - the model protocol
        th = jnp.arctan2(1.0, 1.0)
        return jnp.stack([s[0], s[1], 0.0]), jnp.stack([s[2] * jnp.sin(th), -s[2] * jnp.cos(th), 0.0])

    def state_from(self, pos: np.ndarray, vel: np.ndarray, base: np.ndarray) -> np.ndarray:
        out = np.array(base, float)
        out[:3] = pos[0], pos[1], max(float(np.linalg.norm(vel)), 0.1)
        return out


def solve(model: _Base, start: np.ndarray, u0: np.ndarray, end: Point, speed: float, segments: int = 30) -> float:
    prob = Stages(model, start, u0, (Leg((end,), max_s=30.0),), segments=segments)
    X, U = prob.path_seed(speed)
    res = ipm.solve(prob, X, U, prob.x0(X[0, -1]), max_iter=300, verbose=False)
    assert res.converged, res.status
    return float(res.X[0, -1])


def test_min_time_double_integrator_is_sqrt_2d() -> None:
    d = 10.0
    t = solve(DoubleIntegrator(), np.array([0.0, 0.0, 0.0]), np.array([1.0]), Point(d, None, None, tol=1e-3), speed=3.0)
    assert t == pytest.approx(math.sqrt(2 * d), rel=2e-3)


@pytest.mark.parametrize('interior', [False, True])
def test_inequality_shape_discovery_does_not_execute_physical_callbacks(interior: bool) -> None:
    calls = []

    def position(value):
        calls.append(float(value))
        return np.atleast_1d(np.asarray(value))

    class CallbackIntegrator(DoubleIntegrator):
        outputs = ('position',)
        constraints = (PathConstraint('position', -20.0, 20.0),)

        def rhs(self, s, u, u_rate, p, data):
            rates, _ = super().rhs(s, u, u_rate, p, data)
            output = jax.pure_callback(position, jax.ShapeDtypeStruct((1,), s.dtype), s[0], vmap_method='sequential')
            return rates, output

    prob = Stages(
        CallbackIntegrator(),
        np.zeros(3),
        np.ones(1),
        (Leg((Point(10.0, None, None, tol=1e-3),), max_s=30.0),),
        segments=2,
        interior_constraints=interior,
    )
    assert calls == []
    x, u = np.ones(prob.nx), np.ones(prob.nu)
    values = np.asarray(prob.raw['ineq'](jnp.asarray(x), jnp.asarray(u), jnp.asarray(prob.ends[0])))
    assert calls and values.shape == (prob.ng,)
    np.testing.assert_array_equal(values[:2], [-30.0, -10.0])
    compiled = np.asarray(prob._g(jnp.asarray(x[None]), jnp.asarray(u[None]), jnp.asarray(prob.ends[:1])))
    np.testing.assert_array_equal(compiled[0], values)


@pytest.mark.parametrize('compact', [False, True])
def test_ipopt_reference_preserves_optimized_free_start_and_duals(compact: bool) -> None:
    pytest.importorskip('cyipopt', exc_type=ImportError)
    from trajopt_jax.reference import solve_ipopt
    from trajopt_jax.stages import feasibility

    prob = Stages(DoubleIntegrator(), np.zeros(3), np.ones(1), (Leg((Point(10.0, None, None, tol=1e-3),), max_s=30.0),), segments=8)
    X, U = prob.path_seed(3.0)
    result = solve_ipopt(prob, X, U, prob.x0(X[0, -1]), max_iter=150, compact_jacobian=compact)
    assert result.converged and result.status in ('converged', 'acceptable')
    assert feasibility(prob, result.X, result.U)['feasible']
    assert abs(result.X[0, -1] - X[0, -1]) > 0.1
    np.testing.assert_array_equal(result.state['X'], result.X)
    np.testing.assert_array_equal(result.state['lam'][0], result.lam0)
    assert result.state['reconstructed_slacks'] == 1.0
    opts = ipm._StepOptions(False, 1e-6, None, (4.0, 4.0), 'loop', 'gauss_newton', None, 'adaptive')
    residual = ipm._Step(prob, opts)._kkt(result.state)
    assert residual['stat'] < 1e-4
    assert residual['feas'] < 1e-6
    assert residual['complementarity'] < 1e-4


def test_compact_jacobian_detects_new_dependencies_and_nonfinite_values() -> None:
    from trajopt_jax.reference import _IpoptStages, _SparsityChanged

    prob = Stages(Brachistochrone(), np.zeros(4), np.zeros(1), (Leg((Point(10.0, -5.0, None, tol=1e-3),), max_s=30.0),), segments=4)
    X, U = prob.path_seed(5.0)
    X[:, prob.ns], U[:, 0] = 0.0, 0.0
    adapter = _IpoptStages(prob, prob.x0(X[0, -1]))
    z = np.r_[X.ravel(), U.ravel()]
    adapter.keep = adapter.full_jacobian(z) != 0
    assert adapter.keep.sum() < len(adapter.jr)
    adapter.jacobian(z)
    X[:, prob.ns], U[:, 0] = 0.4, 0.4
    moved = np.r_[X.ravel(), U.ravel()]
    old_pattern = adapter.keep.copy()
    with pytest.raises(_SparsityChanged) as caught:
        adapter.jacobian(moved)
    np.testing.assert_array_equal(adapter.keep, old_pattern)
    adapter.keep = caught.value.pattern
    reconstructed = np.zeros(len(adapter.jr))
    reconstructed[adapter.keep] = adapter.jacobian(moved)
    np.testing.assert_array_equal(reconstructed, adapter.full_jacobian(moved))
    assert len(adapter.jacobianstructure()[0]) == len(adapter.jacobian(moved))
    U[:, 0] = np.nan
    assert np.isnan(adapter.jacobian(np.r_[X.ravel(), U.ravel()])).all()


def test_ipopt_compaction_restarts_without_dropping_new_derivatives() -> None:
    pytest.importorskip('cyipopt', exc_type=ImportError)
    from trajopt_jax.reference import solve_ipopt
    from trajopt_jax.stages import feasibility

    prob = Stages(Brachistochrone(), np.zeros(4), np.zeros(1), (Leg((Point(10.0, -5.0, None, tol=1e-3),), max_s=30.0),), segments=6)
    X, U = prob.path_seed(5.0)
    X[:, prob.ns], U[:, 0] = 0.0, 0.0
    result = solve_ipopt(prob, X, U, prob.x0(X[0, -1]), max_iter=150, compact_jacobian=True)
    assert result.status in ('converged', 'acceptable')
    assert result.state['jacobian_pattern_restarts'] > 0
    assert feasibility(prob, result.X, result.U)['feasible']


def test_ipopt_wall_budget_preserves_primal_and_labels_unavailable_duals() -> None:
    pytest.importorskip('cyipopt', exc_type=ImportError)
    from trajopt_jax.reference import solve_ipopt

    prob = Stages(DoubleIntegrator(), np.zeros(3), np.ones(1), (Leg((Point(10.0, None, None, tol=1e-3),), max_s=30.0),), segments=2)
    X, U = prob.path_seed(3.0)
    result = solve_ipopt(prob, X, U, prob.x0(X[0, -1]), max_wall_s=1e-12)
    assert result.status == 'wall_time' and not result.converged
    assert result.state['ipopt_duals_available'] == 0
    np.testing.assert_array_equal(result.X, X)
    np.testing.assert_array_equal(result.U, U)


def test_native_ipm_resume_matches_uninterrupted_device_iterations() -> None:
    prob = Stages(DoubleIntegrator(), np.zeros(3), np.ones(1), (Leg((Point(10.0, None, None, tol=1e-3),), max_s=30.0),), segments=4)
    X, U = prob.path_seed(3.0)
    x0 = prob.x0(X[0, -1])
    whole = ipm.solve(prob, X, U, x0, max_iter=4, verbose=False)
    first = ipm.solve(prob, X, U, x0, max_iter=2, verbose=False)
    resumed = ipm.solve(prob, first.X, first.U, x0, max_iter=2, verbose=False, resume=first.state)
    for key in whole.state:
        np.testing.assert_array_equal(whole.state[key], resumed.state[key], err_msg=key)


def test_native_ipm_resume_rejects_incompatible_and_external_checkpoints() -> None:
    prob = Stages(DoubleIntegrator(), np.zeros(3), np.ones(1), (Leg((Point(10.0, None, None, tol=1e-3),), max_s=30.0),), segments=2)
    X, U = prob.path_seed(3.0)
    x0 = prob.x0(X[0, -1])
    state = ipm.initial_state(prob, X, U, x0)
    with pytest.raises(ValueError, match='not both'):
        ipm.solve(prob, X, U, x0, warm=state, resume=state)
    with pytest.raises(ValueError, match='identical primal'):
        ipm.solve(prob, X + 0.01, U, x0, resume=state)
    with pytest.raises(ValueError, match='identical primal'):
        ipm.solve(prob, X, U, x0, resume=dict(state, masks=np.asarray(state['masks']) + 1))
    with pytest.raises(ValueError, match='native IPM'):
        ipm.solve(prob, X, U, x0, resume=dict(state, reconstructed_slacks=jnp.asarray(1.0)))
    with pytest.raises(ValueError, match='finite native'):
        ipm.solve(prob, X, U, x0, resume=dict(state, filt=np.full_like(state['filt'], np.nan)))


def test_brachistochrone_matches_the_cycloid() -> None:
    D, H = 10.0, 5.0
    phi = brentq(lambda f: (f - math.sin(f)) / (1 - math.cos(f)) - D / H, 0.1, 2 * math.pi - 0.1)
    R = H / (1 - math.cos(phi))
    t_cycloid = phi * math.sqrt(R / G)
    t = solve(Brachistochrone(), np.array([0.0, 0.0, 0.0, 0.0]), np.array([0.5]), Point(D, -H, None, tol=1e-3), speed=5.0)
    assert t == pytest.approx(t_cycloid, rel=2e-3)


class DataScaledIntegrator(DoubleIntegrator):
    """x'' = p a, |a| <= 1, the scale p as each stage's model data: the minimum time to ``d`` from rest is sqrt(2 d / p),
    so d(T)/d(p) = -T / (2 p)."""

    data_width = 1

    def rhs(self, s, u, u_rate, p, data):  # noqa: ANN001, ANN201 - the model protocol
        return jnp.stack([s[1], data[0] * u[0], jnp.ones(())]), jnp.zeros(1)


@pytest.mark.parametrize('p', [1.0, 2.5])
def test_data_sensitivity_matches_the_closed_form(p: float) -> None:
    from trajopt_jax.envelope import data_sensitivity, with_data

    d = 10.0
    prob = Stages(
        DataScaledIntegrator(), np.array([0.0, 0.0, 0.0]), np.array([1.0]), (Leg((Point(d, None, None, tol=1e-3),), max_s=30.0),), segments=30
    )
    X, U = prob.path_seed(3.0)
    res = ipm.solve(prob, X, U, prob.x0(X[0, -1]), max_iter=300, verbose=False, data=with_data(prob, np.array([p])))
    assert res.converged, res.status
    assert float(res.X[0, -1]) == pytest.approx(math.sqrt(2 * d / p), rel=2e-3)
    grad = data_sensitivity(prob, res.X, res.U, res.state, chunk=7)  # (7: blocks that do not divide the 31 stages)
    assert grad[0] == pytest.approx(-float(res.obj) / (2 * p), rel=1e-4)


def test_refs_override_the_models_scales_and_leave_the_optimum() -> None:
    d = 10.0
    start, u0, legs = np.array([0.0, 0.0, 0.0]), np.array([1.0]), (Leg((Point(d, None, None, tol=1e-3),), max_s=30.0),)
    prob = Stages(DoubleIntegrator(), start, u0, legs, segments=30, refs={'x': 1.0, 'v': 5.0})
    assert prob.ref[0] == 1.0 and prob.ref[1] == 5.0
    X, U = prob.path_seed(3.0)
    res = ipm.solve(prob, X, U, prob.x0(X[0, -1]), max_iter=300, verbose=False)
    assert res.converged and float(res.X[0, -1]) == pytest.approx(math.sqrt(2 * d), rel=2e-3)
    with pytest.raises(ValueError, match='no such states'):
        Stages(DoubleIntegrator(), start, u0, legs, segments=30, refs={'height': 1.0})


class DesignScaledIntegrator(DoubleIntegrator):
    def params(self) -> np.ndarray:
        return np.array([2.5])

    def design_bounds(self) -> np.ndarray:
        return np.array([[1.0, 4.0]])

    def design_constraints(self, params: Array) -> tuple:
        return ()

    def rhs(self, s: Array, u: Array, u_rate: Array, p: Array, data: Array) -> tuple[Array, Array]:
        return jnp.stack([s[1], p[0] * u[0], p[0] ** 2]), jnp.zeros(1)


@pytest.mark.parametrize('fixed_times', [False, True])
@pytest.mark.parametrize('warm', [False, True])
def test_native_initialization_preserves_free_design_seed_and_restores_fixed_start(fixed_times: bool, warm: bool) -> None:
    prob = Stages(
        DesignScaledIntegrator(),
        np.zeros(3),
        np.array([0.3]),
        (Leg(min_s=1.0, max_s=1.0 if fixed_times else 2.0),),
        segments=2,
        codesign=True,
        fixed_times=fixed_times,
    )
    X, U = prob.seed([1.0], lambda leg, t: np.zeros(3))
    x0 = prob.x0(1.0)
    fixed = np.setdiff1d(np.arange(prob.nx), prob.free)
    X[:, prob._il] = 0.6
    X[0, -1] = 1.5
    X[0, 0] = 0.25
    supplied = X.copy()
    expected = X.copy()
    expected[0, fixed] = x0[fixed]
    if warm:
        prev = ipm.initial_state(prob, X, U, x0)
        state = ipm.warm_state(prob, prev, X, U, x0, mu0=0.01)
    else:
        state = ipm.initial_state(prob, X, U, x0)
    np.testing.assert_array_equal(state['X'], expected)
    np.testing.assert_array_equal(X, supplied)
    np.testing.assert_array_equal(state['x0'][fixed], x0[fixed])


@pytest.mark.parametrize('scales', [(0.0,), (-1.0,), (float('nan'),), (float('inf'),), (1.0, 2.0)])
def test_design_refs_reject_invalid_scales(scales: tuple[float, ...]) -> None:
    with pytest.raises(ValueError, match='finite positive scale'):
        Stages(DesignScaledIntegrator(), np.zeros(3), np.array([0.3]), (Leg(min_s=1.0, max_s=1.0),), design_refs=scales)


def test_design_refs_preserve_physics_and_transform_jacobians_and_hessians() -> None:
    args = DesignScaledIntegrator(), np.zeros(3), np.array([0.3]), (Leg(min_s=1.0, max_s=1.0),)
    original = Stages(*args, segments=2, codesign=True, fixed_times=True)
    scale = math.sqrt(original.N + 1)
    normalized = Stages(*args, segments=2, codesign=True, fixed_times=True, design_refs=(2.5 * scale,))
    X, U = original.seed([1.0], lambda leg, t: np.array([0.375 * t**2, 0.75 * t, 6.25 * t]))
    transform = np.ones(original.nx)
    transform[original._il] = 1.0 / scale
    new_X = X * transform
    before, after = original.evaluate(X, U, True), normalized.evaluate(new_X, U, True)
    row_scale = np.ones((original.N + 1, original.ng))
    row_scale[0, 6:8] = 1.0 / scale
    expected = {
        'obj': before['obj'],
        'c': before['c'] * transform,
        'h': before['h'],
        'g': before['g'] * row_scale,
        'A': before['A'] * transform[None, :, None] / transform[None, None, :],
        'B': before['B'] * transform[None, :, None],
        'Gx': before['Gx'] * row_scale[:, :, None] / transform[None, None, :],
        'Gu': before['Gu'] * row_scale[:-1, :, None],
        'Hx': before['Hx'] / transform[None, None, :],
        'Hu': before['Hu'],
    }
    for name, value in expected.items():
        np.testing.assert_allclose(after[name], value, rtol=1e-12, atol=1e-12)
    lam, nu, nuh = np.ones(original.nx), np.ones(original.ng), np.ones(original.nh)
    tail = jnp.asarray(original.masks[0]), jnp.asarray(original.ends[0])
    old_hessian = original.raw['hessian_eq'](jnp.asarray(X[0]), jnp.asarray(U[0]), *tail, lam, nu, nuh)
    new_hessian = normalized.raw['hessian_eq'](jnp.asarray(new_X[0]), jnp.asarray(U[0]), *tail, lam / transform, nu / row_scale[0], nuh)
    z_scale = np.r_[transform, np.ones(original.nu)]
    np.testing.assert_allclose(new_hessian, old_hessian / z_scale[:, None] / z_scale[None, :], rtol=1e-12, atol=1e-12)


def test_stop_ends_at_rest_and_matches_the_bang_bang_time() -> None:
    from trajopt_jax.events import Stop

    d = 10.0  # (from rest to rest with |a| <= 1: accelerate half the way, brake half: T = 2 sqrt(d))
    prob = Stages(
        DoubleIntegrator(), np.array([0.0, 0.0, 0.0]), np.array([1.0]), (Leg((Point(d, None, None, tol=1e-3), Stop()), max_s=30.0),), segments=30
    )
    X, U = prob.path_seed(3.0)
    res = ipm.solve(prob, X, U, prob.x0(X[0, -1]), max_iter=300, verbose=False)
    assert res.converged, res.status
    assert float(res.X[0, -1]) == pytest.approx(2.0 * math.sqrt(d), rel=5e-3)
    assert abs(float(res.X[-1, 1] * prob.ref[1])) < 1e-3


def test_speed_ends_at_the_speed_in_the_least_time() -> None:
    from trajopt_jax.events import Speed

    v = 5.0  # (from rest with |a| <= 1: T = v)
    prob = Stages(DoubleIntegrator(), np.array([0.0, 0.0, 0.0]), np.array([1.0]), (Leg((Speed(v),), max_s=30.0),), segments=20)
    X, U = prob.path_seed(3.0)
    res = ipm.solve(prob, X, U, prob.x0(X[0, -1]), max_iter=300, verbose=False)
    assert res.converged, res.status
    assert float(res.X[0, -1]) == pytest.approx(v, rel=5e-3)
    assert float(res.X[-1, 1] * prob.ref[1]) == pytest.approx(v, rel=1e-3)


def test_trajectory_gives_times_and_named_unscaled_states() -> None:
    d = 10.0
    prob = Stages(DoubleIntegrator(), np.array([0.0, 0.0, 0.0]), np.array([1.0]), (Leg((Point(d, None, None, tol=1e-3),), max_s=30.0),), segments=30)
    X, U = prob.path_seed(3.0)
    tr = prob.trajectory(X)
    assert tr['t'][0] == 0.0 and tr['t'][-1] == pytest.approx(float(X[0, -1]))
    assert tr[prob.model.states[0].name][-1] == pytest.approx(float(X[-1, 0] * prob.ref[0]))
    assert len(tr['t']) == prob.N + 1 and set(tr['mission']) == {0}


def test_a_chained_trajectory_ends_one_mission_and_starts_the_next_at_its_own_start() -> None:
    from trajopt_jax.stages import Mission, chained

    leg = Leg((Point(10.0, None, None, tol=1e-3),), max_s=30.0)
    first = Mission(np.array([0.0, 0.0, 0.0]), np.array([1.0]), (leg,))
    second = Mission(np.array([5.0, 0.0, 0.0]), np.array([1.0]), (leg,))
    prob = chained(DoubleIntegrator(), [first, second], segments=10)
    X, U = prob.path_seed(3.0)
    tr = prob.trajectory(X)
    (k,) = prob.junctions
    x = tr[prob.model.states[0].name]
    assert len(tr['t']) == prob.N + 2 and list(tr['mission']).count(0) == k + 1 and list(tr['stage'][k : k + 2]) == [k, k]
    assert tr['mission'][k] == 0 and tr['t'][k] > 0.0 and x[k] == pytest.approx(float(X[k, 0] * prob.ref[0]))  # (the first's end)
    assert tr['mission'][k + 1] == 1 and tr['t'][k + 1] == 0.0 and x[k + 1] == pytest.approx(5.0)  # (the second's own start)
    assert np.all(np.diff(tr['t'][: k + 1]) > 0) and np.all(np.diff(tr['t'][k + 1 :]) > 0)


def test_seed_from_a_flown_trajectory() -> None:
    """Stages.seed from the exact optimum (full acceleration from rest: x = t^2 / 2): its states and controls land at
    the nodes and the solve starts there, converging at once."""
    d = 10.0
    T = math.sqrt(2 * d)
    start, u0, legs = np.array([0.0, 0.0, 0.0]), np.array([1.0]), (Leg((Point(d, None, None, tol=1e-3),), max_s=30.0),)
    prob = Stages(DoubleIntegrator(), start, u0, legs, segments=30)

    def state_at(_: int, w: float) -> np.ndarray:
        t = w * T
        return np.array([t * t / 2, t, t])

    X, U = prob.seed([T], state_at, lambda _, w: np.array([1.0]))
    assert np.allclose(X[:, 3], 1.0) and X[-1, 0] * prob.ref[0] == pytest.approx(d)  # (the controls, the end's position)
    res = ipm.solve(prob, X, U, prob.x0(X[0, -1]), max_iter=50, verbose=False)
    assert res.iterations <= 15 and float(res.X[0, -1]) == pytest.approx(T, rel=2e-3)


def test_central_barrier_solution_is_not_zero_nlp_complementarity() -> None:
    prob = Stages(DoubleIntegrator(), np.zeros(3), np.zeros(1), (Leg((), min_s=1.0, max_s=1.0),), segments=2, fixed_times=True)
    X, U = prob.seed([1.0], lambda i, w: np.array([0.0, 0.0, w]))
    state = ipm.initial_state(prob, X, U, prob.x0(1.0), mu0=0.1)
    step = ipm.make_step(prob, parallel=False, tol=1e-6)
    _, info = step(state)
    assert float(info['comp']) == pytest.approx(0.1)
    assert float(info['barrier_comp']) < 1e-12
    assert float(info['mu']) == pytest.approx(0.1)


def test_inconsistent_slack_cannot_hide_inequality_complementarity() -> None:
    prob = Stages(DoubleIntegrator(), np.zeros(3), np.zeros(1), (Leg((), min_s=1.0, max_s=1.0),), segments=2, fixed_times=True)
    X, U = prob.seed([1.0], lambda i, w: np.array([0.0, 0.0, w]))
    state = ipm.initial_state(prob, X, U, prob.x0(1.0), mu0=0.1)
    state['s'] = state['s'].at[0, 0].set(1e-10)
    state['v'] = state['v'].at[0, 0].set(1.0)
    step = ipm.make_step(prob, parallel=False, tol=1e-6)
    _, info = step(state)
    assert float(info['feas']) == pytest.approx(1.0 - 1e-10)
    assert float(info['comp']) == pytest.approx(1.0)
