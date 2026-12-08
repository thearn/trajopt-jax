"""Maximum-residual guarding must cover every actual trial, including fallback."""

import numpy as np
import pytest
from test_standard import DoubleIntegrator

from trajopt_jax import ipm
from trajopt_jax._jax import jax, jnp
from trajopt_jax.events import Leg, Point
from trajopt_jax.stages import Stages


def search_fixture(line_search, growth, residual, correction=1.0, reject_filter=False):
    step = object.__new__(ipm._Step)
    step.max_residual_growth, step.tol = growth, 1e-6
    step.residual_floor = step.tol
    step.line_search, step.ci, step.cscale = line_search, 0, 1.0

    def evaluate(X, U, st):
        return (
            jnp.zeros((1, 1)),
            -jnp.ones((1, 1)),
            jnp.zeros(0),
            jnp.zeros((1, 1)),
            -100.0 * X[0, 0],
            jnp.reshape(residual(X[0, 0]), (1, 1)),
        )

    step.evaluate = evaluate
    if reject_filter:
        step._acceptance = lambda st, k: lambda th, ba, a: jnp.asarray(False)
    st = dict(mu=jnp.array(0.1), tinit=jnp.inf, tfin=jnp.inf, filt=jnp.full((ipm.FILTER, 2), jnp.inf))
    k = dict(
        mu=jnp.array(0.1),
        X=jnp.zeros((1, 1)),
        U=jnp.zeros((1, 1)),
        s=jnp.ones((1, 1)),
        dX=jnp.ones((1, 1)),
        dU=jnp.zeros((1, 1)),
        ds=jnp.zeros((1, 1)),
        dXc=jnp.full((1, 1), correction),
        dUc=jnp.zeros((1, 1)),
        dsc=jnp.zeros((1, 1)),
        a_p=jnp.array(1.0),
        a_c=jnp.array(1.0),
        c0=jnp.zeros(0),
        cd=jnp.zeros((1, 1)),
        r_g=jnp.zeros((1, 1)),
        Hr=jnp.reshape(residual(jnp.array(0.0)), (1, 1)),
        obj=jnp.array(0.0),
    )
    th, ba, ok = step._trial_merit(k['X'] + k['dX'], k['U'], k['s'], k['mu'], st, k)
    k.update(th_first=th, bar_first=ba, first_growth_ok=ok)

    def run():
        trial = dict(k)
        step._search(st, trial)
        return trial['alpha'], trial['use_c'], trial['any_ok']

    return step, k, jax.jit(run)


@pytest.mark.parametrize('line_search', ['loop', 'batched'])
@pytest.mark.parametrize('correction', [1.0, 0.1])
def test_growth_guard_rejects_full_step_and_checks_correction(line_search, correction):
    residual = lambda a: jnp.where(a == 0, 0.001, jnp.where(a > 0.2, 0.01, 0.0009))
    _, _, unguarded = search_fixture(line_search, None, residual, correction)
    alpha, use_c, accepted = unguarded()
    assert float(alpha) == 1.0 and not bool(use_c) and bool(accepted)
    _, _, guarded = search_fixture(line_search, 1.0, residual, correction)
    alpha, use_c, accepted = guarded()
    assert bool(accepted)
    assert bool(use_c) == (correction == 0.1)
    assert float(alpha) == (1.0 if correction == 0.1 else 0.125)


@pytest.mark.parametrize('line_search', ['loop', 'batched'])
@pytest.mark.parametrize('unsafe_fallback', [False, True])
def test_fallback_guard_checks_actual_point_not_last_backtrack(line_search, unsafe_fallback):
    def residual(a):
        # The final backtrack is 2**-11, not the 0.001 fallback.
        spike = jnp.abs(a - 0.001) < 1e-8
        return jnp.where(spike & unsafe_fallback, 0.01, 0.001)

    _, _, original = search_fixture(line_search, None, residual, reject_filter=True)
    assert float(original()[0]) == pytest.approx(0.001)
    _, _, guarded = search_fixture(line_search, 1.0, residual, reject_filter=True)
    alpha, _, accepted = guarded()
    assert not bool(accepted)
    assert float(alpha) == pytest.approx(0.0 if unsafe_fallback else 0.001)


@pytest.mark.parametrize('component', ['c0', 'cd', 'r_g', 'Hr'])
def test_growth_guard_covers_all_residuals_and_tolerance_floor(component):
    step, k, _ = search_fixture('loop', 1.0, lambda a: jnp.array(0.0))
    residuals = dict(c0=jnp.zeros(0), cd=jnp.zeros((1, 1)), r_g=jnp.zeros((1, 1)), Hr=jnp.zeros((1, 0)))
    residuals[component] = jnp.array([2e-6])
    assert not bool(step._growth_ok(residuals['c0'], residuals['cd'], residuals['r_g'], residuals['Hr'], k))
    residuals[component] = jnp.array([5e-7])
    assert bool(step._growth_ok(residuals['c0'], residuals['cd'], residuals['r_g'], residuals['Hr'], k))


@pytest.mark.parametrize('growth', [0.0, 0.99, np.inf, np.nan])
def test_invalid_growth_option_is_refused(growth):
    problem = Stages(DoubleIntegrator(), np.zeros(3), np.ones(1), (Leg((Point(10.0, None, None, tol=1e-3),), max_s=30.0),), segments=2)
    with pytest.raises(ValueError, match='max_residual_growth'):
        ipm.make_step(problem, False, 1e-6, max_residual_growth=growth)


def test_solve_forwards_growth_and_floor_without_reusing_default_step():
    problem = Stages(DoubleIntegrator(), np.zeros(3), np.ones(1), (Leg((Point(10.0, None, None, tol=1e-3),), max_s=30.0),), segments=2)
    X, U = problem.path_seed(3.0)
    x0 = problem.x0(X[0, -1])
    original = ipm.solve(problem, X, U, x0, max_iter=2, verbose=False)
    guarded = ipm.solve(problem, X, U, x0, max_iter=2, verbose=False, max_residual_growth=1e6)
    floored = ipm.solve(problem, X, U, x0, max_iter=2, verbose=False, max_residual_growth=1e6, residual_floor=1e-6)
    assert original.status == guarded.status
    for name in original.state:
        np.testing.assert_array_equal(original.state[name], guarded.state[name], err_msg=name)
        np.testing.assert_array_equal(original.state[name], floored.state[name], err_msg=name)
    options = {key[-3:-1] for key in ipm._STEPS if key[0] == id(problem)}
    assert options == {(None, None), (1e6, None), (1e6, 1e-6)}


def test_explicit_floor_is_independent_of_stopping_tolerance():
    step, k, _ = search_fixture('loop', 1.0, lambda a: jnp.array(0.0))
    step.tol, step.residual_floor = 1e-9, 1e-6
    empty = jnp.zeros(0)
    assert bool(step._growth_ok(empty, empty, empty, jnp.array([5e-7]), k))
    assert not bool(step._growth_ok(empty, empty, empty, jnp.array([2e-6]), k))
    step.residual_floor = step.tol
    assert not bool(step._growth_ok(empty, empty, empty, jnp.array([5e-7]), k))


@pytest.mark.parametrize('floor', [0.0, -1.0, np.inf, np.nan])
def test_invalid_residual_floor_is_refused(floor):
    problem = Stages(DoubleIntegrator(), np.zeros(3), np.ones(1), (Leg((Point(10.0, None, None, tol=1e-3),), max_s=30.0),), segments=2)
    with pytest.raises(ValueError, match='residual_floor'):
        ipm.make_step(problem, False, 1e-9, max_residual_growth=1.0, residual_floor=floor)


def test_residual_floor_cannot_be_silently_ignored():
    problem = Stages(DoubleIntegrator(), np.zeros(3), np.ones(1), (Leg((Point(10.0, None, None, tol=1e-3),), max_s=30.0),), segments=2)
    with pytest.raises(ValueError, match='requires max_residual_growth'):
        ipm.make_step(problem, False, 1e-9, residual_floor=1e-6)
