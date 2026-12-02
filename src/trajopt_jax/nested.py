"""Nested co-design: an outer loop over a few design variables whose inner solve is the stage problem at a fixed design,
the design entering as model data (one compiled problem for every design) and the design gradient the optimum's
sensitivity to that data (trajopt_jax.envelope) chained through the data's own map by a vector-Jacobian product.

``Nested(prob, X, U, stage_data)`` solves at a design and returns (objective, gradient); each solve starts from the
last converged one, its multipliers kept and its slacks on the central path at ``warm_mu``, and a design far from it is
reached in steps of at most ``max_step`` (relative), each warm. ``trust_region`` is the outer loop: a box-constrained
trust-region BFGS for a few design variables, with constraints on the design ``c(design) >= 0`` given with their Jacobian
(each step then a small QP on their linearisation, corrected back onto them); ``Nested.optimise`` runs it on the design over its size (on the
missions' weighted sum, or with ``risk`` their conditional value at risk, ``cvar``), ``scenarios`` over several
problems sharing the design, and ``Nested.check`` compares the gradient with re-solves either side.

Why (the wing, 2026-11-23/24): all-at-once co-design (the design as constant states) stalled at two designs both beaten
by a fixed one, and with the design's map inside every node it took 5.5 GB a 128-stage block; restarted at mu 0.1 a
design re-converged into another local optimum ~1 % away, which a design gradient cannot see; SLSQP's first step moved
the span 33 % (314 iterations, 20 min) where 5 % steps take ~20 each; scipy's trust-constr held every step to 1-2 %
(its barrier as large as the objective's gradient).
"""

from __future__ import annotations

import math
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.optimize import minimize, nnls

from trajopt_jax import ipm
from trajopt_jax._jax import jax, jnp
from trajopt_jax.envelope import data_sensitivity, mission_objectives, mission_parts, with_data
from trajopt_jax.stages import Stages

WARM_MU = 1e-5
MAX_STEP = 0.05
TR_RADIUS0, TR_RADIUS_MIN, TR_RADIUS_MAX = 0.1, 1e-3, 0.4  # (the trust region's radii: max-norm steps in the outer variables)
TR_ACCEPT, TR_SHRINK, TR_GROW = 0.1, 0.25, 0.75  # (its ratio thresholds, actual over predicted reduction)
TR_GTOL = 1e-4  # (the projected gradient's max at which it stops)
TR_PRED_MIN = 1e-9  # (with constraints: the QP step's predicted reduction at which it stops, a KKT point)
CORRECTIONS = 3  # (least-norm steps back onto the constraints a step's curvature left violated)

SOLVED = ('converged', 'acceptable')  # (the IPM's statuses a solve must reach to count: a scenario's start, an outer step)
Constraints = Callable[[np.ndarray], tuple[np.ndarray, np.ndarray]]  # (design -> (c, dc/d design), feasible at c >= 0)


@dataclass(frozen=True)
class Region:
    """The design's feasible region in the outer loop: the box ``lo``-``hi``, ``feasible(design)`` (a check each step must pass:
    a step failing it is halved) and ``constraints(design) -> (c, J)`` (``c >= 0`` feasible, ``J`` its Jacobian: each
    step solves the BFGS model's QP on their linearisation, so a step may slide along a constraint it starts on, where
    halving would stall). In the outer variables: ``scaled(size)``."""

    lo: np.ndarray
    hi: np.ndarray
    feasible: Callable[[np.ndarray], bool] | None = None
    constraints: Constraints | None = None

    def scaled(self, size: np.ndarray) -> Region:
        """The region on ``design / size``."""
        feasible, constraints = self.feasible, self.constraints

        def scaled_constraints(z: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            if constraints is None:
                raise ValueError('no constraints')
            c, J = constraints(z * size)
            return np.asarray(c, float), np.asarray(J, float) * size

        return Region(
            np.asarray(self.lo, float) / size,
            np.asarray(self.hi, float) / size,
            None if feasible is None else (lambda z: feasible(z * size)),
            None if constraints is None else scaled_constraints,
        )


class Nested:
    """The problem solved at a design: ``stage_data(p) -> row`` (JAX) puts the design into the model data's ``columns``
    of every stage (the rest from ``base``, each stage's own); ``start(p) -> (scaled start states, start controls)``, if
    given, makes the fixed start depend on the design too (a start trimmed for it), its share of the gradient through the
    start rows' multipliers. ``report(prob, res) -> dict`` adds fields to each solve's log line. ``scale``: each design
    variable's typical size, the continuation's steps at most MAX_STEP of it (default the last converged value's size, 1
    where that is 0: the whoop's stock prop pitch, whose first 1e-7 step went in 2400 steps). Each design's (objective,
    gradient) cached: optimisers ask for the function and the gradient at one point separately. ``missions``: each
    mission's own objective and gradient kept too (a chained problem: ``Nested.parts``, what ``optimise(risk=...)`` needs)."""

    def __init__(
        self,
        prob: Stages,
        X: np.ndarray,
        U: np.ndarray,
        stage_data: Callable[[Any], Any],
        *,
        start: Callable[[Any], Any] | None = None,
        base: tuple[np.ndarray, np.ndarray] | None = None,
        columns: slice | None = None,
        report: Callable[[Stages, Any], dict] | None = None,
        scale: np.ndarray | None = None,
        max_iter: int = 500,
        verbose: bool = False,
        missions: bool = False,
    ) -> None:
        self.prob, self.X, self.U = prob, X, U
        self.stage_data, self.start, self.base, self.columns = stage_data, start, base, columns
        self.report, self.max_iter, self.verbose = report, max_iter, verbose
        self.scale = None if scale is None else np.asarray(scale, float)
        self.cache: dict[tuple, tuple[float, np.ndarray]] = {}
        self.state: dict | None = None
        self.at: np.ndarray | None = None  # (the design of the last converged solve, which the next one starts from)
        self.best: tuple[float, np.ndarray, np.ndarray, np.ndarray] | None = None  # (objective, design, X, U)
        self.log: list[dict] = []
        self.missions = mission_parts(prob) if missions else None
        self.per_mission: dict[tuple, tuple[np.ndarray, np.ndarray]] = {}

    def __call__(self, design: np.ndarray) -> tuple[float, np.ndarray]:
        design = np.asarray(design, float)
        key = tuple(np.round(design, 9))
        if key in self.cache:
            return self.cache[key]
        if self.at is not None:  # (far from the last converged design: there in steps of at most MAX_STEP, each warm)
            size = self.scale if self.scale is not None else np.where(np.abs(self.at) > 1e-9, np.abs(self.at), 1.0)
            rel = np.abs(design - self.at) / size
            n, at = int(np.ceil(np.max(rel) / MAX_STEP)), self.at.copy()
            for i in range(1, n):
                self.solve(at + (design - at) * i / n, step=True)
        return self.solve(design)

    def _x0(self, p: Any) -> tuple[np.ndarray, Callable | None, int]:
        """The fixed start for ``p`` (the problem's own without ``start``), its VJP and its length."""
        if self.start is None:
            x0 = self.prob.x0(self.X[0, -1])
            return x0, None, 0
        head, to_head = jax.vjp(self.start, p)
        return np.concatenate([np.asarray(head), np.asarray(self.prob.x0(self.X[0, -1]))[len(head) :]]), to_head, len(head)

    def solve(self, design: np.ndarray, step: bool = False) -> tuple[float, np.ndarray]:
        """One warm solve at ``design``: (objective, gradient); a step's result is not cached. A solve short of
        SOLVED returns an infinite objective (and its gradient, unchecked), which the trust region rejects: the wing's
        co-design took a 500-iteration solve's lower objective and its 1e25 gradient as a step, and its BFGS model went
        singular (E123, 2026-12-02)."""
        prob, p, t = self.prob, jnp.asarray(design), time.time()
        row, to_design = jax.vjp(self.stage_data, p)
        data = with_data(prob, np.asarray(row), self.base, self.columns)
        x0, to_head, n_head = self._x0(p)
        warm = dict(warm=self.state, mu0=WARM_MU) if self.state is not None else {}
        res = ipm.solve(prob, self.X, self.U, x0, max_iter=self.max_iter, verbose=self.verbose, parallel=False, data=data, **warm)
        grad = np.asarray(to_design(jnp.asarray(data_sensitivity(prob, res.X, res.U, res.state, columns=self.columns)))[0])
        if to_head is not None:
            if res.lam0 is None:
                raise ValueError("a design-dependent start needs the start rows' multipliers (IPMResult.lam0)")
            grad = grad + np.asarray(to_head(-jnp.asarray(res.lam0[:n_head]))[0])
        solved = res.status in SOLVED
        if solved and not np.all(np.isfinite(grad)):  # (a NaN gradient sent the outer loop to an all-NaN design: the whoop, 2026-11-25)
            raise FloatingPointError(f'design gradient not finite at {design} ({res.status} after {res.iterations} iterations): {grad}')
        if res.converged:  # (the next solve starts from this one: warm only from a converged point)
            self.X, self.U, self.state, self.at = res.X, res.U, res.state, design.copy()
            best = self.best
            if best is None or res.obj < best[0]:
                self.best = (float(res.obj), design.copy(), res.X, res.U)
        line = dict(design=design.tolist(), obj=float(res.obj), grad=grad.tolist(), status=res.status, iterations=int(res.iterations),
                    seconds=round(time.time() - t, 1), step=step)  # fmt: skip
        line |= self.report(prob, res) if self.report else {}
        self.log.append(line)
        print(f'{"step" if step else "eval"} {len(self.log)}: design {np.array2string(design, precision=4)} obj {res.obj:.6f} grad '
              f'{np.array2string(grad, precision=4)} {res.status} it {res.iterations} {line["seconds"]} s', flush=True)  # fmt: skip
        out = (float(res.obj) if solved else math.inf, grad)
        if not step:
            self.cache[tuple(np.round(design, 9))] = out
            if self.missions is not None and solved:
                grads = [to_design(jnp.asarray(data_sensitivity(prob, res.X, res.U, res.state, columns=self.columns, part=part)))[0]
                         for part in self.missions]  # fmt: skip
                self.per_mission[tuple(np.round(design, 9))] = (mission_objectives(prob, res.X), np.asarray(grads))
        return out

    def parts(self, design: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Each mission's weighted objective and its gradient at ``design`` (``missions=True``; the design's start, as
        ``start``'s share, is not split by mission)."""
        if self.missions is None:
            raise ValueError('Nested.parts needs missions=True')
        if self.start is not None:
            raise ValueError('Nested.parts: a design-dependent start is not split by mission')
        self(design)
        return self.per_mission[tuple(np.round(np.asarray(design, float), 9))]

    def check(self, design: np.ndarray, step: np.ndarray) -> dict:
        """The gradient at ``design`` against re-solves at ``design +- step`` from the same converged state (a check,
        not the method): the envelope's directional derivative along ``step`` and the re-solves' central difference.
        Near an optimum judge the absolute error (docs/SOLVING.md)."""
        design, step = np.asarray(design, float), np.asarray(step, float)
        obj, grad = self(design)
        state, X, U, at = self.state, self.X, self.U, self.at
        sides = []
        for sign in (1.0, -1.0):
            self.state, self.X, self.U, self.at = state, X, U, at
            sides.append(self(design + sign * step)[0])
        self.state, self.X, self.U, self.at = state, X, U, at
        envelope, resolves = float(grad @ step), (sides[0] - sides[1]) / 2.0
        print(f'along {np.array2string(step, precision=4)}: envelope {envelope:.6e}, re-solves {resolves:.6e}', flush=True)
        return dict(design=design.tolist(), objective=obj, grad=grad.tolist(), envelope=envelope, resolves=float(resolves))

    def optimise(
        self,
        start: np.ndarray,
        lo: np.ndarray,
        hi: np.ndarray,
        feasible: Callable[[np.ndarray], bool] | None = None,
        maxiter: int = 30,
        risk: float | None = None,
        constraints: Constraints | None = None,
    ) -> dict:
        """Co-design from ``start`` within ``lo``-``hi``: ``trust_region`` on the design over its size (``scale``, else
        the start's, 1 where 0) and the objective over its magnitude at the start, ``feasible(design)`` holding each step
        and ``constraints`` (``Region``) each step's QP; the result's design solved last (its solution ``best`` when it is
        the best). ``risk=beta`` (``missions=True``): the missions' CVaR at ``beta`` (``cvar``) in place of their
        weighted sum."""

        def objective(design: np.ndarray) -> tuple[float, np.ndarray]:
            if risk is None:
                return self(design)
            objs, grads = self.parts(design)
            return cvar(objs, grads, risk)

        return outer(objective, np.asarray(start, float), Region(lo, hi, feasible, constraints), maxiter, self.scale, lambda: len(self.log))


def scenarios(
    inners: list[Nested],
    start: np.ndarray,
    lo: np.ndarray,
    hi: np.ndarray,
    feasible: Callable[[np.ndarray], bool] | None = None,
    maxiter: int = 30,
    risk: float | None = None,
    weights: np.ndarray | None = None,
    constraints: Constraints | None = None,
) -> dict:
    """Co-design over scenarios that are each their own problem (``inners``: one ``Nested`` each, sharing the design):
    their weighted sum (``weights``, alike by default), or with ``risk`` their CVaR (``cvar``, unweighted: scenarios of
    one course compare by their objectives). Each scenario solves warm from its own last solution, as the old bilevel
    co-design's processes did (``constraints``: ``Region``); chained into one problem, the whoop's lap in four winds never converged at the stock
    design (800-1500 iterations from the path seed or from each wind's own lap, 2026-11-26)."""
    w = np.full(len(inners), 1.0 / len(inners)) if weights is None else np.asarray(weights, float)
    _feasible_start(inners, np.asarray(start, float))

    def objective(design: np.ndarray) -> tuple[float, np.ndarray]:
        objs, grads = zip(*(inner(design) for inner in inners), strict=True)
        if risk is not None:
            return cvar(np.array(objs), np.array(grads), risk)
        return float(w @ np.array(objs)), w @ np.array(grads)

    region = Region(lo, hi, feasible, constraints)
    return outer(objective, np.asarray(start, float), region, maxiter, inners[0].scale, lambda: sum(len(i.log) for i in inners))


def _feasible_start(inners: list[Nested], start: np.ndarray) -> None:
    """Every scenario solved at the start design before the outer loop, stopping on any that does not converge: a
    scenario the start design cannot fly gives the outer loop no gradient to follow (the stock whoop in a 6 m/s
    headwind, which the lap co-design flies: three runs went nowhere from stock, 2026-11-26). Start from a design that
    flies every scenario, or reach the hard one by continuation in its own parameter first (docs/SOLVING.md)."""
    failed = []
    for i, inner in enumerate(inners):
        inner(start)
        status = inner.log[-1]['status']
        if status not in SOLVED:
            failed.append(f'scenario {i}: {status} after {inner.log[-1]["iterations"]} iterations')
    if failed:
        raise ValueError('scenarios do not all solve at the start design (' + '; '.join(failed) + '): start from a design that flies them all')


def outer(
    objective: Callable[[np.ndarray], tuple[float, np.ndarray]],
    start: np.ndarray,
    region: Region,
    maxiter: int,
    scale: np.ndarray | None,
    solves: Callable[[], int],
) -> dict:
    """``trust_region`` on the design over its size (``scale``, else the start's, 1 where 0) and the objective over its
    magnitude at the start, within ``region``; the result's design evaluated last."""
    size = scale if scale is not None else np.where(np.abs(start) > 1e-9, np.abs(start), 1.0)
    obj0 = max(abs(objective(start)[0]), 1e-12)  # (a magnitude: a range objective is negative, the distance flown)

    def fg(z: np.ndarray) -> tuple[float, np.ndarray]:
        obj, grad = objective(z * size)
        return obj / obj0, grad * size / obj0

    lim = region.scaled(size)
    t = time.time()
    out = trust_region(fg, start / size, lim.lo, lim.hi, lim.feasible, maxiter, lim.constraints)
    design = out['z'] * size
    obj, _ = objective(design)
    print(f'outer: {out["message"]} ({out["iterations"]} iterations, {solves()} solves, {time.time() - t:.0f} s) objective {obj:.6f}', flush=True)
    return dict(design=design.tolist(), objective=obj, message=out['message'], iterations=out['iterations'], solves=solves(),
                seconds=round(time.time() - t, 1))  # fmt: skip


def cvar(objs: np.ndarray, grads: np.ndarray, beta: float) -> tuple[float, np.ndarray]:
    """The conditional value at risk of the missions' objectives at ``beta`` (the mean of the worst ``beta`` share, a
    fraction of a mission counted in part; 1 is the mean, 1 / N the worst) and its gradient (theirs, so weighted). The
    objectives are taken as given: weight the missions alike (one common scale) for scenarios of one course.
    Rockafellar and Uryasev's form, minimised here directly: it is the value whatever the level, the epigraph's
    variable eliminated, so the outer loop stays on the design's bounds alone."""
    if not 0.0 < beta <= 1.0:
        raise ValueError(f'cvar: beta {beta} outside (0, 1]')
    objs, grads = np.asarray(objs, float), np.asarray(grads, float)
    k = beta * len(objs)
    w = np.clip(k - np.arange(len(objs)), 0.0, 1.0)  # (the worst first: whole missions, then a part of the next)
    order = np.argsort(-objs)
    weights = np.zeros(len(objs))
    weights[order] = w / k
    return float(weights @ objs), weights @ grads


def _box_step(gz: np.ndarray, B: np.ndarray, z: np.ndarray, lo: np.ndarray, hi: np.ndarray, radius: float) -> np.ndarray | None:
    """The BFGS step on the variables free of the box, clipped to the radius and the box; None at a projected-gradient
    stationary point (TR_GTOL)."""
    free = ~(((z <= lo) & (gz > 0)) | ((z >= hi) & (gz < 0)))
    if np.max(np.abs(gz[free]), initial=0.0) < TR_GTOL:
        return None
    p = np.zeros_like(z)
    p[free] = -np.linalg.solve(B[np.ix_(free, free)], gz[free])
    p *= min(1.0, radius / max(np.max(np.abs(p)), 1e-12))
    return np.clip(z + p, lo, hi) - z


def _multipliers(gz: np.ndarray, B: np.ndarray, p: np.ndarray, c: np.ndarray, J: np.ndarray, at_box: np.ndarray) -> np.ndarray:
    """The QP's constraint multipliers (non-negative least squares on its stationarity, the variables at the box or the
    radius left out): the Lagrangian's curvature for the BFGS update."""
    active = c + J @ p <= 1e-9 * np.maximum(1.0, np.abs(c))
    lam = np.zeros(len(c))
    if active.any() and (~at_box).any():
        lam[active] = nnls(J[np.ix_(active, ~at_box)].T, (gz + B @ p)[~at_box])[0]
    return lam


def _qp_step(gz: np.ndarray, B: np.ndarray, z: np.ndarray, region: Region, radius: float) -> tuple[np.ndarray, np.ndarray] | None:
    """The BFGS model's minimum over the radius (max-norm), the box and the constraints linearised at ``z`` (SLSQP on the
    QP: no outer solves), then least-norm corrections back onto any constraint the step's curvature left violated:
    (the step, the QP's multipliers); None at a KKT point (the QP's predicted reduction below TR_PRED_MIN)."""
    if region.constraints is None:
        raise ValueError('_qp_step: no constraints')
    c, J = region.constraints(z)
    lb, ub = np.maximum(region.lo - z, -radius), np.minimum(region.hi - z, radius)
    res = minimize(
        lambda p: (float(gz @ p + 0.5 * p @ B @ p), gz + B @ p), np.clip(np.zeros_like(z), lb, ub), jac=True, method='SLSQP',
        bounds=list(zip(lb, ub, strict=True)), constraints=[dict(type='ineq', fun=lambda p: c + J @ p, jac=lambda p: J)],
        options=dict(maxiter=200, ftol=1e-15),
    )  # fmt: skip
    p = np.clip(res.x, lb, ub)
    if -(gz @ p + 0.5 * p @ B @ p) < TR_PRED_MIN:
        return None
    lam = _multipliers(gz, B, p, c, J, (p <= lb + 1e-12) | (p >= ub - 1e-12))
    for _ in range(CORRECTIONS):
        c1, J1 = region.constraints(z + p)
        bad = c1 < 0
        if not bad.any():
            break
        Ja = J1[bad]
        p = np.clip(z + p - Ja.T @ np.linalg.lstsq(Ja @ Ja.T, c1[bad], rcond=None)[0], region.lo, region.hi) - z
    return p, lam


def _bfgs(B: np.ndarray, p: np.ndarray, y: np.ndarray, damped: bool) -> np.ndarray:
    """B updated on the step ``p`` and the gradient change ``y``: skipped without positive curvature, or ``damped``
    (Powell's, for a Lagrangian's curvature that may be negative) blended toward B p until p y >= 0.2 p B p."""
    Bp = B @ p
    pBp = p @ Bp
    if damped and p @ y < 0.2 * pBp:
        theta = 0.8 * pBp / (pBp - p @ y)
        y = theta * y + (1 - theta) * Bp
    if p @ y <= 1e-12:
        return B
    return B - np.outer(Bp, Bp) / pBp + np.outer(y, y) / (p @ y)


def trust_region(
    fg: Callable[[np.ndarray], tuple[float, np.ndarray]],
    z: np.ndarray,
    lo: np.ndarray,
    hi: np.ndarray,
    feasible: Callable[[np.ndarray], bool] | None = None,
    maxiter: int = 30,
    constraints: Constraints | None = None,
) -> dict:
    """A box-constrained trust-region BFGS for a few outer variables (scaled to ~1): the BFGS step clipped to the radius
    (max-norm) and the box (with ``constraints``, ``Region``: the model's QP over them, ``_qp_step``), shortened while
    ``feasible`` fails; accepted when the reduction is at least TR_ACCEPT of the model's, the radius halved below
    TR_SHRINK and doubled above TR_GROW at the radius. Stops on the projected gradient (TR_GTOL; with constraints the
    QP's predicted reduction, TR_PRED_MIN), the radius (TR_RADIUS_MIN) or ``maxiter``."""
    region = Region(lo, hi, feasible, constraints)
    f, gz = fg(z)
    if not np.isfinite(f):
        raise ValueError(f'the start is not solved (objective {f}): start from a design the inner problem solves')
    B = np.eye(len(z)) * max(np.linalg.norm(gz), 1e-12) / TR_RADIUS0  # (the first step: the radius, along -g)
    radius, message, it = TR_RADIUS0, 'max_iter', 0
    lam = np.zeros(0)
    for it in range(1, maxiter + 1):
        if constraints is None:
            p = _box_step(gz, B, z, lo, hi, radius)
        else:
            qp = _qp_step(gz, B, z, region, radius)
            p, lam = (None, lam) if qp is None else qp
        if p is None:
            message = 'gradient' if constraints is None else 'kkt'
            break
        while feasible is not None and not feasible(z + p) and np.max(np.abs(p)) > 1e-6:
            p *= 0.5
        pred = -(gz @ p + 0.5 * p @ B @ p)
        f1, g1 = fg(z + p)
        solved = np.isfinite(f1)  # (an unsolved trial: rejected, and its gradient kept out of the model)
        ratio = (f - f1) / pred if pred > 0 and solved else -1.0
        if solved:
            y = g1 - gz  # (BFGS on every solved trial: its gradients are exact either way; with constraints the Lagrangian's)
            if constraints is not None:
                y = y - (constraints(z + p)[1] - constraints(z)[1]).T @ lam
            B = _bfgs(B, p, y, constraints is not None)
        step = np.max(np.abs(p))
        print(f'outer {it}: f {f:.6f} -> {f1:.6f} ratio {ratio:.2f} step {step:.3f} radius {radius:.3f}', flush=True)
        if ratio >= TR_ACCEPT:
            z, f, gz = z + p, f1, g1
        radius = radius * 0.5 if ratio < TR_SHRINK else min(TR_RADIUS_MAX, radius * 2.0) if ratio > TR_GROW and step >= 0.9 * radius else radius
        if radius < TR_RADIUS_MIN:
            message = 'radius'
            break
    return dict(z=z, f=f, iterations=it, message=message)
