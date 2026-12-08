"""The generic stage problem (doc/SPEC-vehicle-interface.md sections 3-5): any declared vehicle model on a list of legs,
each ending at an event, transcribed as Radau IIA stages for whoop.ipm (the device solver) to solve unchanged.

Stages k = 0..N-1, N = legs x segments, one 3-point Radau IIA collocation segment a stage:
- state x = (the model's states over their scales, the control knot entering the stage, the leg's duration tau);
- control u = (the knot leaving the stage, d_tau (moves tau on a leg's last stage only), the segment's three point
  states Z1..Z3 scaled); the controls are linear across a stage, their rates the knots' slope;
- stage equalities: the collocation defects; inequalities at each stage start: the model's path constraints, the control box
  and rate limits, the leg time, and the leg-end event's rows (masked where no leg ends);
- the objective the final cost state (whoop.ipm reads X[N, ci] ref[ci] / 10).

Events (the user's decision, 2026-11-22: objects writing their own data columns and rows): each event kind present
in the course gets an (active, columns...) block in the per-stage ``ends`` data, so one compiled step serves every
course with the same kinds. The start state is data too: whoop.ipm's ``x0`` (every component fixed but tau).

Built from whoop.ocp.StageProblem's Radau form, without its whoop specifics (sticks, packs, posts, chained courses).
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, ClassVar, Protocol

import numpy as np

from trajopt_jax._jax import Array, jax, jnp
from trajopt_jax.events import T_LEG_MIN, Leg
from trajopt_jax.radau import radau_iia3
from trajopt_jax.specs import ControlSpec, PathConstraint, StateSpec


class Model(Protocol):
    """What the transcription reads from a vehicle model (wing.model's declarations)."""

    states: tuple[StateSpec, ...]
    outputs: tuple[str, ...]
    data_width: int

    @property
    def controls(self) -> tuple[ControlSpec, ...]: ...
    @property
    def constraints(self) -> tuple[PathConstraint, ...]: ...
    def params(self) -> Array: ...
    def rhs(self, s: Array, u: Array, u_rate: Array, p: Array, data: Array) -> tuple[Array, Array]: ...
    def pose(self, s: Array) -> tuple[Array, Array]: ...


def _bound_rows(value: Array, lo: float | Array | None, hi: float | Array | None) -> list[Array]:
    """The rows ``lo - value`` and ``value - hi`` (each <= 0 when held), for the bounds that are set."""
    return ([lo - value] if lo is not None else []) + ([value - hi] if hi is not None else [])


@dataclass
class Stages:
    """The stage problem for ``model`` on ``legs`` from the start state ``start`` (unscaled) and control ``start_u``."""

    model: Any
    start: np.ndarray
    start_u: np.ndarray
    legs: tuple[Leg, ...]
    segments: int = 20
    # co-designing: the model's design variables as constant states, free at the start, held within the model's
    # ``design_bounds()`` at stage 0 (as whoop.ocp.StageProblem does)
    codesign: bool = False
    # chained missions: {first stage of a later mission: (its start state, unscaled; its start controls)}
    junctions: dict = field(default_factory=dict)
    # a start pinned by constraints: these states (by name) left free at stage 0, which ``start_events`` (events judged
    # on the start state) hold; ``start`` is then only their first guess (the Earth-Mars example's departure: a free
    # launch date, the position Earth's on it, the speed within the launch vehicle's)
    start_free: tuple[str, ...] = ()
    start_events: tuple = ()
    # the states' scales for this problem, by name, in place of the model's StateSpec.ref: a mission far from the one the
    # model's scales were set for (the wing's height scale 10 m, a ceiling's climb 2.8 km: scaled heights of 280, a 6-DOF
    # solve at regularisation 1e10 with no accepted step, 2026-11-24)
    refs: dict = field(default_factory=dict)
    info: dict = field(default_factory=dict)
    interior_constraints: bool = False
    fixed_times: bool = False
    # Explicit physical design-variable scales, in params() order; empty retains the starting-value scales.
    design_refs: tuple[float, ...] = ()
    node_second_order: ClassVar[bool] = False

    def __post_init__(self) -> None:
        m = self.model
        if self.fixed_times and any(leg.min_s != leg.max_s for leg in self.legs):
            raise ValueError('fixed_times requires equal minimum/maximum duration on every leg')
        self.ns, self.nc = len(m.states), len(m.controls)
        unknown = set(self.refs) - {s.name for s in m.states}
        if unknown:
            raise ValueError(f'refs: no such states {sorted(unknown)}')
        self.ref = np.array([float(self.refs.get(s.name, s.ref)) for s in m.states])
        self.si = {s.name: i for i, s in enumerate(m.states)}
        self.ci = self.si['cost']
        p0 = np.asarray(m.params(), float)
        self.nl = len(p0) if self.codesign else 0
        self.design_var_ref = np.where(np.abs(p0) > 1.0, np.abs(p0), 1.0)  # (design variables over their start, at least 1)
        if len(self.design_refs):
            scales = np.asarray(self.design_refs, float)
            if scales.shape != p0.shape or not np.isfinite(scales).all() or np.any(scales <= 0.0):
                raise ValueError('design_refs must have one finite positive scale per model parameter')
            self.design_var_ref = scales
        self._il = slice(self.ns + self.nc, self.ns + self.nc + self.nl)
        self.nx, self.nu = self.ns + self.nc + self.nl + 1, self.nc + 1 + 3 * self.ns
        free_states = [self.si[n] for n in self.start_free]
        if len(free_states) != len(set(free_states)) or self.si['cost'] in free_states:
            raise ValueError('start_free: each state once, never the cost')
        # (the design variables when co-designing, the leg time, and the start states left free)
        self.free = np.concatenate([np.asarray(free_states, int), np.arange(self.ns + self.nc, self.nx - int(self.fixed_times))])
        # (each leg's stage count: its own, or the problem's; a short or fast-changing leg can be refined alone)
        # (each leg's stages: its mesh (fractions of its time), or its own count, or the problem's, uniform)
        meshes = [
            np.asarray(leg.mesh, float) if leg.mesh else np.full(leg.segments or self.segments, 1.0 / (leg.segments or self.segments))
            for leg in self.legs
        ]
        for p, mesh in enumerate(meshes):
            if abs(mesh.sum() - 1.0) > 1e-9 or np.any(mesh <= 0):
                raise ValueError(f'leg {p}: mesh fractions must be positive and sum to 1')
        self.frac = np.concatenate(meshes)  # (each stage's share of its leg's time)
        self.leg_S = [len(mesh) for mesh in meshes]
        self.leg_start = [0, *np.cumsum(self.leg_S).tolist()]
        self.S, self.N = self.segments, int(self.leg_start[-1])
        self.stage_leg = np.repeat(np.arange(len(self.legs)), self.leg_S)
        self.nh = 3 * self.ns + int(self.fixed_times)
        self._c, self._D = (jnp.asarray(a) for a in radau_iia3())
        self._p = jnp.asarray(m.params())
        self.kinds = list(dict.fromkeys([*(type(ev) for leg in self.legs for ev in (*leg.end, *leg.along)), *map(type, self.start_events)]))
        self._make_data()
        dyn, defects, ineq = self._dynamics(), self._defects(), self._ineq()
        self._compile(dyn, defects, ineq)
        self.info.update(stages=self.N, nx=self.nx, nu=self.nu, ng=self.ng, nh=self.nh)

    # ---------------------------------------------------------------------------------------------------------- data
    def _make_data(self) -> None:
        """masks (N, 2 + data): [d_tau mask, the leg's cost weight, the model's data]; ends (N + 1, ...): [terminal flag, the stage's leg time
        bounds (2), each event kind's (active, columns), the model's data]. Stage k's state is leg p's end when
        k = (p + 1) S; a leg's ``along`` events hold at its stages pS + 1 .. (p + 1) S (its start is the last leg's end)."""
        nd, N, L0 = self.model.data_width, self.N, self.leg_start
        self._kcol: dict[type, int] = {}
        # ends: 0 terminal, 1-2 leg time bounds, 3 the first stage (the design variables' bounds), then the junction
        # block (flag, reset state, reset controls: a chained mission's start), then the event kinds, then model data
        # (then each stage's inverse stage count, 1 / S of its leg: the stage's length is the leg time over it)
        self._ie = 4 + 1 + self.ns + self.nc
        col = self._ie + 1
        for kind in self.kinds:
            self._kcol[kind] = col
            col += 1 + kind.width
        self._dcol = col
        self._im = 3 + self.ns + self.nc + int(self.fixed_times)
        masks = np.zeros((N, self._im + 1 + nd))
        last = {L0[p + 1] - 1 for p in range(len(self.legs))}
        masks[:, 0] = [1.0 if k in last else 0.0 for k in range(N)]
        masks[:, 1] = [self.legs[self.stage_leg[k]].cost_weight for k in range(N)]
        masks[:, self._im] = self.frac
        if self.fixed_times:
            for p, leg in enumerate(self.legs):
                masks[L0[p + 1] - 1, self._im - 1] = self.legs[min(p + 1, len(self.legs) - 1)].min_s - leg.min_s
        ends = np.zeros((N + 1, col + nd))
        ends[N, 0] = 1.0
        ends[0, 3] = 1.0
        for k, (s0, u0) in self.junctions.items():  # (chained missions: the stage that starts each later one)
            block = np.concatenate([[1.0], np.asarray(s0) / self.ref, u0])
            masks[k, 2 : 3 + self.ns + self.nc] = block
            ends[k, 4 : 5 + self.ns + self.nc] = block
        for p, leg in enumerate(self.legs):
            # (the leg time's bounds at its first stage only, loose elsewhere: the time is one state held through the
            # leg, and a hold's min_s = max_s repeated at every stage made hundreds of dependent active rows, which
            # stalled the wing's recon at feasibility 0.1 on every mesh, 2026-11-23)
            ends[L0[p] : L0[p + 1] + 1, 1:3] = (T_LEG_MIN, 1e6)
            ends[L0[p], 1:3] = (leg.min_s, leg.max_s)
            ends[L0[p] : L0[p + 1], self._ie] = self.frac[L0[p] : L0[p + 1]]
            for ev in leg.end:
                self._write(ends, L0[p + 1], ev)
            for ev in leg.along:
                for k in range(L0[p] + 1, L0[p + 1] + 1):
                    self._write(ends, k, ev)
        for ev in self.start_events:  # (judged at stage 0, on the start state)
            self._write(ends, 0, ev)
        ends[N, self._ie] = self.frac[-1]
        self.masks, self.ends = masks, ends

    def _write(self, ends: np.ndarray, k: int, ev: Any) -> None:
        c = self._kcol[type(ev)]
        if ends[k, c] > 0:
            raise ValueError(f'stage {k}: two {type(ev).__name__} events (one block a kind a stage)')
        ends[k, c] = 1.0
        ends[k, c + 1 : c + 1 + ev.width] = ev.columns()

    def _stage_start(self, x: Array, row: Array, j: int) -> tuple[Array, Array]:
        """The stage's starting (scaled states, controls): the state's, or at a chained mission's junction (``row[j]``
        set) that mission's start from the data, the cost carried across."""
        ns, nc, ci = self.ns, self.nc, self.ci
        jr = row[j] > 0
        s0 = jnp.where(jr, row[j + 1 : j + 1 + ns].at[ci].set(x[ci]), x[:ns])
        return s0, jnp.where(jr, row[j + 1 + ns : j + 1 + ns + nc], x[ns : ns + nc])

    def x0(self, tau: float) -> np.ndarray:
        """The start (scaled states, start controls, [scaled design variables], the first leg's duration ``tau``)."""
        lev = np.asarray(self.model.params(), float)[: self.nl] / self.design_var_ref[: self.nl]
        if self.fixed_times:
            tau = self.legs[0].min_s
        return np.concatenate([np.asarray(self.start) / self.ref, self.start_u, lev, [tau]])

    def design(self, x: np.ndarray) -> np.ndarray:
        """The design variables a stage state carries (unscaled), or the model's when not co-designing."""
        return np.asarray(x)[self._il] * self.design_var_ref if self.nl else np.asarray(self.model.params())

    def trajectory(self, X: np.ndarray) -> dict[str, np.ndarray]:
        """A solution as plain arrays: 't' (s, each stage start and the end, restarting at 0 for each chained mission),
        'mission', 'leg' and 'stage' (each row's: the stage, its model data's row), each state by name (unscaled), each
        control by name (the stage start's; the end row repeats the last), and the design variables ('design',
        unscaled). At a junction the row there is the last mission's end (its clock running on) and a row for the next
        mission's start (from its data, at 0) follows it: ``N + 1`` rows and one more a junction."""
        X = np.asarray(X)
        dt = X[:-1, -1] * self.frac
        leg = np.concatenate([self.stage_leg, self.stage_leg[-1:]])
        states = X[:, : self.ns] * self.ref
        controls = X[:, self.ns : self.ns + self.nc]
        rows: list[tuple[float, int, int, np.ndarray, np.ndarray, int]] = []  # (t, mission, leg, states, controls, stage)
        t, mission = 0.0, 0
        for k in range(self.N + 1):
            if k in self.junctions and k < self.N:  # (the last mission's end, then the next one's start)
                rows.append((t, mission, int(leg[k - 1]), states[k], controls[k], k))
                s0, u0 = self.junctions[k]
                t, mission = 0.0, mission + 1
                rows.append((t, mission, int(leg[k]), np.asarray(s0, float), np.asarray(u0, float), k))
            else:
                rows.append((t, mission, int(leg[k]), states[k], controls[k], k))
            t += float(dt[k]) if k < self.N else 0.0
        S, C = np.array([r[3] for r in rows]), np.array([r[4] for r in rows])
        out = {'t': np.array([r[0] for r in rows]), 'mission': np.array([r[1] for r in rows]), 'leg': np.array([r[2] for r in rows])}
        out |= {'stage': np.array([r[5] for r in rows]), 'design': self.design(X[0])}
        out |= {st.name: S[:, i] for i, st in enumerate(self.model.states)}
        out |= {c.name: C[:, j] for j, c in enumerate(self.model.controls)}
        return out

    # -------------------------------------------------------------------------------------------------- the stages
    def _node(self, s: Array, u: Array, rate: Array, data: Array, x: Array | None = None, fraction: Array = 0.0) -> tuple[Array, Array]:
        """The model at unscaled ``s``; its design variables from the stage state ``x`` when co-designing."""
        p = x[self._il] * jnp.asarray(self.design_var_ref) if (self.nl and x is not None) else self._p
        if hasattr(self.model, 'node_data'):
            data = self.model.node_data(data, fraction)
        return self.model.rhs(s, u, rate, p, data)

    def _dynamics(self) -> Callable[..., Any]:
        ns, nc, il = self.ns, self.nc, self._il

        def dyn(x: Array, u: Array, m: Array) -> Array:
            """The next stage's state: the segment's last point, the knot leaving, the leg time (moved at a leg's end)."""
            return jnp.concatenate([u[nc + 1 + 2 * ns :], u[:nc], x[il], jnp.atleast_1d(x[-1] + m[0] * u[nc])])

        return dyn

    def _defects(self) -> Callable[..., Any]:
        ns, nc, im = self.ns, self.nc, self._im
        ref, c, D = jnp.asarray(self.ref), self._c, self._D
        ci = self.ci

        def defects(x: Array, u: Array, m: Array) -> Array:
            """D Y - h f(Y) / ref at the three Radau points, Y = (the stage's start, Z1..Z3), scaled."""
            s0, k0 = self._stage_start(x, m, 2)
            k1, h = u[:nc], x[-1] * m[im]
            rate = (k1 - k0) / h
            Z = u[nc + 1 :].reshape(3, ns)
            Y = jnp.concatenate([s0[None], Z])
            ctrl = (1.0 - c[:, None]) * k0[None] + c[:, None] * k1[None]
            fz = jax.vmap(lambda z, k, c: self._node(z * ref, k, rate, m[im + 1 :], x, c)[0])(Z, ctrl, self._c)
            fz = fz.at[:, ci].multiply(m[1])  # (the cost's rate times the leg's weight)
            residual = (D @ Y - h * fz / ref).ravel()
            if self.fixed_times:
                residual = jnp.concatenate([residual, jnp.atleast_1d(u[nc] - m[im - 1])])
            return residual

        return defects

    def _ineq(self) -> Callable[..., Any]:
        ns, nc, ie = self.ns, self.nc, self._ie
        ref, model = jnp.asarray(self.ref), self.model
        out_i = {n: i for i, n in enumerate(model.outputs)}
        lo = jnp.array([ct.lo for ct in model.controls])
        hi = jnp.array([ct.hi for ct in model.controls])
        rmax = jnp.array([ct.rate_max if ct.rate_max is not None else 1e6 for ct in model.controls])
        kcol, dcol = self._kcol, self._dcol
        constraints = model.constraints  # (read once, before tracing: a model's constraints are constants of the problem)
        checked = [(lim, out_i[lim.output]) for lim in constraints]
        nl = self.nl
        lev_lo = lev_hi = jnp.zeros(0)
        if nl:
            bounds = np.asarray(model.design_bounds(), float)
            lev_lo, lev_hi = jnp.asarray(bounds[:, 0] / self.design_var_ref), jnp.asarray(bounds[:, 1] / self.design_var_ref)

        def ineq(x: Array, u: Array, e: Array) -> Array:
            """g <= 0 at a stage start (the terminal stage's control rows inactive: it has no control leaving)."""
            s0, k0 = self._stage_start(x, e, 4)
            s, tau = s0 * ref, x[-1]
            k1, h, term = u[:nc], tau * e[ie], e[0] > 0
            _, out = self._node(s, k0, (k1 - k0) / h, e[dcol:], x)
            g = []
            for lim in constraints:
                v = out[out_i[lim.output]]
                rows = _bound_rows(v, lim.lo, lim.hi)
                if not getattr(lim, 'at_fixed_start', True):
                    fixed_start = (e[4] > 0) | ((e[3] > 0) & (not self.start_free))
                    rows = [jnp.where(fixed_start, -1.0, row) for row in rows]
                g += rows
            box = [*(lo - k1), *(k1 - hi), *(k1 - k0 - rmax * h), *(k0 - k1 - rmax * h)]
            duration_rows = [-jnp.ones(()), -jnp.ones(())] if self.fixed_times else [e[1] - tau, tau - e[2]]
            g += [jnp.where(term, -1.0, r) for r in box] + duration_rows
            s_end = x[:ns] * ref  # (the state arriving: at a junction, the last mission's end, which its end events judge)
            pos, vel = model.pose(s_end)
            for kind, col in kcol.items():
                on = e[col] > 0
                g += [jnp.where(on, r, -1.0) for r in kind.rows(s_end, pos, vel, e[col + 1 : col + 1 + kind.width])]
            if nl:  # (the design variables' bounds, at the first stage only: repeated, active rows would be dependent)
                lev = x[self._il]
                g += [jnp.where(e[3] > 0, r, -1.0) for r in [*(lev_lo - lev), *(lev - lev_hi)]]
                # (the model's design constraints on the design variables alone, e.g. a wing-loading cap: at stage 0)
                for val, lo_c, hi_c in model.design_constraints(lev * jnp.asarray(self.design_var_ref)):
                    g += [jnp.where(e[3] > 0, r, -1.0) for r in _bound_rows(val, lo_c, hi_c)]
            if self.interior_constraints:
                g += self._interior_rows(x, u, e, (s0, k0), (k1, h, term), checked)
            return jnp.stack(g)

        return ineq

    def _interior_rows(
        self, x: Array, u: Array, e: Array, start: tuple[Array, Array], step: tuple[Array, Array, Array], checked: list[tuple[Any, int]]
    ) -> list[Array]:
        """The path constraints at the stage's three collocation points (inactive on the terminal stage, whose dummy
        control row has no collocation states)."""
        (s0, k0), (k1, h, term) = start, step
        ns, nc, ref = self.ns, self.nc, jnp.asarray(self.ref)
        Z = jnp.where(term, jnp.broadcast_to(s0, (3, ns)), u[nc + 1 :].reshape(3, ns)) * ref
        ctrl = k0 + self._c[:, None] * (k1 - k0)
        _, inside = jax.vmap(lambda z, k, c: self._node(z, k, (k1 - k0) / h, e[self._dcol :], x, c))(Z, ctrl, self._c)
        rows: list[Array] = []
        for lim, col in checked:
            for row in _bound_rows(inside[:, col], lim.lo, lim.hi):
                rows.extend(jnp.where(term, -1.0, row))
        return rows

    # ------------------------------------------------------------------------------------------------- compiled
    def _compile(self, dyn: Callable[..., Any], defects: Callable[..., Any], ineq: Callable[..., Any]) -> None:
        """The raw forms whoop.ipm compiles (dyn, ineq, defects and the exact stage Hessians) and the vmapped,
        jitted evaluations with Jacobians for ``evaluate``."""
        nx = self.nx

        def lagrangian(z: Array, m: Array, e: Array, lam: Array, nu: Array) -> Array:
            return -lam @ dyn(z[:nx], z[nx:], m) + nu @ ineq(z[:nx], z[nx:], e)

        def hessian(x: Array, u: Array, m: Array, e: Array, lam: Array, nu: Array) -> Array:
            # (forward over reverse, jax.hessian: n gradient passes where forward over forward took n^2 directions; the
            # rocket's 70-variable stages 0.64 s against 12.0 s, equal to 1.5e-16, 2026-11-29. Reverse mode makes inf x 0
            # a NaN where forward mode may not: a model guards a square root or arcsin at its singular point)
            return jax.hessian(lagrangian)(jnp.concatenate([x, u]), m, e, lam, nu)

        def hessian_eq(x: Array, u: Array, m: Array, e: Array, lam: Array, nu: Array, nuh: Array) -> Array:
            def f(z: Array) -> Array:
                return lagrangian(z, m, e, lam, nu) + nuh @ defects(z[:nx], z[nx:], m)

            return jax.hessian(f)(jnp.concatenate([x, u]))

        self.raw: dict[str, Callable[..., Any]] = dict(dyn=dyn, ineq=ineq, defects=defects, hessian=hessian, hessian_eq=hessian_eq)

        def with_jac(fn: Callable[..., Any]) -> Callable[..., Any]:
            return jax.jit(jax.vmap(lambda a, b, c: (fn(a, b, c), jax.jacfwd(fn, argnums=(0, 1))(a, b, c))))

        self._f, self._g, self._h = (jax.jit(jax.vmap(fn)) for fn in (dyn, ineq, defects))
        self._fj, self._gj, self._hj = (with_jac(fn) for fn in (dyn, ineq, defects))
        self.ng = int(
            jax.eval_shape(
                ineq,
                jax.ShapeDtypeStruct((nx,), jnp.float64),
                jax.ShapeDtypeStruct((self.nu,), jnp.float64),
                jax.ShapeDtypeStruct(self.ends[0].shape, self.ends.dtype),
            ).shape[0]
        )

    def evaluate(self, X: np.ndarray, U: np.ndarray, jac: bool, data: tuple | None = None) -> dict:
        """Dynamics defects c, inequalities g (stages 0..N, the last with zero controls), stage equalities h and, with
        ``jac``, their Jacobians, as whoop.ocp.StageProblem.evaluate."""
        N = self.N
        masks, ends = (self.masks, self.ends) if data is None else data
        Uz = np.vstack([U, np.zeros((1, self.nu))])
        args_f, args_g = (jnp.asarray(X[:-1]), jnp.asarray(U), jnp.asarray(masks)), (jnp.asarray(X), jnp.asarray(Uz), jnp.asarray(ends))
        out: dict[str, Any] = {}
        if jac:
            F, (A, B) = self._fj(*args_f)
            G, (Gx, Gu) = self._gj(*args_g)
            H, (Hx, Hu) = self._hj(*args_f)
            out |= dict(A=np.asarray(A), B=np.asarray(B), Gx=np.asarray(Gx), Gu=np.asarray(Gu)[:N], Hx=np.asarray(Hx), Hu=np.asarray(Hu))
        else:
            F, G, H = self._f(*args_f), self._g(*args_g), self._h(*args_f)
        out |= dict(c=X[1:] - np.asarray(F), g=np.asarray(G), h=np.asarray(H))
        out['obj'] = float(X[-1, self.ci] * self.ref[self.ci] / 10.0)
        return out

    # ------------------------------------------------------------------------------------------------- the seed
    def path_seed(self, speed: float) -> tuple[np.ndarray, np.ndarray]:
        """(X, U) along each leg's seed path (``Leg.seed_path``: straight at its end event, or circling its hold) at
        constant ``speed``, the controls held at the start's: the model's ``state_from`` maps each point's position and
        velocity to a state, the model's ``angles`` unwrapped so turns do not jump by 2 pi."""
        nc, ref, L0 = self.nc, self.ref, self.leg_start
        a, paths, mission_start = np.asarray(self.start[:3], float), [], np.asarray(self.start, float)
        for i, leg in enumerate(self.legs):
            if L0[i] in self.junctions:  # (a chained mission: its seed starts at its own start)
                mission_start = np.asarray(self.junctions[L0[i]][0], float)
                a = mission_start[:3].copy()
            b, tau, at = leg.seed_path(a, speed, mission_start)
            paths.append((tau, at))
            a = b
        taus = [tau for tau, _ in paths]
        integ = [self.si[n] for n in getattr(self.model, 'seed_integrated', ('cost',))]
        ang = [self.si[n] for n in getattr(self.model, 'angles', ())]
        rate = jax.jit(lambda s: self._node(s, jnp.asarray(self.start_u), jnp.zeros(nc), jnp.zeros(self.model.data_width))[0])
        prev, t_prev = None, 0.0

        def state(p: int, w: float) -> np.ndarray:
            """The seed's state at fraction ``w`` of leg ``p``: the path's kinematics, the integrated states advanced
            from the previous node by its rates (explicit Euler through the nodes, in time order)."""
            nonlocal prev, t_prev
            if w == 0.0 and L0[p] in self.junctions and prev is not None:  # (the junction: the next mission's start)
                cost = prev[self.ci]
                prev = np.asarray(self.junctions[L0[p]][0], float).copy()
                prev[self.ci] = cost
            pos, vel = paths[p][1](w)
            t = float(sum(taus[:p])) + w * taus[p]
            st = self.model.state_from(pos, vel, np.array(self.start, float) if prev is None else prev)
            if prev is not None:
                st[ang] -= 2 * math.pi * np.round((st[ang] - prev[ang]) / (2 * math.pi))  # (only the angles: positions jump)
                # (sub-stepped at 0.2 s at most: the pack's polarisation relaxes in ~2 s, and nodes of a long leg are tens
                # of seconds apart, where one explicit step diverged, 2026-11-22)
                n_sub = max(1, int(math.ceil((t - t_prev) / 0.2)))
                cur = prev.copy()
                for _ in range(n_sub):
                    cur[integ] = cur[integ] + (t - t_prev) / n_sub * np.asarray(rate(jnp.asarray(cur)))[integ]
                st[integ] = cur[integ]
            prev, t_prev = st, t
            return st / ref

        return self.seed(taus, lambda p, w: state(p, w) * ref)

    def seed(
        self, taus: list[float], state_at: Callable[[int, float], np.ndarray], control_at: Callable[[int, float], np.ndarray] | None = None
    ) -> tuple[np.ndarray, np.ndarray]:
        """(X, U) from any trajectory: ``taus`` each leg's duration, ``state_at(leg, w)`` the state (unscaled) at
        fraction ``w`` of that leg, ``control_at(leg, w)`` the controls (None: the start's), called in time order. A
        simulated flight of the model makes a seed its dynamics agree with (a constant-speed path from a hover start
        put the speed at the pinned start and the solve never left feasibility 20, the rocket quad, 2026-11-27)."""
        ns, nc, ref, L0 = self.ns, self.nc, self.ref, self.leg_start
        c = np.concatenate([[0.0], np.asarray(self._c)])
        X, U = np.zeros((self.N + 1, self.nx)), np.zeros((self.N, self.nu))
        lev0 = self.x0(0.0)[self._il]
        for k in range(self.N):
            p = int(self.stage_leg[k])
            j, S = k - L0[p], self.leg_S[p]
            w0, fk = float(self.frac[L0[p] : k].sum()), float(self.frac[k])
            Y = [np.asarray(state_at(p, w0 + ck * fk), float) / ref for ck in c]
            u = np.asarray(control_at(p, w0), float) if control_at is not None else np.asarray(self.start_u, float)
            u_next = np.asarray(control_at(p, w0 + fk), float) if control_at is not None else np.asarray(self.start_u, float)
            last = j == S - 1
            nxt = taus[min(p + 1, len(taus) - 1)]
            # (at a junction the stage's state is the last mission's end, its start reset from the data)
            y0 = U[k - 1][nc + 1 + 2 * ns :] if k in self.junctions else Y[0]
            X[k] = np.concatenate([y0, u, lev0, [taus[p]]])
            U[k] = np.concatenate([u_next, [nxt - taus[p] if last else 0.0], *Y[1:]])
        u_end = np.asarray(control_at(len(taus) - 1, 1.0), float) if control_at is not None else np.asarray(self.start_u, float)
        X[self.N] = np.concatenate([U[-1][nc + 1 + 2 * ns :], u_end, lev0, [taus[-1]]])
        X[0, :ns] = np.asarray(self.start) / ref
        return X, U


def feasibility(prob: Stages, X: np.ndarray, U: np.ndarray, tol: float = 1e-6) -> dict:
    """Audit primal feasibility independently of a solver's convergence flag.

    All physical path constraints are checked at the Radau points, even when
    ``interior_constraints`` was not requested during optimization.
    """
    ev = prob.evaluate(X, U, False)
    fixed = np.setdiff1d(np.arange(prob.nx), prob.free)
    initial = (X[0] - prob.x0(float(X[0, -1])))[fixed]
    nc, ns = prob.nc, prob.ns
    out_i = {name: i for i, name in enumerate(prob.model.outputs)}

    def inside(x: Array, u: Array, m: Array) -> Array:
        _, k0 = prob._stage_start(x, m, 2)
        h = x[-1] * m[prob._im]
        states = u[nc + 1 :].reshape(3, ns) * jnp.asarray(prob.ref)
        controls = k0 + prob._c[:, None] * (u[:nc] - k0)
        _, outputs = jax.vmap(lambda s, k, c: prob._node(s, k, (u[:nc] - k0) / h, m[prob._im + 1 :], x, c))(states, controls, prob._c)
        rows = []
        for bound in prob.model.constraints:
            values = outputs[:, out_i[bound.output]]
            rows += ([bound.lo - values] if bound.lo is not None else []) + ([values - bound.hi] if bound.hi is not None else [])
        return jnp.concatenate(rows) if rows else jnp.zeros(0)

    interior = np.asarray(jax.jit(jax.vmap(inside))(jnp.asarray(X[:-1]), jnp.asarray(U), jnp.asarray(prob.masks)))
    arrays = dict(initial=initial, dynamics=ev['c'], collocation=ev['h'], inequality=ev['g'], interior=interior)
    omitted = tuple(c for c in prob.model.constraints if not getattr(c, 'at_fixed_start', True))
    if omitted:

        def starts(x: Array, u: Array, e: Array) -> Array:
            s, control = prob._stage_start(x, e, 4)
            _, outputs = prob._node(s * jnp.asarray(prob.ref), control, jnp.zeros(prob.nc), e[prob._dcol :], x)
            rows = []
            for bound in omitted:
                v = outputs[out_i[bound.output]]
                rows += ([bound.lo - v] if bound.lo is not None else []) + ([v - bound.hi] if bound.hi is not None else [])
            active = (e[4] > 0) | ((e[3] > 0) & (not prob.start_free))
            return jnp.where(active, jnp.asarray(rows), -1.0)

        Uz = np.vstack([U, np.zeros((1, prob.nu))])
        arrays['fixed_start'] = np.maximum(np.asarray(jax.jit(jax.vmap(starts))(jnp.asarray(X), jnp.asarray(Uz), jnp.asarray(prob.ends))), 0)
    finite = all(np.isfinite(a).all() for a in (*arrays.values(), X, U, np.asarray(ev['obj'])))
    violations = {k: float(np.max(np.maximum(a, 0) if k in ('inequality', 'interior') else np.abs(a), initial=0)) for k, a in arrays.items()}
    return dict(finite=bool(finite), feasible=bool(finite and max(violations.values()) <= tol), tolerance=tol, **violations)


@dataclass(frozen=True)
class Mission:
    """One mission of a chained problem: its start state (unscaled) and controls, its legs, its weight in the
    objective (0: a constraint mission, flown only to be feasible)."""

    start: np.ndarray
    start_u: np.ndarray
    legs: tuple[Leg, ...]
    weight: float = 1.0


def chained(model: Any, missions: list[Mission], segments: int = 20, codesign: bool = False) -> Stages:
    """Every mission in one stage problem (one design across them when co-designing): the legs in sequence, each later
    mission's first stage a junction that resets the state to its start (the cost carried), each leg's cost weight
    times its mission's (whoop.ocp.StageProblem.chained's form)."""
    import dataclasses

    legs, junctions, n_stage = [], {}, 0
    for i, mis in enumerate(missions):
        if i:
            junctions[n_stage] = (np.asarray(mis.start, float), np.asarray(mis.start_u, float))
        legs += [dataclasses.replace(leg, cost_weight=leg.cost_weight * mis.weight) for leg in mis.legs]
        n_stage += sum(len(leg.mesh) if leg.mesh else (leg.segments or segments) for leg in mis.legs)
    first = missions[0]
    return Stages(model, first.start, first.start_u, tuple(legs), segments=segments, codesign=codesign, junctions=junctions)
