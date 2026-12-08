# trajopt-jax

Trajectory optimisation written entirely in JAX, built to run on a GPU.

```bash
pip install git+https://github.com/thearn/trajopt-jax
```

Examples, each with a notebook that states the problem's equations:

| Example | What it shows | Notebook |
|---|---|---|
| [`brachistochrone.py`](examples/brachistochrone.py) | a model, one leg to a point, mesh refinement; against the exact cycloid | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/thearn/trajopt-jax/blob/main/examples/brachistochrone.ipynb) |
| [`rendezvous.py`](examples/rendezvous.py) | a low-thrust planet-to-planet rendezvous with the departure date solved for (a start pinned by constraints), least propellant by homotopy; against the Hohmann transfer | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/thearn/trajopt-jax/blob/main/examples/rendezvous.ipynb) |

`pip install "trajopt-jax[examples] @ git+https://github.com/thearn/trajopt-jax"` adds what the notebooks plot with;
`[gpu]` the CUDA build of JAX.

## Key features

- **All JAX.** Your model's dynamics are a JAX function; derivatives (Jacobians and exact Hessians) come from JAX,
  so there are no hand-written partials and no finite differences.
- **GPU native, with its own solver.** A primal-dual interior-point method whose linear algebra is a Riccati
  recursion; the whole iteration compiles to one XLA program. The recursion is sequential by default; a parallel-in-time
  form (`parallel=True`) is available, checked by its own residual, for problems where it holds its accuracy.
- **Radau collocation for vehicle models.** Multi-leg problems with free leg durations, controls linear across
  stages with box and rate limits, path constraints on any model output.
- **Missions as events.** Legs end at gates, points, boxes or state caps and can hold constraints along their
  length (an orbit); several missions can be chained into one problem sharing a design.
- **Co-design.** Design variables carried as states, so the trajectory and the vehicle are optimised together.
- **Mesh refinement.** Passes that split the stages where the solution needs resolution.
- **Checked** against closed-form optima (double integrator, brachistochrone) and IPOPT on the same problems.

`Stages(..., interior_constraints=True)` additionally enforces the model's path
constraints at all three Radau points, not only stage boundaries. The default
remains unchanged. `trajopt_jax.stages.feasibility(prob, X, U)` independently
audits fixed initial values, state/design continuity, collocation defects, finite
values and physical path constraints at boundaries and interior points, regardless
of the solver's termination flag. Dense forward replay and mesh refinement are
still needed to detect violations between those points.

`ipm.solve` returns the iterate whose residuals passed its convergence test, not
the subsequent unevaluated step. This applies to both strict and acceptable
termination; `result.status` distinguishes them. Independent primal audits
remain necessary.

For an identical NLP, `ipm.solve(..., resume=result.state)` preserves the native
slacks, barrier, filter and regularization. Supply that checkpoint's `X` and `U`;
fixed starts and problem data must match. Host stopping counters restart
conservatively. This differs from `warm=result.state`, which initializes a
neighbouring problem from the multipliers but reconstructs slacks and resets the
filter. External IPOPT checkpoints cannot be treated as native IPM state.

The optional IPOPT reference supports `compact_jacobian=True`: it checks every
full derivative vector and restarts with an expanded pattern if an omitted entry
becomes nonzero. Its optional `max_wall_s` shares a budget across preparation and
restarts, but cannot interrupt a factorization mid-step; use an external timeout
for a hard deadline. Returned checkpoints identify reconstructed slacks and any
unavailable duals. Neither a saved checkpoint nor compact sparsity certifies KKT.

## Solving

The default way to solve and co-design, the checks before a result is trusted, and what to try when a solve does
not converge: [docs/SOLVING.md](docs/SOLVING.md).

## FAQ

**Why use this over OpenMDAO/Dymos?** You probably shouldn't. This is an experimental repository aimed at hobby
problems (small drones and similar). Dymos is far more mature, general and validated.

**Does it include the MPCC pilot models?** No. Model-predictive contouring control (iLQR in a receding horizon)
solves a different problem, flying a path in closed loop like a pilot; it will live in a separate control library.
