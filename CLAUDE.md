# CLAUDE.md

## Commands

```bash
uv sync --extra test    # install
uv run pytest           # test
```

## Rules

- Use uv, never pip
- Ring project is at ~/Development/ring/ (separate repo, used for comparison only)
- Never mention Claude in git commits (no Co-Authored-By, no references to AI tooling)
- When fixing a bug, always validate the hypothesis with a minimal script before applying the fix

## Joint control design decisions

Benchmarked in `scripts/bench_ball_joint.py` and `scripts/bench_2dof_joint.py`.

- **Hinge/slide joints**: Use MuJoCo position actuators (defined in MJCF). Fastest — zero Python overhead per timestep.
- **Ball joints (3-DOF rotation)**: Use `qpos_spring` mutation with `deepcopy(MjModel)`. MuJoCo handles quaternion PD internally in C. The deepcopy cost is negligible (amortized over 10k+ `mj_step` calls). Do NOT use `qfrc_applied` — it's 3x slower due to per-timestep Python overhead.
- **Free joints**: Use `qfrc_applied` + `mju_subQuat`. This is slower than `qpos_spring` but necessary because free joints need separate rotation/translation gains and `translation="physics"` mode requires zeroing position gains independently.
- **2-DOF rotation joints**: Prefer 2 compound hinges over a ball joint — no quaternion math, no model copy, no gimbal lock risk (only a 3-axis problem), simpler trajectory generation.
- **Gain tuning**: Has zero speed impact. Use joint-level `damping` (not actuator `kv`) for compound hinges to avoid instability. Actuator `kv` with compound hinges on a single body causes divergence.
