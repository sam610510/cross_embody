# Package design (branch `package`, from `snapshot-1229`)

Goal: one model, wrapped as environment-independent modules, so the same code runs our MuJoCo tasks, LIBERO and the
real UR5e. Old scripts stay untouched until the new path reproduces their results episode by episode.

## 1. What the code does today (snapshot-1229)

| Step | Where | Notes |
|---|---|---|
| Image encoder | `vision/vision_encoder.py` (`ObjectEncoder`) | per-object heatmap + vis + yaw heads |
| 2D -> 3D | `vision/triangulate.py` | rays, plane constraint, prior |
| Per-step perception (permanence, vis gate, plane choice, in-hand prior, yaw fusion) | **duplicated** in `eval_pp_vision.py` (~l.470), `eval_drawer.py` `observe()` (l.700-779), `render_encode_2cam.py` `tri()` (l.174) | three copies of the same logic -> train / test mismatch risk |
| Object tokens | `vision_core.xyz_tokens` + extra (yaw) | |
| Core | `vision_core.DecisionCoreVision` (`space=tcp`, `objs=[...]`, `head=mse/flow`, `posture_head`) | flow head and posture head already exist |
| Chunk execution | `model_chunk.ChunkRunner` (temporal ensemble) | |
| Control | `generic_control.GenericControl` + `BoxScene` | already clean, URDF/FK only |
| Arm I/O (sim) | `arm_io.SimArm` | real arm: `real_grasp.py` on neaf-3090, **not in git** |
| Episode loop, start pose, scene setup, metrics, DAgger, video | inside each `eval_*.py` (1100+ lines each) | |

### Task knowledge found inside perception (must be declared, later removed)
`eval_drawer.observe()` and `render_encode_2cam.tri()` contain per-object rules:
- cube: plane = table top + half size, or the drawer floor if the ray lands inside the (estimated) drawer;
  in-hand prior when the gripper is closed and the last cube estimate is < 4 cm from the TCP
- tape: plane = table top
- handle: plane = handle height from the cabinet model; drawer opening estimated from the handle
These are task-specific priors in the perception step. For the paper they must be stated; for LIBERO they cannot
exist (class-agnostic objects). Plan: move them into one declared `ScenePrior` per task (step 1), measure what they
are worth (ablation: free 2-view triangulation), then drop them with the class-agnostic perception.

## 2. Modules

```
ce/                                   new package (old folders unchanged, imported by it)
  perception.py   Perception: images + cameras + arm state -> ObjectSet
  core.py         Policy: history buffer + ObjectSet + TCP -> Plan (TCP chunk, gripper, posture, sigma)
  control.py      Controller: Plan step + q -> q_cmd   (GenericControl + shaper + velocity box)
  arm.py          Arm interface (SimArm adapter now, real UR5e later)
  envs/           Env adapters: own MuJoCo tasks (pp, drawer), LIBERO, real
  frame.py        unified frame format (training data and runtime)
  episode.py      one loop for every env: observe -> perceive -> policy -> control -> step -> metrics
  configs/        task specs (objects, scene prior, success), arm list from configs/robots.yaml
```

### Interfaces
```python
@dataclass
class Camera:      K: (3,3); pos: (3,); xmat: (3,3); name: str
@dataclass
class Obs:         images: list[np.ndarray]; cams: list[Camera]; q: np.ndarray; tcp9: np.ndarray  # pos + rot6d
                   finger: float          # Franka-equivalent opening
@dataclass
class ObjectSet:   xyz: (N,3); vis: (N,); extra: (N,E)   # extra = yaw (cos4psi, sin4psi, ok) ...
                   names: list[str] | None              # None for class-agnostic objects (later)
@dataclass
class Plan:        tcp9: (K,9); grip_p: (K,); kv: (K,6) | None; sigma: (K,2) | None

class Perception:  reset(); __call__(obs, closed) -> ObjectSet          # owns permanence, vis gate, prior
class Policy:      reset(obs, objs); __call__(obs, objs) -> Plan        # owns T-history and ChunkRunner
class Controller:  reset(q0, plan0); __call__(q, plan_step) -> q_cmd    # GenericControl, posture mode none/start/head
class Env:         reset(ep) -> Obs; step(q_cmd, closed) -> Obs; done() -> bool; metrics() -> dict
```
The same `Perception` object is used to make the training tokens (replaying episodes) and at evaluation, so the
core always sees tokens from one code path.

### Unified frame format (one row per control step)
| field | shape | note |
|---|---|---|
| `ep`, `t` | int | |
| `images` | per camera, JPEG bytes | only for perception training / re-encoding |
| `cams` | per camera K, pos, xmat | calibrated |
| `q` | dof | the arm that recorded it (Panda in LIBERO, FR3 here) |
| `tcp9` | 9 | position + rot6d, base frame |
| `finger` | 1 | Franka-equivalent |
| `closed` | 1 | gripper command |
| `kv` | 6 | v_SE, v_SW (posture labels, from FK of `q`) |
| `task_id` | int | multi-task core |
| `objects_true` | N x (3+4) | simulator truth: labels / diagnostics only, never a core input |
Tokens are a derived cache (`tokens/`, from `Perception`), not part of the frame.

## 3. Order
1. `ce/` modules as thin wrappers over the existing code (no behaviour change); perception logic moved to ONE
   function with the task priors in a `ScenePrior`.
2. `ce/eval.py --task pp|drawer` through `episode.py`.
3. Regression on the server (`scripts/regress_package.sh`): old vs new eval, same checkpoints, seed 1, 50 episodes,
   all three arms. Pass = identical per-episode outcomes (or differences explained by RNG order only).
4. Unified frame writer for our datasets; then the LIBERO adapter (replay states, render two calibrated cameras,
   Panda FK labels).

## 4. Open decisions
- Keep the ScenePrior (plane constraints, in-hand prior) as the default for our tasks until the class-agnostic
  perception exists? (needed to reproduce 98.7 / 98.7 / 93.3 %)
- Retire `--anchor_mode` and `--replay` paths in the new runner? (anchor blend is off by decision 2026-11-26)
- Control-layer table -> base plane z >= 0: done in the new Controller (switch `--scene base_plane|table`) and checked
  in the same regression.
