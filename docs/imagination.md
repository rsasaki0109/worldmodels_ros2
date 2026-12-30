# Imagination and planning

## Counterfactual imagination & planning (learning-free)

![counterfactual driving imagination on real public data](counterfactual.gif)

<sub>**"What if I steer left / straight / right?"** From a single current frame, an
episodic World Model imagines a *different future for each action* — on real
public **L2D** driving video, with **zero dynamics training**. A frozen I-JEPA
encoder + an action-conditioned **retrieval dynamics** (k-NN over real
`(latent, steering) → next_latent` transitions) is rolled out under each
counterfactual steering; imagined latents are decoded to real frames by nearest
neighbour. The branches genuinely diverge by action (L–R latent distance 0.65).</sub>

The encoder gives latents; `world_model_py.planning` adds the two pieces that
turn that into goal-reaching behaviour **without training a dynamics model**:

- **`RetrievalDynamics`** — non-parametric latent dynamics from a memory of real
  `(latent, action, next_latent)` transitions (k-NN regression). The retrieval
  analogue of DINO-WM / PLDM; runs on a CPU.
- **`plan_to_goal`** — CEM / random-shooting planner that rolls action sequences
  through the dynamics to reach a **goal latent** (visual foresight to an image goal).
- **`decode_trajectory`** — nearest-neighbour decode of imagined latents back to
  real frames (JEPA has no pixel decoder), making the imagination watchable.

Pure numpy, ROS-free and torch-free; unit-tested on CI with a toy linear system.

**Validated on real public data** (reproducible scripts, GPU optional):

| script | claim under test | result |
|---|---|---|
| `test/validate_real_counterfactual.py` | the action changes the imagined future | L/S/R branches diverge, **L–R 0.65** |
| `test/validate_real_planning.py` | plan reaches an image goal (LeRobot SO-101) | reconstructs the real trajectory, **corr 0.97**, beats no-op/random |
| `test/validate_real_foresight.py` | roll the road ahead from one frame (L2D) | trajectory traced, idx-vs-time **corr 1.00** |

**Plan to an image goal from ROS 2** — the same planner behind a service, so a
Nav2-style consumer can ask the World Model to reach a goal image:

```bash
# build an experience.npz (latents, actions, next_latents) from any rosbag /
# dataset — the validate_real_* scripts show how — then:
ros2 run world_model_py planning_node --ros-args \
    -p adapter:=ijepa -p memory_path:=experience.npz
# call it: current + goal image -> a planned action sequence
ros2 service call /world_model_planning/plan_to_goal \
    world_model_msgs/srv/PlanToGoal "{...}"
#   -> planned_action (ActionCondition) · final_cost · start_cost · success

# counterfactual: imagine one future per steering option (the demo at the top, as a service)
ros2 service call /world_model_planning/imagine_futures \
    world_model_msgs/srv/ImagineFutures "{steering_options: [-0.7, 0.0, 0.7], horizon: 12}"
#   -> branches[] (imagined FutureState per option) · divergence[] · success
```

The node (`world_model_py/planning_node.py`) is a thin ROS wrapper; the planner
stays ROS-free. Both services are covered by in-process tests.

Honest scope: retrieval decodes imagined latents to *real remembered frames* (no
pixel synthesis), so this shows **action-conditioned imagination from experience**,
not pixel-accurate generation. Grounded in latent-planning world-model research:
[DINO-WM](https://arxiv.org/abs/2411.04983),
[V-JEPA 2-AC](https://arxiv.org/abs/2506.09985),
[PLDM](https://arxiv.org/abs/2502.14819),
[Navigation World Models](https://arxiv.org/abs/2412.03572).

## Drive inside the world model (learned dynamics)

![driving inside the world model: steer left / straight / right through a learned latent dynamics on real public data](drive.gif)

<sub>**Steer through the model.** The retrieval dynamics above is perfect for a
one-shot *what-if* but it is not a smooth simulator — a constant action collapses
onto a remembered fixed point, so you can't keep *driving*. A small **learned**
action-conditioned latent dynamics head (PCA → tiny MLP, trained on the same real
**L2D** transitions) fixes that: a constant action keeps moving, and steering
genuinely bends the imagined route. Trained on a GPU, but the saved world is
**pure numpy** — playing it back (and the planner, and the ROS node) needs no
torch.</sub>

`world_model_py.dynamics.MLPDynamics` is a drop-in for the same `step()` interface
the planner and counterfactual demo already use — the rest of the stack is
unchanged (the planner was always dynamics-agnostic). Why a *learned* head earns
its keep over learning-free retrieval, measured on the same memory:

| dynamics | one-step latent error (cos, ↓) | constant action | steering response (L–R, ↑) | playable? |
|---|---|---|---|---|
| `RetrievalDynamics` (learning-free) | 0.010 | collapses to a fixed point | 0.68 (via episode jumps) | no — not smooth |
| `LinearDynamics` (ridge, numpy) | **0.008** | keeps moving | 0.02 (ignores steering) | no — no control |
| **`MLPDynamics`** (PCA + MLP) | 0.010 | keeps moving | **0.43** | **yes** |

So the learned MLP head is the only one that *both* keeps moving under a held
action *and* responds to steering — i.e. the only one you can actually drive. A
constant-action retrieval rollout can't move (no real forward dynamics), and a
linear head moves but can't see steering (its effect on the latent is nonlinear).

```bash
# build a playable world from real public driving video (downloads L2D, encodes
# with I-JEPA, trains the head on a GPU, writes a self-contained docs/drive_world.npz):
WM_DEVICE=cuda python3 world_model_py/test/build_drive_world.py

# drive it with the keyboard (left/right steer, up = straight, q = quit) ...
python3 world_model_py/test/play_drive.py
# ... or record a scripted session to docs/drive.gif (no display needed):
python3 world_model_py/test/play_drive.py --record "S,S,L,L,L,S,R,R,R,S"
```

`LinearDynamics` (closed-form) and the numpy inference path are unit-tested on
GPU-free CI; the torch trainer is exercised end-to-end on a toy rotation world.

Honest scope: by default, imagined latents are decoded to *real remembered
frames* (nearest neighbour — JEPA has no pixel decoder), so this is
action-conditioned imagination over a learned latent dynamics. To actually
*generate* the frames instead of retrieving them, attach the learned decoder
([below](#generative-decoder-generate-the-future-dont-retrieve-it)).

## Generative decoder (generate the future, don't retrieve it)

![retrieved vs generated: the same imagined drive, decoded by nearest-neighbour retrieval and by a learned latent->pixel decoder](generated_drive.gif)

<sub>**Left: retrieved. Right: generated.** Nearest-neighbour decode can only ever
show frames that *happened*; a small learned **latent → pixel** decoder (conv net,
trained on the experience frames) *synthesises* the frame for an imagined latent —
including latents that fall *between* remembered states. Same learned-dynamics
ride, rendered both ways.</sub>

![real vs decoded reconstructions, and a latent interpolation generating frames that were never observed](decoder.png)

<sub>Top: real vs decoded (reconstruction **PSNR ≈ 31 dB** on the public L2D
frames). Bottom: a straight-line interpolation in latent space — the decoder
generates plausible in-between frames that are in **no** memory.</sub>

`world_model_py.decoder.LatentDecoder` trains on `(latent, frame)` pairs and
plugs into `DriveSim` (or any imagined trajectory) so `frame()` *generates*
instead of retrieves. Unlike the numpy dynamics head, the decoder is a conv net,
so it needs torch — it is an **optional** component (lazy-imported, like the JEPA
adapters); retrieval decode stays the torch-free default.

```bash
# train the decoder on a built world and render the comparison above:
WM_DEVICE=cuda python3 world_model_py/test/validate_generative_decode.py
#   -> docs/drive_decoder.pt (the decoder), docs/decoder.png, docs/generated_drive.gif

# then drive with generated frames instead of retrieved ones:
python3 world_model_py/test/play_drive.py --generative
```

Honest scope: reconstruction quality is bounded by the small public dataset
(~750 frames), so generated frames are softer than the real ones and latent
interpolations blur — this is reconstruction-grade neural rendering, a step
toward but not yet [DIAMOND](https://arxiv.org/abs/2405.12399) /
[Oasis](https://oasis-model.github.io/)-quality generation. The same interface
takes a stronger decoder or a V-JEPA 2-AC head when you have more data.
