# modelwright-robotics

Robot learning for Modelwright, as a plugin (D27). It builds on the platform's `environment` and `stage` plugin kinds
and needs nothing beyond the backend's own packages (numpy, torch, Pillow, pyarrow, av).

- **The block pusher** (`envs/pusher.py`): a two-joint arm seen from above pushes the block an instruction names (red
  or blue) onto a green circle. Two cameras (`top`, `wrist`); options for what evaluation varies: object spread,
  light, and new phrasings of the instruction. A scripted arm solves it. It is a core environment, so the rl plugin's
  stages train on it too.
- **Demonstrations** (`core/engines/datasets/demonstrations.py`): the dataset format the learning stages read, recorded or imported alike:
  `demonstrations.json` and one `episodes/episode_NNNNNN.npz` per episode (state, action, reward, one picture array
  per camera).
- **The "Record demonstrations" stage** (`record.py`): a scripted or random robot, every step kept with its pictures
  and instruction.
- **The "Import LeRobot dataset" stage** (`lerobot.py`): a LeRobot dataset folder (formats 2.0, 2.1 and 3.0; pictures
  as videos or in the Parquet files) as demonstrations. It reads only folders steps may read and makes no network
  calls.

- **The "Learn from demonstrations" stage** (`imitate.py`, networks in `networks.py`, saved by `robot_policy.py`):
  behaviour cloning, ACT (chunks of actions from a transformer over picture tokens; no CVAE), Diffusion Policy (DDPM
  training, DDIM sampling), flow matching and a small VLA (picture patches, the instruction's words in order and the
  state as tokens of one transformer), all our own PyTorch code. The result is a `robot_policy`:
  `config.json` and `weights.safetensors`.
- **The "Fine-tune SmolVLA" stage** (`finetune.py`, the model in `smolvla.py`): SmolVLA in our own PyTorch code. It
  loads the published weights (`lerobot/smolvla_base`, Apache 2.0) without the `lerobot` package and gives the same
  numbers as the original code. The half that sees and reads is kept as published, the half that acts is trained. The
  result is a `robot_policy` too, with the model's sizes and tokenizer beside the weights (about 1 GB).
- **The "Learn world model" stage** (`imagine.py`, the model in `world_model.py`): from one look, a recurrent model
  imagines the state, the reward and the pictures its actions lead to. To act it searches for departures from a copy
  of the demonstrations ("habit") that it expects to pay (the cross-entropy method), no larger than those it has seen.
  The result is a `robot_policy` too. It learns from the actions the robot carried out, which noisy demonstrations
  now keep (`carried_out`) beside the ones shown.
- **The "Evaluate robot policy" stage** (`evaluate.py`): success rate and steps in simulation under the conditions
  seen, positions, lighting and phrasings, from unseen seeds.

- **Content** (`content.py`): the template gallery's "Robots" group (five ready pipelines, one per method family,
  each with a sample project, and "Fine-tune SmolVLA", which needs a GPU) and the guided project "Robot apprentice" (drawings in the frontend's
  `components/guide/ArmPictures.jsx`).

Not planned: control of real robots, which needs safety work of its own.

Install it on the Plugins screen, or by hand: `cd backend && uv sync --extra cpu --extra plugin-robotics` (with your other extras), then enable it on the
Plugins screen.
