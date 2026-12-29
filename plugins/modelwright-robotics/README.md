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
  state as tokens of one transformer), all our own PyTorch code. Fine-tuning SmolVLA is a coming-soon option. The result is a `robot_policy`: `config.json`
  and `weights.safetensors`.
- **The "Evaluate robot policy" stage** (`evaluate.py`): success rate and steps in simulation under the conditions
  seen, positions, lighting and phrasings, from unseen seeds.

- **Content** (`content.py`): the template gallery's "Robots" group (four ready pipelines, one per method family,
  each with a sample project) and the guided project "Robot apprentice" (drawings in the frontend's
  `components/guide/ArmPictures.jsx`).

Not planned: control of real robots, which needs safety work of its own.

Next (TODO.md, "modelwright-robotics"): world models, and fine-tuning SmolVLA on a GPU.

Install it on the Plugins screen, or by hand: `cd backend && uv sync --extra cpu --extra plugin-robotics` (with your other extras), then enable it on the
Plugins screen.
