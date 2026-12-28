# modelwright-robotics

Robot learning for Modelwright, as a plugin (D27). It builds on the platform's `environment` and `stage` plugin kinds
and needs nothing beyond the backend's own packages (numpy, torch, Pillow, pyarrow, av).

- **The block pusher** (`envs/pusher.py`): a two-joint arm seen from above pushes the block an instruction names (red
  or blue) onto a green circle. Two cameras (`top`, `wrist`); options for what evaluation varies: object spread,
  light, and new phrasings of the instruction. A scripted arm solves it. It is a core environment, so the rl plugin's
  stages train on it too.
- **Demonstrations** (`demos.py`): the dataset format the learning stages read, recorded or imported alike:
  `demonstrations.json` and one `episodes/episode_NNNNNN.npz` per episode (state, action, reward, one picture array
  per camera).
- **The "Record demonstrations" stage** (`record.py`): a scripted or random robot, every step kept with its pictures
  and instruction.
- **The "Import LeRobot dataset" stage** (`lerobot.py`): a LeRobot dataset folder (formats 2.0, 2.1 and 3.0; pictures
  as videos or in the Parquet files) as demonstrations. It reads only folders steps may read and makes no network
  calls.

Not planned: control of real robots, which needs safety work of its own.

Next (TODO.md, "modelwright-robotics"): imitation learning (behaviour cloning, ACT, Diffusion Policy, flow matching),
a small vision-language-action model, world models, evaluation in simulation, pipelines, samples and a guided project.

Install: `cd backend && uv sync --extra cpu --extra plugin-robotics` (with your other extras), then enable it on the
Plugins screen.
