# modelwright-rl

Reinforcement learning for Modelwright, as a plugin (D27). It adds:

- **Environments** (kind `environment`):
  - `gridworld`: walk to the goal corner; `variation` adds walls and slipping.
  - `rover`: steer a rover to a target; `variation` moves both and adds wind.
  - `gymnasium`: any Gymnasium environment by id, when Gymnasium is installed (the plugin's `gymnasium` extra). Without it, it is listed as "coming soon".

  Each has a `render()` picture, random actions and a scripted policy that knows the world.
- **The "Record episodes" stage** (kind `stage`): runs the scripted or a random policy and saves the episodes as a dataset (`episodes.json` and `steps.jsonl`, the core's `core/engines/datasets/episode_steps.py`), kept on the Datasets screen when *Save as dataset* names it. The Runs screen shows the return per episode, a table and a replay of the first episode.

- **The "Train policy" stage:** PPO (discrete or continuous actions), DQN (discrete) or SAC (continuous), for a budget of environment steps (`algorithms.py`). The policy network is a Model Studio graph sized to the environment (`policy.py`), saved as a `policy` folder: `graph.json`, `model.py`, `weights.safetensors` and `spec.json`.
- **The "Evaluate policy" stage:** the policy on unseen seeds (from 100000) at a list of variations, with the mean return, success rate and length per variation, a chart, a table and a replay.

- **The "Learn from episodes" stage:** behaviour cloning, or conservative Q-learning for discrete actions, from an `episodes` dataset (`offline.py`), keeping the episodes that reached the end or the best share by return. "Record episodes" can play a trained policy too.
- **Ready pipelines and samples** (`content.py`) in the template gallery's "Agents" group, which the plugin adds: Rover driver, Grid escape, Copy the expert and Learn from a wanderer.
- **The guided project Rover rescue** (`content.py`): train a rover by trial and error, then test it in wind it never felt.

The robotics plugin builds on these environments, episodes and evaluation next (TODO.md, "modelwright-robotics").

## Install

On the Plugins screen, under "Available to install", or by hand:

```bash
cd backend && uv sync --extra cpu --extra plugin-rl   # with the other extras you use
```

Then enable it on the Plugins screen.
