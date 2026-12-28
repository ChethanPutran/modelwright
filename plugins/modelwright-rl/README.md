# modelwright-rl

Reinforcement learning for Modelwright, as a plugin (D27). This first part adds:

- **Environments** (kind `environment`):
  - `gridworld`: walk to the goal corner; `variation` adds walls and slipping.
  - `rover`: steer a rover to a target; `variation` moves both and adds wind.
  - `gymnasium`: any Gymnasium environment by id, when Gymnasium is installed (the plugin's `gymnasium` extra). Without it, it is listed as "coming soon".

  Each has a `render()` picture, random actions and a scripted policy that knows the world.
- **The "Record episodes" stage** (kind `stage`): runs the scripted or a random policy and saves the episodes as a dataset (`episodes.json` and `steps.jsonl`, see `episodes.py`). The Runs screen shows the return per episode, a table and a replay of the first episode.

No model is trained here. Policy training (DQN, PPO, SAC, offline learning) and evaluation across seeds and variations come next (TODO.md, "modelwright-rl").

## Install

```bash
cd backend && uv sync --extra cpu --extra plugin-rl   # with the other extras you use
```

Then enable it on the Plugins screen.
