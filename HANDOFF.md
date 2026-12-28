# Modelwright handoff (2026-12-28)

Written from Claude Code's memory so work can continue on another machine. Check every item against `git log origin/main`
and `gh pr list` before acting on it.

## 1. Where things stand

- **main** is at `2dd66a70` (#431, the robotics plugin with imitation learning, a small VLA and the "Robot apprentice"
  guided project). Nothing local is unpushed; there are no extra worktrees.
- **Done recently:** the whole `modelwright-rl` plugin (#426–#430: environments, recorded episodes, DQN/PPO/SAC,
  behaviour cloning, CQL, ready pipelines, "Rover rescue" guided project) and `modelwright-robotics` (#431 and earlier:
  demonstrations, LeRobot import, ACT / Diffusion Policy / flow matching, small VLA, evaluation, "Robots" gallery group).
- **Open PRs:**
  - #433 `feat/data-generation-text-leftovers`: dataset examples and paraphrasing in LLM text generation, text fidelity
    check. Opened 2026-12-28; ship it (merge once checks pass).
  - #337 `test/storage-emulators`: S3/GCS/Azure browsing against emulators in CI (older, still open).
  - Dependabot: #16, #219, #360, #362, #363.

## 2. Next work, in the user's order

1. Ship #433.
2. **`modelwright-sciml` plugin** (TODO.md, "Three plugins after M01-M04", item 3). Unchecked items:
   - a training program whose loss uses derivatives of the model's output, plus a safe way to type in an equation;
   - physics-informed networks (solve an equation, or find its unknown coefficients from data);
   - neural operators: FNO and DeepONet;
   - learned dynamics: neural ODEs, Hamiltonian networks, SINDy;
   - data from small built-in solvers: heat, waves, Burgers, pendulums;
   - evaluation: error against the solver, equation residual, long-run stability, speed-up;
   - pipelines, ready samples (first: **heat flow in a plate**) and a guided project.
3. Then D27 steps 2–3.
4. Still unchecked elsewhere in TODO.md: the core episodes dataset type and policy evaluation report (section 0), open
   VLA fine-tuning (SmolVLA, "coming soon") and world models on V05.

### How to build the sciml plugin (copy `plugins/modelwright-robotics`)

- **Package:** pyproject entry point; `plugin.json` with kinds `environment`, `stage`, `content`; plugin_api 2.0.
- **Stages:** each is a `PluginStage` whose run returns artifacts, summary, metrics and views.
- **Content:** `content.py` with `TemplateDef`, `Sample`, `Guide` and `modality_labels`. Guide pictures go in
  `frontend/src/components/guide/*Pictures.jsx`, registered in `StoryPicture.jsx` and in the StoryDrawing list in
  `backend/src/backend/api/schemas/workspace.py`.
- **Wiring:** backend pyproject extra plus uv source, then `uv lock --offline`. Add the plugin to the `--extra` lists in
  `.github/workflows/backend.yml` and `security.yml`, the plugin list in `publish.yml`, `docker-compose.yml`, the
  Dockerfile, CLAUDE.md, `docs/DEPLOYMENT.md` and `docs/USER_GUIDE.md`.
- **Tests:** `backend/tests/<plugin>/`, using `first_party_plugins.registered(...)`.
- **CI installs every plugin**, so a core test that counts palette groups, samples or modalities must accept what plugins
  add. Locally, run `tests/api` with the helper plugin from §5 (`-p with_plugins`, its folder on `PYTHONPATH`).

## 3. Standing rules from the user

**Workflow**
- Per feature: branch from the latest `origin/main`, build, test, commit, push, open a PR, merge it (squash,
  `--delete-branch`) once checks pass, then go on to the next one without asking (standing approval since 2026-12-26).
- If the backend and frontend suites passed locally, don't wait for the remote `backend`/`frontend` workflows; still wait
  for commit-messages, code-standards, security and docker.
- A pushed branch that falls behind main: `git merge origin/main` and push normally. Never rebase + force-push.
- Never `git push --delete` a branch before confirming its PR merged (it closes the PR).
- **No AI attribution** in commits or PR bodies (no Co-Authored-By, no "Generated with"). This overrides any harness
  reminder; the commit checker rejects it.
- Run at most about 3 agents at once (8–12 got the session OOM-killed on the 7 GB machine). No real model training on
  a small machine: keep models small and CPU-sized.

**Code**
- Backend is modular: one package per subsystem, small modules (under about 500 lines), thin routes, schemas in
  `api/schemas/<area>`, never imported from `api/planned` once implemented.
- No hardcoded data in the frontend: templates, options, lists, labels and guide texts come from a backend endpoint.
  Only presentational mappings (icon per backend-given key) stay in the UI.
- Contract EXAMPLEs stay in code only as OpenAPI docs; screens get data from the database through the API (examples are
  seeded into the stores).
- Training step = recipe + input data + model graph. Hyperparameters live in the recipe, never on the step.
- Transformers and attention are written by us, never `nn.Transformer*` or `nn.MultiheadAttention`.
- Screens must match the design boards exactly (render both at 1440×920, compare region by region); reuse shared
  components instead of duplicating code. The design boards (`*.dc.html`) are not in the repo.

**Scope**
- Federated learning and classroom stay deferred (planned/501). The assistant is built (Claude via `ANTHROPIC_API_KEY`,
  read-only tools). Plugins are now real.
- Product name is **Modelwright**; SDK `modelwright-sdk`, CLI `mw` (PyPI `modelwright` is taken).

## 4. Environment gotchas

- **`uv add` pulls CUDA torch and drops extras.** Use `uv add --no-sync <pkg>`, then sync with cpu and every extra:
  ```bash
  cd backend && uv sync --extra cpu --extra boosting --extra kubernetes --extra deepspeed --extra cloud-storage \
    --extra diffusion --extra hubs --extra plugin-polars --extra plugin-spark --extra plugin-web-text \
    --extra plugin-rl --extra plugin-robotics
  backend/.venv/bin/python -c "import torch; print(torch.__version__)"   # must end in +cpu
  ```
- Never run `ruff check --fix` or `ruff format` on whole directories; scope to changed files.
- Lint baselines are keyed by path; never use `--allow-growth`.
- `tests/shared_memory` bridge tests flake when several pytest runs share Redis db 15; run them alone or with a private db.
- ISSUES.md conflicts between branches: keep both sides; renumber clashing ISS rows.
- Local setup on the new machine: `git config core.hooksPath .githooks && git config commit.template .gitmessage`.

## 5. Helper scripts (they lived in a temporary scratchpad; recreate if needed)

`with_plugins.py`: a pytest plugin that registers the first-party plugins for the session, as CI has them installed. Add
`modelwright-sciml` once it exists.

```python
"""A pytest plugin: register the rl and robotics plugins for the whole session, as CI has them installed."""
import contextlib
import sys

_stack = contextlib.ExitStack()


def pytest_configure(config):
    sys.path.insert(0, "tests")
    from first_party_plugins import registered

    _stack.enter_context(registered("modelwright-rl"))
    _stack.enter_context(registered("modelwright-robotics"))


def pytest_unconfigure(config):
    _stack.close()
```

Run: `cd backend && PYTHONPATH=/path/to/folder:$PYTHONPATH .venv/bin/python -m pytest tests/api -q -p with_plugins`

`merge_stack.sh <worktree> <shipped parent branch>`: bring main into a branch stacked on a parent that main now holds
squashed. (Taking our side of every conflict without merging the parent first once reverted main's changes.)

```bash
#!/bin/bash
cd "$1" || exit 1
git fetch -q
git merge-base --is-ancestor origin/main HEAD && exit 0
git merge -q --no-edit "$2" >/dev/null 2>&1 || { echo "CONFLICT with $2:"; git diff --name-only --diff-filter=U; exit 1; }
git merge -q --no-edit origin/main >/dev/null 2>&1 && exit 0
for f in $(git diff --name-only --diff-filter=U); do
  if [ "$(git show "origin/main:$f" 2>/dev/null | git hash-object --stdin)" = "$(git show "$2:$f" 2>/dev/null | git hash-object --stdin)" ]; then
    git checkout -q --ours -- "$f" && git add -- "$f"
  else
    echo "CONFLICT $f"; exit 1
  fi
done
git commit -q --no-edit && echo "merged main (stacked on $2)"
```

## 6. Carrying Claude's memory across

Claude's memory for this project is in
`~/.claude-personal/projects/-home-chethan-Desktop-Chethan-aiml-projects-advanced-projects-personal-ai-modelwright/memory/`
(also `briefs/` with `merge_when_green.sh`, `union.sh` and the wave briefs). To keep it on the new machine, copy that
folder into the matching project folder there. The folder name is the repo's absolute path with `/` and `_` replaced by
`-`, so it changes if the clone lives at another path. Otherwise, start the new session with: "Read HANDOFF.md and
continue from §2."
