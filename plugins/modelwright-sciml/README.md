# modelwright-sciml

Scientific machine learning for Modelwright, as a plugin (D27). It uses the plugin kinds `training_program`,
`evaluator`, `stage` and `content`, and needs nothing beyond the backend's own packages (numpy, scipy, torch, Pillow).

- **Equations** (`expressions.py`, `problem.py`): what a user types (`u_t = alpha*(u_xx + u_yy)`, `sin(pi*x)`) is parsed
  into a syntax tree of which only arithmetic, known names and a few functions are accepted. Nothing is passed to `eval`.
- **Systems and solvers** (`systems.py`): heat in a plate and a rod, a wave on a string, Burgers' equation (finite
  differences, Runge-Kutta), a pendulum and a double pendulum.
- **"Simulate physics"** (`simulate.py`): solutions from many starts, with optional measurement noise, as the
  `solutions` format (`solutions.py`: `solutions.json`, `solutions.npz`, and `problem.json` for a field).
- **The training program `physics_informed`** (`pinn.py`): a loss made of the network's own derivatives, for any Model
  Studio graph from `[B, coordinates]` to `[B, 1]` with smooth activations. Edges and start are built into the answer or
  learned; unknown coefficients are learned from measurements. It is listed under the training step's Task.
- **"Solve an equation"** (`solve.py`): that program on a small network of the plugin's own, for a built-in problem, an
  equation typed in, or a Simulate physics step before it.
- **"Learn a simulator"** (`learn_operator.py`, networks in `operators.py`): FNO and DeepONet, our own PyTorch code.
- **"Learn the laws of motion"** (`learn_dynamics.py`, `dynamics.py`): Hamiltonian networks, neural ODEs and SINDy.
- **"Evaluate physics model"** (`evaluate.py`): error against the solver on new starts, how far the equation is from
  holding, stability beyond the time it learned, and speed against the solver. The platform's Evaluation step uses the
  same code for these models.
- **Content** (`content.py`): the gallery's "Physics" group (five pipelines, each with a sample project) and the guided
  project "Mystery metal" (drawings in the frontend's `components/guide/PlatePictures.jsx`).

A model is a `physics_model` folder: `physics.json` and `weights.safetensors`.

Limits: one unknown `u` per typed equation, in up to x, y and t; boxes only, no other shapes; the solvers are small, so
a network is not always faster than them (the evaluation says).

Install it on the Plugins screen, or by hand: `cd backend && uv sync --extra cpu --extra plugin-sciml` (with your other extras), then enable it on the Plugins
screen.
