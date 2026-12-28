"""The plugin's simulated robots: the reset/step protocol of ``backend.core.engines.ml.environments`` (so the rl
plugin's stages can train on them too), plus ``cameras`` (names) and ``camera(name, size)`` (an RGB picture per
camera), ``instruction`` (the task in words), ``state_names``, ``scripted_action(observation)`` and
``sample_action(rng)``."""
