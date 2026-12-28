"""The plugin's environments: the reset/step protocol of ``backend.core.engines.ml.environments``, plus ``render()``
(an RGB picture, height x width x 3, uint8), ``sample_action(rng)`` and ``scripted_action(observation)`` (a simple
policy that knows the world, used to record useful episodes without training anything)."""
