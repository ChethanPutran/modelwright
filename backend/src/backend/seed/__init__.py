"""Demo data (d21, ISS-0190): fills every screen of one clearly named "Demo project" from the database.

The contract examples in ``api/schemas`` stay in the code as API documentation only. This package is the other half of
that rule: ``python -m backend.seed`` makes the demo once (a second run finds the project and changes nothing), in two
parts:

- **Stores** (``project``, ``training``, ``data``, ``studio``): the sample dataset, Model Studio graph and pipeline,
  a recipe, a stopped 18-trial sweep, a labeling task, a storage connection and a disabled automation.
- **Activity through the API** (``client``, ``people``, ``workshop``, ``history``, ``models``): the app is started
  (its lifespan: orchestrator, samplers) and called in-process, so records take the routes' path and the audit log
  records them. Real CPU pipeline runs of the tiny shapes model (seconds each): a failed run, a stopped run with its
  checkpoint, a train-quantize-and-score run (batch inference), three runs of the demo pipeline; the registered model
  (four versions, a card, an ONNX export run); members, an invite, tokens (viewer, secrets dropped, one revoked) and
  placeholder secrets; a custom component, a data pipeline with a preview and a build, a manual run of the automation
  and a bundle export.

Nothing claims live state: no container runs, the sweep is stopped, the automation is disabled. Deployments,
monitoring and rollouts need ``--deploy`` (``deployment``, ``rollout``: Docker, several minutes). The API can seed
an empty database itself on start (``SEED_DEMO_ON_FIRST_START``, off by default; ``startup``).
"""

from backend.seed.runner import SeedReport, seed_demo

__all__ = ["SeedReport", "seed_demo"]
