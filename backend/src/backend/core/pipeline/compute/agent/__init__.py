"""The node agent (D23 §5.1): a small supervisor on every node that runs the node's compute units as workers.

It pulls the node's plan from Redis (``compute.plan``), starts missing units through a launcher for the node's runtime,
drains removed ones, restarts dead ones with backoff and stops after a crash loop, and reports each unit in its
heartbeat. Start it with ``python -m backend.core.pipeline.engine.orchestration.runner node-agent``.
"""
