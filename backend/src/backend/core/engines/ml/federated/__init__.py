"""Federated learning engine: a server and simulated sites in one process (plain torch), plus an optional Flower backend.

No FastAPI, pipeline or database imports; progress and pause/stop go through ``RunHooks``.
"""
