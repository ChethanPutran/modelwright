# modelwright-federated

A Modelwright plugin with **federated learning** (the Federated screen). One model is trained over several sites, and
each site sends only its model update:

- **Simulated sites** inside the server: every site gets its own generated data, split unevenly.
- **FedAvg** and **FedProx**, with a share of the sites sampled each round.
- **Privacy settings:** updates are clipped and noise is added to their sum. Secure aggregation is simulated, not
  cryptographic.
- **Each round** records the accuracy, the loss and what every site contributed. A job can be paused, resumed and
  stopped, and its settings changed while it runs.
- **Flower** as the engine instead of the built-in one, for a job created with `"backend": "flower"` through the API. It
  needs the package `flwr`, which this plugin does not install.

This was part of the platform before this plugin. The jobs and their rounds are in the platform's database: they are
kept while the plugin is not installed and are there again once it is.

## Install

On the Plugins screen, under "Available to install", or by hand:

```bash
cd backend && uv sync --extra cpu --extra plugin-federated   # with the other extras you use
```

In Docker: `PLUGINS="federated"` (Compose installs it by default).
