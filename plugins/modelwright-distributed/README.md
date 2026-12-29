# modelwright-distributed

A Modelwright plugin to run steps on **a cluster you already have**:

- **Ray:** choose "Ray cluster" under Settings, Execution, and give the cluster's address. Each step is a Ray task that
  asks for its CPUs, GPUs and memory. The cluster's machines need the Modelwright backend and the same Ray and Python versions, not this
  plugin. A step's live progress is not shown while it runs on Ray; its result, metrics and errors are.
- **Kubernetes:** a compute node of kind `kubernetes` runs its workers as pods. The machine that runs the node's agent
  needs this plugin and access to the cluster.

These were part of the platform before this plugin and keep their ids, so saved settings and node plans work as before
once it is installed. Shared workers on a Redis queue, workers as processes or Docker containers, and training over
several GPUs or machines (DDP, FSDP, DeepSpeed) need no plugin.

**If the platform is set to Ray**, choose another place to run steps before you remove or disable the plugin: the server
does not start with a backend it does not have.

## Install

On the Plugins screen, under "Available to install", or by hand:

```bash
cd backend && uv sync --extra cpu --extra plugin-distributed      # keep the other extras you use in the same command
```

Recent versions of Ray ask for a token: run `ray get-auth-token` on the head node, and give the server the same token (in
`~/.ray/auth_token`, or a file named by `RAY_AUTH_TOKEN_PATH`). Without it the server does not start.

Settings: the Compute chapter of `docs/USER_GUIDE.md`.
