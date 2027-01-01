# modelwright-mcp

An MCP server that lets a chat assistant check on Modelwright and start or control runs. It is a thin adapter: each tool
calls the running Modelwright REST API through the SDK in `sdk/`. It never imports the backend and stores nothing.

## Set up

```bash
cd mcp-server && uv sync          # its own environment; the backend's is not touched
openssl rand -hex 32              # a token for MW_MCP_TOKEN
```

| Variable | Default | Meaning |
|---|---|---|
| `MW_URL` | `http://127.0.0.1:8100/api/v1` | The Modelwright API |
| `MW_TOKEN` | none | Modelwright API token, when its authentication is on |
| `MW_PROJECT` | the default project | Project the tools act in |
| `MW_MCP_TOKEN` | required | Token clients of this server send; at least 32 characters |
| `MW_MCP_HOST` | `127.0.0.1` | Address to listen on |
| `MW_MCP_PORT` | `9101` | Port to listen on |
| `MW_MCP_ALLOWED_HOSTS` | none | More `Host` header names to accept, comma separated. This machine's own names always work |

**Roles.** The Modelwright token needs `viewer` for the read tools and `developer` to start and control runs. Never give
it `admin`. A pipeline with a deployment step needs `maintainer` to start; leave that out unless you want it.

## Start

```bash
export MW_TOKEN=lft_...                    # only when Modelwright has authentication on
export MW_MCP_TOKEN=...                    # from openssl above
uv run modelwright-mcp                     # http://127.0.0.1:9101/mcp
```

The command takes no arguments, because other users of the machine can see a command line. It refuses to start without a
token of at least 32 characters, or when `MW_MCP_TOKEN` equals `MW_TOKEN`.

## Tools

| Tool | Parameters | Returns |
|---|---|---|
| `list_pipelines` | | saved pipelines: id, name, steps, latest run |
| `list_runs` | `limit` (1 to 50, default 10) | recent runs: id, number, pipeline, status, times |
| `get_run` | `run_id` | status, progress and each step's state |
| `get_run_logs` | `run_id`, `tail` (1 to 500, default 100), `node_id` (optional) | last log lines |
| `explain_run_failure` | `run_id` | failed step, error, likely cause, last lines, suggested fixes |
| `get_run_metrics` | `run_id` | per metric: last, lowest, highest and a thinned series |
| `list_datasets` | | id, name, kind, size, files |
| `list_models` | | name, task, versions in staging and production |
| `get_model` | `name` | versions with stage, size and metrics |
| `list_deployments` | | model, target, status, replicas, address, error |
| `start_pipeline` | `pipeline` (exact name or id of a saved one) | the run id, at once |
| `control_run` | `run_id`, `action` (`pause`, `resume`, `stop`) | whether it was accepted |

Every result is a JSON object with `truncated` and `note`, which say what was left out. An answer stays under 50 KB: lists
hold at most 100 entries, long texts are cut, and logs lose their oldest lines first. Server paths and step settings are
left out. An error is one sentence that says what to do.

There are no tools to delete, deploy, change users, tokens, secrets or settings, read files or run code.

**Logs can contain credentials.** Modelwright replaces the values of the project's stored secrets and passwords in URLs
with `***` in run logs. Anything else a step prints reaches the assistant, so do not print credentials that are not stored
as secrets.

## Connect from PAI

- URL `http://<host>:9101/mcp`, transport Streamable HTTP, header `Authorization: Bearer <MW_MCP_TOKEN>`.
- The server is stateless: a new connection for every call is fine. A tool answers within about 25 seconds, before PAI's
  limit of 30.

PAI runs in Docker and reaches this machine as `host.docker.internal`, so the server must accept that name and listen
where containers can reach it. On Linux that is the Docker bridge, not `127.0.0.1`:

```bash
export MW_MCP_ALLOWED_HOSTS=host.docker.internal
export MW_MCP_HOST=$(docker network inspect bridge -f '{{(index .IPAM.Config 0).Gateway}}')   # often 172.17.0.1
```

The PAI container needs `--add-host host.docker.internal:host-gateway` (Compose: `extra_hosts`). With Docker Desktop
(Mac, Windows) `MW_MCP_HOST` can stay `127.0.0.1`. Do not listen on `0.0.0.0`: the traffic is plain HTTP. If a firewall
blocks the bridge, allow port 9101 from it only.

`421 Invalid Host header` means the name is missing from `MW_MCP_ALLOWED_HOSTS`; `401` means a wrong or missing token.

## Develop

```bash
uv run pytest -q && uv run mypy && uv run ruff check .
```

The tests use a fake Modelwright API and a real MCP client in one process: no network, no backend, no training.
