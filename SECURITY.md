# Security policy

## Supported versions

This project is in early development. Only the latest commit on `main` receives security fixes.

| Version | Supported |
|---|---|
| `main` (latest) | Yes |
| Older commits, branches and tags | No |

## Reporting a vulnerability

**Do not open a public issue for security problems.**

Report them privately through GitHub's private vulnerability reporting: go to the repository's **Security** tab, then
**Report a vulnerability**. This sends a private advisory that only the maintainers can see.

Please include:

- a description of the problem and its impact;
- the steps to reproduce, or a proof of concept;
- the affected component (for example the API route, scraper, deployment stage or frontend) and the commit hash;
- any suggested fix.

What to expect:

- acknowledgement within **5 working days**;
- a first assessment within **10 working days**;
- a fix or mitigation plan agreed with you. We will credit you in the advisory unless you prefer not to be named.

Please give us reasonable time to fix the issue before disclosing it publicly, and do not access or change other people's
data while testing.

## Current security limitations

The platform is meant for local or trusted single-user use today. Be aware of these known limitations before exposing it
to a network:

- **Authentication is opt-in:** the API (`/api/v1`) requires a bearer token only when `API_TOKENS` (the bootstrap admin
  token's sha256 hash, from `python -m backend.core.tenancy.identity.auth`) or `OIDC_ISSUER` (single sign-on) is set. With both empty, as
  by default, anyone who can reach port 8000 can use the API. Once it is on, users have platform-wide roles (viewer,
  developer, maintainer, admin) and a role in each project they are a member of. Personal API tokens are managed on the
  Team and access page.
  Do not expose port 8000 to untrusted networks without authentication and TLS in front.
- **Scrapers and internal addresses:** scrapers refuse private, loopback, link-local (cloud metadata) and other
  non-public addresses, redirects included, unless `SCRAPER_ALLOW_PRIVATE_NETWORKS=true`.
- **Model files:** int8-quantized models are saved as state dicts and loaded with `torch.load(weights_only=True)`.
  Models optimized by older versions were whole pickled modules and still load (with a warning); re-run optimization to
  replace them. Never load model files from untrusted sources.
- **Server paths:** a stage input given as a literal path must lie under the runtime folder (`var/`) or a folder listed
  in `INPUT_PATH_ROOTS`, and an output folder a step is given must lie under the runtime folder.
  `INPUT_PATH_CHECK=false` turns both checks off; do that only on a single-user machine.
- **Deployed model servers** listen on `127.0.0.1` unless a deployment step chooses every interface, run as a non-root
  user, and can require a per-deployment API key (`require_api_key`). They have no TLS.
- **No sandbox for running code:** pipeline steps run inside the backend process or its workers, without a sandbox. Only the
  test of a custom Model Studio component can run in an isolated container (`CUSTOM_CODE_ISOLATION=container`; see [`docs/design/d17-security-and-isolation.md`](docs/design/d17-security-and-isolation.md)).
- **Docker access:** the deployment stage builds and runs model containers. By default (development) the API process
  uses the local Docker socket itself, so anyone who can call the API can start containers. Set `DEPLOY_RUNNER_URL` and
  `DEPLOY_RUNNER_TOKEN` to move Docker into the deploy runner (`python -m backend.core.features.deployment.runner`), which only
  builds the platform's model-server image from a model under `var/` and lists or removes its own containers; the
  Docker Compose stack does this. Whoever holds the runner token can still start model containers.
- **Scraped content:** data collection downloads content from the web. Treat collected data as untrusted input.

These limitations are in scope for reports only when you find a way to exploit them beyond what is described here, or
when the docs claim a protection that does not exist.

## Handling secrets

- Secrets belong in `backend/.env`, which is git-ignored. Never commit it, and never paste its contents into issues, pull
  requests or logs.
- If you accidentally commit a secret, rotate it immediately. Removing it from git history is not enough.
- Use `.env.example` with placeholder values to document new settings.
