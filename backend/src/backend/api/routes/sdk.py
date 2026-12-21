"""The API & SDK screen (d21 "ApiSdk"): how to reach the project in ``X-Project-Id`` from code.

Three clients: the Python SDK and the ``mw`` command (the ``modelwright-sdk`` package in ``sdk/``, its version read
from the installed package when this server has it) and plain HTTP. Snippets name the project's latest real run when
there is one. Any signed-in user may read this.
"""

from __future__ import annotations

from importlib import metadata

from fastapi import APIRouter, Depends, Request

from backend.api.schemas.sdk import SdkInfo
from backend.core.platform.config import settings
from backend.core.tenancy.identity import auth
from backend.core.tenancy.identity.store import get_identity_store
from backend.dependencies.controller import get_orchestrator

router = APIRouter(tags=["sdk"])

TOKEN_ENV_VAR = "MW_TOKEN"
SDK_PACKAGE = "modelwright-sdk"
SDK_INSTALL = "pip install ./sdk  # from a checkout of this repository"


def _sdk_version() -> str | None:
    """The SDK's version when it is installed next to the server, else None (it is installed on the client's side)."""
    try:
        return metadata.version(SDK_PACKAGE)
    except metadata.PackageNotFoundError:
        return None


def _origin(request: Request) -> str:
    """Scheme and host the caller used, honouring a reverse proxy's X-Forwarded-Proto / X-Forwarded-Host."""
    scheme = request.headers.get("x-forwarded-proto", request.url.scheme).split(",")[0].strip()
    host = request.headers.get("x-forwarded-host", request.headers.get("host", request.url.netloc)).split(",")[0]
    return f"{scheme}://{host.strip()}"


def _curl(base: str, project_id: str, path: str, extra: str = "") -> str:
    return (
        f'curl -H "Authorization: Bearer ${TOKEN_ENV_VAR}" -H "X-Project-Id: {project_id}"{extra} \\\n     {base}{path}'
    )


@router.get("/sdk", response_model=SdkInfo)
async def sdk_info(request: Request, project_id: str = Depends(auth.current_project)) -> SdkInfo:
    """Connection details and ready-to-copy HTTP snippets for the current project."""
    origin = _origin(request)
    base = origin + settings.API_V1_PREFIX
    project = await get_identity_store().project(project_id)
    runs = await get_orchestrator().list_executions_with_history(limit=1, project_id=project_id)
    run_id = str(runs[0]["execution_id"]) if runs else "<execution_id>"
    snippets = [
        {"title": "Check the token", "language": "shell", "code": _curl(base, project_id, "/auth/me")},
        {"title": "List runs", "language": "shell", "code": _curl(base, project_id, "/pipelines/executions")},
        {
            "title": "Follow a run" if runs else "Follow a run (once there is one)",
            "language": "shell",
            "code": _curl(base, project_id, f"/pipelines/executions/{run_id}"),
        },
        {
            "title": "Stop a run",
            "language": "shell",
            "code": _curl(base, project_id, f"/pipelines/executions/{run_id}/stop", " -X POST"),
        },
    ]
    return SdkInfo.model_validate(
        {
            "project_id": project_id,
            "project_name": project["name"] if project else project_id,
            "base_url": base,
            "openapi_url": f"{origin}{request.app.openapi_url}",
            "docs_url": f"{origin}{request.app.docs_url}" if request.app.docs_url else None,
            "token_env_var": TOKEN_ENV_VAR,
            "clients": [
                {
                    "id": "python",
                    "label": "Python SDK",
                    "package": SDK_PACKAGE,
                    "version": _sdk_version(),
                    "install": SDK_INSTALL,
                    "snippets": [
                        {
                            "title": "Connect and run a saved pipeline",
                            "language": "python",
                            "code": "from modelwright import Client\n\n"
                            f'client = Client(base_url="{base}", project_id="{project_id}")  # token from ${TOKEN_ENV_VAR}\n'
                            'run = client.pipelines.run("my-pipeline")\n'
                            'print(client.runs.wait(run["execution_id"])["status"])',
                        }
                    ],
                },
                {
                    "id": "cli",
                    "label": "mw CLI",
                    "package": SDK_PACKAGE,
                    "version": _sdk_version(),
                    "install": SDK_INSTALL,
                    "snippets": [
                        {
                            "title": "Run a pipeline and follow it",
                            "language": "shell",
                            "code": f"export MW_URL={base} MW_PROJECT={project_id}\n"
                            f"export {TOKEN_ENV_VAR}=<token>\n"
                            "mw run my-pipeline\nmw status\nmw logs <run_id> --tail 50\nmw models",
                        }
                    ],
                },
                {
                    "id": "rest",
                    "label": "REST",
                    "package": None,
                    "version": None,
                    "install": None,
                    "snippets": snippets,
                }
            ],
        }
    )
