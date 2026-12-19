"""Deploy a model: a Docker image run as container(s), Kubernetes manifests, or a managed cloud endpoint."""

import logging
import secrets
from pathlib import Path
from typing import Any

from pydantic import SecretStr

from backend.common.job_models import DeploymentJob
from backend.core.engines.ml.serving.cloud.base import deploy_to_cloud
from backend.core.engines.ml.serving.cloud.registry import get_target, is_cloud_target
from backend.core.engines.ml.serving.config import PLANNED_TARGETS
from backend.core.features.deployment.deployer import get_deployer
from backend.core.features.deployment.deployments import API_KEY_SUFFIX, ROUTING_TOKEN_SUFFIX
from backend.core.pipeline.engine.handlers.base_handler import BaseHandler
from backend.core.platform.config import settings
from backend.core.tenancy.secrets.runtime import REFERENCE_PREFIX, step_secret

logger = logging.getLogger(__name__)

DOCKER_FRAMEWORKS = {"docker", "fastapi", "container", "custom", ""}

class DeploymentHandler(BaseHandler[DeploymentJob]):
    async def execute(self, job: DeploymentJob) -> dict[str, Any]:
        await self._mark_started(job)
        c = job.config
        try:
            if not c.model_path:
                raise ValueError("No model to deploy: connect a training/fine-tuning/optimization step or set the model")
            framework = (c.serving_framework or "docker").lower()
            if framework not in DOCKER_FRAMEWORKS:
                raise ValueError(f"Serving framework {c.serving_framework!r} is not available; "
                                 f"use 'docker' (FastAPI model server container)")
            target = (c.deployment_target or "local").lower()
            if target == "kubernetes":
                return await self._deploy_kubernetes(job)
            if is_cloud_target(target):
                return await self._deploy_cloud(job, target)
            if target not in ("local", "docker"):
                planned = PLANNED_TARGETS.get(target)
                raise ValueError(
                    f"{planned or repr(c.deployment_target)} deployment is planned but not implemented yet; "
                    f"use the 'local' target (this machine's Docker)")
            control = self._control_for(job)
            deployer = get_deployer()
            deployment_id = str(job.job_id)
            context_root = (Path(settings.DATA_STORAGE_PATH) / "deployments").resolve()
            api_key, key_file = (_new_api_key(context_root, deployment_id) if c.require_api_key else ("", None))
            # Lets the platform set the rollout traffic split on the replicas (core/features/rollouts, serving_metrics.py).
            routing_token = _new_secret_file(context_root, deployment_id, ROUTING_TOKEN_SUFFIX)[0]
            result: dict[str, Any] = await self._run_with_progress(
                job, lambda report: deployer.deploy(
                    c.model_path, deployment_id, context_root,
                    report=lambda p, m: report(p, m), should_stop=lambda: control() == "stopped",
                    replicas=c.replicas, host_port=c.host_port, memory_limit=c.memory_limit, cpus=c.cpus,
                    bind_address=c.bind_address, api_key=api_key, routing_token=routing_token),
                min_interval=2.0)
            result.update({"success": True, "model_path": c.model_path,
                           "summary": f"Serving at {result['endpoint']} ({len(result['containers'])} container(s))"
                                      + (", open to the network" if c.bind_address != "127.0.0.1" else "")
                                      + (f", API key in {key_file}" if key_file else "")})
            if key_file:
                result["api_key_file"] = str(key_file)
            c.deployment_id = deployment_id
            c.endpoint = result["endpoint"]
            c.status_info = {"containers": result["containers"], "image": result["image"]}
            job.result = result
            await self._mark_completed(job, result)
            return result
        except Exception as e:
            logger.error("Deployment failed: %s", e)
            await self._mark_failed(job, str(e))
            raise


    async def _deploy_kubernetes(self, job: DeploymentJob) -> dict[str, Any]:
        """Image plus Deployment/Service manifests; applied with kubectl when asked (core/features/deployment/kubernetes.py)."""
        c = job.config
        control = self._control_for(job)
        deployer = get_deployer()
        deployment_id = str(job.job_id)
        context_root = (Path(settings.DATA_STORAGE_PATH) / "deployments").resolve()
        api_key, key_file = _new_api_key(context_root, deployment_id) if c.require_api_key else ("", None)
        result: dict[str, Any] = await self._run_with_progress(
            job, lambda report: deployer.deploy_kubernetes(
                c.model_path, deployment_id, context_root,
                report=lambda p, m: report(p, m), should_stop=lambda: control() == "stopped",
                namespace=c.k8s_namespace, replicas=c.replicas, memory_limit=c.memory_limit, cpus=c.cpus,
                service_type=c.k8s_service_type, registry=c.image_registry, apply=c.k8s_apply,
                kube_context=c.kube_context, api_key=api_key),
            min_interval=2.0)
        where = "applied to" if result["applied"] else "written for"
        result.update({"success": True, "model_path": c.model_path,
                       "summary": f"Kubernetes manifests {where} namespace {result['namespace']} "
                                  f"({', '.join(result['objects'])}), image {result['image']}"
                                  + (f"; next: {result['next_step']}" if result["next_step"] else "")})
        if key_file:
            result["api_key_file"] = str(key_file)
        c.deployment_id = deployment_id
        c.endpoint = result["endpoint"]
        c.status_info = {"manifest": result["manifest"], "image": result["image"], "applied": result["applied"]}
        job.result = result
        await self._mark_completed(job, result)
        return result

    async def _deploy_cloud(self, job: DeploymentJob, target_id: str) -> dict[str, Any]:
        """Push the model and create or update a managed endpoint (core/engines/ml/serving/cloud)."""
        c = job.config
        control = self._control_for(job)
        target = get_target(target_id)
        credentials = cloud_credentials(c.cloud_credentials)
        deployment_id = str(job.job_id)
        context_root = (Path(settings.DATA_STORAGE_PATH) / "deployments").resolve()
        result: dict[str, Any] = await self._run_with_progress(
            job, lambda report: deploy_to_cloud(
                target, c, credentials, c.model_path, deployment_id, context_root,
                report=lambda p, m: report(p, m), should_stop=lambda: control() == "stopped"),
            min_interval=2.0)
        result.update({"success": True, "model_path": c.model_path,
                       "summary": f"{target.label} endpoint {result['endpoint_name']} is serving "
                                  f"({result['artifact']})"})
        c.deployment_id = deployment_id
        c.endpoint = result["endpoint"]
        c.status_info = {"target": target_id, "endpoint_name": result["endpoint_name"], "artifact": result["artifact"]}
        job.result = result
        await self._mark_completed(job, result)
        return result


def cloud_credentials(reference: str) -> SecretStr | None:
    """The value of the step's ``secret://NAME`` credentials (resolved by ``with_secrets``), or None."""
    if not reference:
        return None
    return SecretStr(step_secret(reference.removeprefix(REFERENCE_PREFIX)))


def _new_api_key(context_root: Path, deployment_id: str) -> tuple[str, Path]:
    """A random key for one deployment, written to a file only the owner can read (never into run logs)."""
    return _new_secret_file(context_root, deployment_id, API_KEY_SUFFIX)


def _new_secret_file(context_root: Path, deployment_id: str, suffix: str) -> tuple[str, Path]:
    """A random token written to ``<deployment id>.<suffix>``, readable only by the owner (never into run logs)."""
    context_root.mkdir(parents=True, exist_ok=True)
    key = secrets.token_urlsafe(32)
    path = context_root / f"{deployment_id}.{suffix}"
    path.touch(mode=0o600)
    path.chmod(0o600)
    path.write_text(key + "\n", encoding="utf-8")
    return key, path
