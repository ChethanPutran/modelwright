"""Kubernetes deployment target: hardened manifests, optional push and kubectl apply (no cluster needed)."""

from __future__ import annotations

import os
import stat
import subprocess
from pathlib import Path
from typing import Any

import pytest
import yaml

from backend.core.engines.ml.serving.deploy import CONTAINER_PORT, DeploymentError
from backend.core.features.deployment import kubernetes as k8s


def _fake_builder(calls: list[str]):
    def build(model_path: str, deployment_id: str, context_root: Path, report: Any, should_stop: Any = None):
        calls.append(model_path)
        ctx = context_root / deployment_id
        ctx.mkdir(parents=True, exist_ok=True)
        return f"modelwright/model-{deployment_id[:12]}:latest", object(), ctx

    return build


def _by_kind(docs: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    return {d["kind"]: d for d in docs}


def test_manifests_are_hardened_and_probe_the_health_route() -> None:
    docs = _by_kind(
        k8s.render_manifests(
            "0f9e8d7c-6b5a-4321-9876-543210fedcba",
            "img:latest",
            replicas=2,
            memory_limit="512m",
            cpus=1.5,
            service_type="NodePort",
        )
    )
    assert set(docs) == {"Deployment", "Service"}  # no Secret without an API key
    dep = docs["Deployment"]
    name = dep["metadata"]["name"]
    assert name == "llm-model-0f9e8d7c6b5a" and k8s.NAME_PATTERN.match(name)
    pod = dep["spec"]["template"]["spec"]
    container = pod["containers"][0]
    assert dep["spec"]["replicas"] == 2 and pod["automountServiceAccountToken"] is False
    assert pod["securityContext"]["runAsNonRoot"] and pod["securityContext"]["runAsUser"] == k8s.SERVER_UID
    assert container["securityContext"] == {"allowPrivilegeEscalation": False, "capabilities": {"drop": ["ALL"]}}
    assert container["resources"]["limits"] == {"cpu": "1.5", "memory": "512Mi"}
    assert container["ports"] == [{"name": "http", "containerPort": CONTAINER_PORT}]
    assert container["readinessProbe"]["httpGet"] == {"path": "/health", "port": "http"}
    assert docs["Service"]["spec"]["type"] == "NodePort"
    assert docs["Service"]["spec"]["selector"] == dep["spec"]["selector"]["matchLabels"]


def test_an_api_key_goes_into_a_secret_not_the_pod_spec() -> None:
    docs = _by_kind(k8s.render_manifests("abc", "img", api_key="s3cret"))
    assert docs["Secret"]["stringData"] == {"API_KEY": "s3cret"}
    env = {e["name"]: e for e in docs["Deployment"]["spec"]["template"]["spec"]["containers"][0]["env"]}
    assert env["API_KEY"]["valueFrom"]["secretKeyRef"]["key"] == "API_KEY" and "value" not in env["API_KEY"]


def test_memory_quantities_and_names_are_checked() -> None:
    assert [k8s.k8s_memory(v) for v in ("2g", "512m", "1.5G", "64k", "1000")] == [
        "2Gi",
        "512Mi",
        "1.5Gi",
        "64Ki",
        "1000",
    ]
    with pytest.raises(ValueError, match="Memory limit"):
        k8s.k8s_memory("lots")
    with pytest.raises(ValueError, match="Namespace"):
        k8s.render_manifests("abc", "img", namespace="Bad_Name")


def test_deploy_writes_private_manifests_and_says_how_to_apply(tmp_path: Path) -> None:
    calls: list[str] = []
    result = k8s.deploy_kubernetes(
        "/models/m",
        "dep-1",
        tmp_path,
        namespace="ml",
        replicas=1,
        memory_limit="1g",
        cpus=1,
        service_type="ClusterIP",
        registry="",
        apply=False,
        kube_context="",
        api_key="k",
        report=lambda p, m: None,
        builder=_fake_builder(calls),
    )
    manifest = Path(result["manifest"])
    assert calls == ["/models/m"] and not result["applied"]
    assert result["next_step"] == f"kubectl apply -f {manifest}"
    assert stat.S_IMODE(manifest.stat().st_mode) == 0o600
    kinds = [d["kind"] for d in yaml.safe_load_all(manifest.read_text())]
    assert kinds == ["Secret", "Deployment", "Service"]
    assert result["endpoint"] == "http://llm-model-dep1.ml.svc.cluster.local"


def test_apply_runs_kubectl_with_the_context(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    common = dict(
        namespace="default",
        replicas=1,
        memory_limit="1g",
        cpus=1,
        service_type="ClusterIP",
        registry="",
        api_key="",
        report=lambda p, m: None,
        builder=_fake_builder([]),
    )
    monkeypatch.setenv("PATH", str(tmp_path / "empty"))
    with pytest.raises(DeploymentError, match="kubectl is not on the PATH"):
        k8s.deploy_kubernetes("/m", "d1", tmp_path, apply=True, kube_context="", **common)

    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    kubectl = bin_dir / "kubectl"
    kubectl.write_text('#!/bin/sh\necho "$@" > "$(dirname "$0")/args"\necho "deployment.apps/x created"\n')
    kubectl.chmod(0o755)
    monkeypatch.setenv("PATH", f"{bin_dir}{os.pathsep}/usr/bin{os.pathsep}/bin")
    result = k8s.deploy_kubernetes("/m", "d2", tmp_path, apply=True, kube_context="kind-dev", **common)
    assert result["applied"] and result["kubectl_output"] == "deployment.apps/x created"
    assert (bin_dir / "args").read_text().split() == ["--context", "kind-dev", "apply", "-f", result["manifest"]]


@pytest.mark.asyncio
async def test_the_deployment_step_takes_the_kubernetes_target(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from backend.common.job_models import DeploymentJob
    from backend.core.features.stages.deployment import DeploymentHandler
    from backend.core.pipeline.engine.stage_catalog import stage_catalog
    from backend.core.platform.config import settings

    monkeypatch.setattr(settings, "DATA_STORAGE_PATH", tmp_path)
    monkeypatch.setattr(k8s, "build_image", _fake_builder([]))
    job = DeploymentJob()
    job.config.model_path = "/models/m"
    job.config.deployment_target = "kubernetes"
    job.config.k8s_namespace = "serving"
    result = await DeploymentHandler().execute(job)
    assert "written for namespace serving" in result["summary"] and "kubectl apply -f" in result["summary"]
    assert job.config.status_info["applied"] is False and Path(job.config.status_info["manifest"]).exists()

    deployment = next(s for s in stage_catalog() if s["id"] == "deployment")
    target = next(f for f in deployment["fields"] if f["key"] == "deployment_target")
    option = next(o for o in target["options"] if o["value"] == "kubernetes")
    assert not option.get("disabled")


def test_pods_labelled_before_the_rename_are_still_listed() -> None:
    import json
    import subprocess

    deployment_id = "0f9e8d7c-6b5a-4321-8765-0123456789ab"
    calls: list[list[str]] = []

    def pod(name: str, labels: dict[str, str]) -> dict[str, Any]:
        return {"metadata": {"name": name, "labels": labels}, "status": {"phase": "Running", "podIP": "10.0.0.9"}}

    def run(args: list[str], timeout: float) -> subprocess.CompletedProcess[str]:
        calls.append(args)
        app = k8s.resource_name(deployment_id)
        items = [
            pod("new", {k8s.NAME_LABEL: app, k8s.PART_OF_LABEL: "modelwright"}),
            pod("old", {k8s.NAME_LABEL: f"{app}-v2", "llm-platform/role": "candidate", "llm-platform/version": "2"}),
        ]
        return subprocess.CompletedProcess(args, 0, json.dumps({"items": items}), "")

    pods = {p["container"]: p for p in k8s.list_pods(deployment_id, "serving", run=run)}

    assert "app.kubernetes.io/part-of in (modelwright,llm-platform)" in calls[0]
    assert (pods["old"]["role"], pods["old"]["model_version"]) == ("candidate", 2)
    assert (pods["new"]["role"], pods["new"]["model_version"]) == ("replica", None)


def test_scaling_runs_kubectl_scale_and_waits_for_the_rollout_when_asked() -> None:
    """Stop and Start on a cluster (ISS-0551): scale to 0 and back, then ``rollout status`` before keys are pushed."""
    deployment_id = "0f9e8d7c-6b5a-4321-9876-543210fedcba"
    seen: list[list[str]] = []

    def run(args: list[str], timeout: float) -> subprocess.CompletedProcess[str]:
        seen.append(args)
        return subprocess.CompletedProcess(args, 0, "ok\n", "")

    name = f"deployment/{k8s.resource_name(deployment_id)}"
    assert k8s.scale(deployment_id, "serving", 0, run=run)["replicas"] == 0
    assert seen == [["scale", name, "--replicas=0", "-n", "serving"]]  # stopping does not wait
    seen.clear()
    k8s.scale(deployment_id, "serving", 2, context="kind", wait=True, run=run)
    assert seen == [
        ["--context", "kind", "scale", name, "--replicas=2", "-n", "serving"],
        ["--context", "kind", "rollout", "status", name, "-n", "serving", f"--timeout={k8s.ROLLOUT_WAIT_SECONDS}s"],
    ]
    with pytest.raises(DeploymentError, match="not a valid Kubernetes name"):
        k8s.scale(deployment_id, "Bad Namespace", 1, run=run)

    def failing(args: list[str], timeout: float) -> subprocess.CompletedProcess[str]:
        return subprocess.CompletedProcess(args, 1, "", 'deployments.apps "x" not found')

    with pytest.raises(DeploymentError, match=r"kubectl scale failed: .*not found"):
        k8s.scale(deployment_id, "serving", 0, run=failing)
