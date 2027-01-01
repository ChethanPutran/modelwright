"""The web app's image serves the documentation at /docs/ (ISS-0723), so each place that builds it passes the docs."""

from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[3]


def test_compose_gives_the_frontend_build_the_repository_root() -> None:
    compose = yaml.safe_load((ROOT / "docker-compose.yml").read_text(encoding="utf-8"))
    assert compose["services"]["frontend"]["build"]["additional_contexts"]["repo"] == "."


def test_publish_gives_the_image_build_the_repository_root() -> None:
    publish = yaml.safe_load((ROOT / ".github/workflows/publish.yml").read_text(encoding="utf-8"))
    steps = publish["jobs"]["image"]["steps"]
    build = next(s for s in steps if str(s.get("uses", "")).startswith("docker/build-push-action"))
    assert "repo=." in build["with"]["build-contexts"].split()


def test_the_site_is_built_for_the_path_nginx_serves() -> None:
    site_url = next(
        line.split(":", 1)[1].strip()
        for line in (ROOT / "mkdocs.yml").read_text(encoding="utf-8").splitlines()
        if line.startswith("site_url:")
    )
    nginx = (ROOT / "frontend/nginx.conf").read_text(encoding="utf-8")
    assert site_url.endswith("/docs/")
    assert "location ^~ /docs/ {" in nginx
