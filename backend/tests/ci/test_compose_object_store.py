"""The object store of the Compose stack has room for more than two buckets (ISS-0687)."""

import re
from pathlib import Path

import yaml

COMPOSE_FILE = Path(__file__).resolve().parents[3] / "docker-compose.yml"


def test_the_object_store_raises_the_volume_limit() -> None:
    compose = yaml.safe_load(COMPOSE_FILE.read_text(encoding="utf-8"))
    command = " ".join(compose["services"]["object-store"]["command"])
    limit = re.search(r"-volume\.max=(\d+)", command)
    assert limit is not None, "without -volume.max SeaweedFS stops at 10 volumes, which two buckets use up"
    assert int(limit.group(1)) >= 100
