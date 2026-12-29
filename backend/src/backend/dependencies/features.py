"""The service of a feature that a plugin provides, for the routes that call it."""

from __future__ import annotations

from fastapi import HTTPException, status

from backend.core.platform.features import Feature, FeatureUnavailableError, get_feature


def require_feature(feature_id: str) -> Feature:
    """The feature; 501 naming the plugin to install when none provides it."""
    try:
        return get_feature(feature_id)
    except FeatureUnavailableError as exc:
        raise HTTPException(status.HTTP_501_NOT_IMPLEMENTED, str(exc)) from exc
