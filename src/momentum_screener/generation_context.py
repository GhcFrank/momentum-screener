"""Read-only generation checks and namespaces for rebuildable derived data."""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from momentum_screener.dataset_identity import (
    DatasetIdentityError,
    require_runtime_identity,
    require_same_generation,
    validate_universe_identity,
)
from momentum_screener.prices import (
    DEFAULT_OUTPUT_ROOT,
    DEFAULT_UNIVERSE,
    load_universe,
)
from momentum_screener.storage_manifest import load_manifest


def require_no_incomplete_activation(data_root: Path = Path("data")) -> None:
    """An interrupted local switch must be recovered before any daily work."""

    marker = data_root / "rebuild" / "activation.json"
    if not marker.exists():
        return
    try:
        payload = json.loads(marker.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise DatasetIdentityError(
            f"Cannot verify rebuild activation marker: {marker}"
        ) from exc
    if not isinstance(payload, dict) or payload.get("status") not in {
        "active",
        "rolled_back",
    }:
        raise DatasetIdentityError(
            f"Incomplete rebuild activation: {marker}; recover the switch before continuing"
        )


def validate_prices_rps_pair(
    *,
    universe_path: Path = DEFAULT_UNIVERSE,
    prices_root: Path = DEFAULT_OUTPUT_ROOT,
    rps_root: Path = Path("data/processed/rps"),
    allow_missing_rps: bool = False,
) -> tuple[dict[str, Any], dict[str, Any] | None]:
    """Check current membership and shared generation without requiring equal dates.

    Prices may already contain today's session while RPS is about to append it.
    A genuinely absent RPS store can be initialized explicitly; an existing
    mismatched or incomplete store must never be treated as an empty cache.
    """

    require_no_incomplete_activation(prices_root.parent.parent)
    tickers = load_universe(universe_path)
    prices = load_manifest(prices_root / "manifest.json")
    validate_universe_identity(prices, tickers)
    require_runtime_identity(prices, universe_path)
    path = rps_root / "manifest.json"
    if not path.exists() and allow_missing_rps:
        if rps_root.exists() and any(rps_root.iterdir()):
            raise DatasetIdentityError(
                f"Non-empty RPS store has no manifest: {rps_root}"
            )
        return prices, None
    # RPS uses its own schema, so do not apply the prices schema loader here.
    try:
        rps = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise DatasetIdentityError(f"Cannot read RPS manifest: {path}") from exc
    if not isinstance(rps, dict):
        raise DatasetIdentityError(f"RPS manifest must be a JSON object: {path}")
    validate_universe_identity(rps, tickers)
    require_runtime_identity(rps, universe_path)
    require_same_generation(prices, rps)
    for field in ("universe_sha256", "universe_ticker_count"):
        if prices.get(field) != rps.get(field):
            raise DatasetIdentityError(f"Prices/RPS {field} differs")
    return prices, rps


def generation_signal_root(root: Path, manifest: Mapping[str, Any]) -> Path:
    """Keep legacy research intact and use a distinct store for every rebuild."""

    generation = manifest.get("rebuild_id")
    if generation is None:
        return root
    if (
        not isinstance(generation, str)
        or re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}", generation) is None
    ):
        raise DatasetIdentityError("Invalid rebuild_id for signal namespace")
    if root.name == generation and root.parent.name == "_generations":
        return root
    return root / "_generations" / generation


def current_signal_root(
    root: Path = Path("data/signals"), *, prices_root: Path = DEFAULT_OUTPUT_ROOT
) -> Path:
    """Resolve the active generation without mutating or deleting old research."""

    require_no_incomplete_activation(prices_root.parent.parent)
    path = prices_root / "manifest.json"
    return generation_signal_root(root, load_manifest(path)) if path.is_file() else root


def generation_fingerprint(manifest: Mapping[str, Any]) -> str:
    """Stable across daily appends, distinct even for same-membership rebuilds."""

    values = {
        key: manifest.get(key)
        for key in (
            "rebuild_id",
            "universe_hash_version",
            "universe_sha256",
            "universe_ticker_count",
        )
    }
    return hashlib.sha256(
        json.dumps(values, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def validate_manifest_generations(prices_root: Path, rps_root: Path) -> None:
    """Prevent read-only research from joining unrelated Prices and RPS stores."""

    require_no_incomplete_activation(prices_root.parent.parent)
    prices = load_manifest(prices_root / "manifest.json")
    from momentum_screener.rps_storage import load_rps_manifest

    rps = load_rps_manifest(rps_root)
    require_same_generation(prices, rps)
