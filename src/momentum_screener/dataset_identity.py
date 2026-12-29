"""Universe membership and rebuild generation identity, with strict legacy support."""

from __future__ import annotations

import csv
import hashlib
import json
import re
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

MEMBERSHIP_HASH_VERSION = "membership_v2"
LEGACY_HASH_VERSION = "legacy_ordered_v1"
DATASET_IDENTITY_NAME = "dataset_identity.json"


class DatasetIdentityError(ValueError):
    """Identity evidence is missing, inconsistent, or belongs to another rebuild."""


def normalized_tickers(tickers: Sequence[str]) -> tuple[str, ...]:
    """Normalize tickers while rejecting empty, illegal, and duplicate membership."""

    # The Universe builder uses manifest utilities, so import its normalizer
    # only when called, after all three modules have finished initialization.
    from momentum_screener.universe import normalize_ticker

    result: list[str] = []
    seen: set[str] = set()
    for raw in tickers:
        ticker = normalize_ticker(raw) if isinstance(raw, str) else None
        if ticker is None:
            raise DatasetIdentityError(f"Invalid Universe ticker: {raw!r}")
        if ticker in seen:
            raise DatasetIdentityError(
                f"Duplicate normalized Universe ticker: {ticker}"
            )
        seen.add(ticker)
        result.append(ticker)
    if not result:
        raise DatasetIdentityError("Universe must not be empty")
    return tuple(result)


def ordered_universe_sha256(tickers: Sequence[str]) -> str:
    """Original order-sensitive digest, also used for execution fingerprints."""

    return hashlib.sha256(
        "".join(f"{ticker}\n" for ticker in normalized_tickers(tickers)).encode("utf-8")
    ).hexdigest()


def membership_sha256(tickers: Sequence[str]) -> str:
    """Hash only normalized membership, independently of CSV ordering."""

    return ordered_universe_sha256(sorted(normalized_tickers(tickers)))


def validate_identity_metadata(manifest: Mapping[str, Any]) -> None:
    """Require a valid generation for the new format; never relabel legacy data."""

    if "universe_ticker_count" in manifest:
        count = manifest["universe_ticker_count"]
        if isinstance(count, bool) or not isinstance(count, int) or count <= 0:
            raise DatasetIdentityError(
                "Universe ticker count must be a positive integer"
            )
    if "universe_sha256" in manifest and (
        not isinstance(manifest["universe_sha256"], str)
        or not re.fullmatch(r"[0-9a-f]{64}", manifest["universe_sha256"])
    ):
        raise DatasetIdentityError("Universe hash must be a lowercase SHA-256 digest")
    version = manifest.get("universe_hash_version")
    rebuild_id = manifest.get("rebuild_id")
    if version is None and rebuild_id is None:
        return
    if version == LEGACY_HASH_VERSION and rebuild_id is None:
        return
    if version != MEMBERSHIP_HASH_VERSION:
        raise DatasetIdentityError(f"Unsupported Universe hash version: {version!r}")
    if not isinstance(rebuild_id, str) or not re.fullmatch(
        r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}", rebuild_id
    ):
        raise DatasetIdentityError("membership_v2 requires a valid rebuild_id")


def universe_identity_fields(
    tickers: Sequence[str], *, rebuild_id: str | None = None
) -> dict[str, Any]:
    """Build legacy fields or explicitly opt into a new full rebuild identity."""

    normalized = normalized_tickers(tickers)
    result: dict[str, Any] = {
        "universe_sha256": (
            membership_sha256(normalized)
            if rebuild_id is not None
            else ordered_universe_sha256(normalized)
        ),
        "universe_ticker_count": len(normalized),
    }
    if rebuild_id is not None:
        result.update(
            universe_hash_version=MEMBERSHIP_HASH_VERSION, rebuild_id=rebuild_id
        )
    validate_identity_metadata(result)
    return result


def validate_universe_identity(
    manifest: Mapping[str, Any], tickers: Sequence[str]
) -> None:
    """Verify declared membership using precisely the declared hash algorithm."""

    validate_identity_metadata(manifest)
    normalized = normalized_tickers(tickers)
    expected_hash = (
        membership_sha256(normalized)
        if manifest.get("universe_hash_version") == MEMBERSHIP_HASH_VERSION
        else ordered_universe_sha256(normalized)
    )
    if manifest.get("universe_sha256") != expected_hash:
        raise DatasetIdentityError("Universe hash does not match the current Universe")
    if manifest.get("universe_ticker_count") != len(normalized):
        raise DatasetIdentityError(
            "Universe ticker count does not match the current Universe"
        )


def require_same_generation(
    prices_manifest: Mapping[str, Any], rps_manifest: Mapping[str, Any]
) -> None:
    """Permit a legacy pair, or require the same new membership and generation."""

    for manifest in (prices_manifest, rps_manifest):
        validate_identity_metadata(manifest)
    keys = ("universe_sha256", "universe_ticker_count", "rebuild_id")
    if any(prices_manifest.get(key) != rps_manifest.get(key) for key in keys):
        raise DatasetIdentityError(
            "Prices and RPS belong to different Universe/rebuild generations"
        )
    left_version = prices_manifest.get("universe_hash_version") or LEGACY_HASH_VERSION
    right_version = rps_manifest.get("universe_hash_version") or LEGACY_HASH_VERSION
    if left_version != right_version:
        raise DatasetIdentityError(
            "Prices and RPS use different Universe hash versions"
        )


def runtime_universe_identity(universe_path: Path) -> dict[str, Any]:
    """Read the committed generation sidecar, or verify legacy CSV ordering."""

    try:
        with universe_path.open(encoding="utf-8-sig", newline="") as source:
            tickers = normalized_tickers(
                [row["ticker"] for row in csv.DictReader(source)]
            )
    except (OSError, UnicodeError, csv.Error, KeyError) as exc:
        raise DatasetIdentityError(f"Unable to read Universe: {universe_path}") from exc
    path = universe_path.parent / DATASET_IDENTITY_NAME
    if not path.exists():
        return universe_identity_fields(tickers)
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise DatasetIdentityError(f"Unable to read dataset identity: {path}") from exc
    if not isinstance(payload, Mapping):
        raise DatasetIdentityError("Dataset identity sidecar must be a JSON object")
    if payload.get("universe_hash_version") != MEMBERSHIP_HASH_VERSION:
        raise DatasetIdentityError(
            "Dataset identity sidecar must identify an explicit full rebuild"
        )
    validate_universe_identity(payload, tickers)
    return {
        key: payload[key]
        for key in (
            "universe_sha256",
            "universe_ticker_count",
            "universe_hash_version",
            "rebuild_id",
        )
    }


def require_runtime_identity(manifest: Mapping[str, Any], universe_path: Path) -> None:
    """Require the manifest to match the committed current Universe generation."""

    runtime = runtime_universe_identity(universe_path)
    require_same_generation(runtime, manifest)
