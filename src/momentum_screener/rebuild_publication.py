"""Paused-workflow, resumable full replacement of the two rebuild Releases.

The immutable publication specification and verified old bytes live alongside
the rebuild. Every destructive upload is journaled before GitHub's DELETE/POST
pair. No API in this module enables, disables, or dispatches a workflow.
"""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import re
import shutil
import tempfile
from collections.abc import Mapping, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import Any
from urllib.parse import quote

from momentum_screener.dataset_identity import (
    require_runtime_identity,
    require_same_generation,
)
from momentum_screener.market_cap_release_storage import (
    MARKET_CAP_RELEASE_MANIFEST,
    _optional_release,
)
from momentum_screener.market_cap_storage import validate_market_cap_manifest
from momentum_screener.prices import DEFAULT_UNIVERSE
from momentum_screener.release_storage import (
    GitHubClient,
    ReleaseStorageError,
    _release_asset_index,
    download_release_asset,
    get_release_metadata,
    resolve_github_token,
    resolve_repository,
    upload_release_asset,
)
from momentum_screener.rps_storage import validate_rps_manifest
from momentum_screener.storage_manifest import (
    calculate_sha256,
    resolve_local_asset_path,
    validate_manifest,
    write_json_atomically,
)

DEFAULT_REPOSITORY = "GhcFrank/momentum-screener"
WORKFLOW_NAME = "update-daily-prices.yml"
PUBLICATION_MARKER = "rebuild-publication.json"
JOURNAL_NAME = "publication_journal.json"
DATASETS = {
    "prices": ("marketData", "prices-manifest.json"),
    "rps": ("rpsData", "rps-manifest.json"),
    "market_cap": ("marketCapData", MARKET_CAP_RELEASE_MANIFEST),
}


class RebuildPublicationError(ReleaseStorageError):
    """A precondition, concurrent remote change, or integrity check failed."""


def _json_digest(value: object) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def _file_record(path: Path) -> dict[str, Any]:
    return {"sha256": calculate_sha256(path), "size_bytes": path.stat().st_size}


def _asset_record(asset: Mapping[str, Any]) -> dict[str, Any]:
    return {"sha256": asset["sha256"], "size_bytes": asset["size_bytes"]}


def _download_temporary(
    client: GitHubClient, metadata: Mapping[str, Any], path: Path
) -> None:
    """Reuse only our owned temporary filename with the client's exclusive open."""
    path.unlink(missing_ok=True)
    download_release_asset(client, metadata, path)


def _validated_manifest(kind: str, payload: object) -> dict[str, Any]:
    if kind == "prices":
        return validate_manifest(payload)
    if kind == "rps":
        return validate_rps_manifest(payload, allow_legacy=True)
    return validate_market_cap_manifest(payload)


def _read_remote_manifest(
    client: GitHubClient,
    release: Mapping[str, Any] | None,
    kind: str,
    temporary: Path,
) -> tuple[dict[str, Any] | None, Path | None]:
    if release is None:
        return None, None
    name = DATASETS[kind][1]
    metadata = _release_asset_index(release).get(name)
    if metadata is None:
        if any(
            asset_name.startswith(("prices-year-", "rps-year-", "market-cap-year-"))
            for asset_name in _release_asset_index(release)
        ):
            raise RebuildPublicationError(
                f"{kind} has partitions but no committed manifest"
            )
        return None, None
    path = temporary / f"{kind}-manifest.json"
    _download_temporary(client, metadata, path)
    if path.stat().st_size != metadata["size"]:
        raise RebuildPublicationError(f"{kind} remote manifest size mismatch")
    if (
        metadata.get("digest") is not None
        and metadata["digest"] != f"sha256:{calculate_sha256(path)}"
    ):
        raise RebuildPublicationError(f"{kind} remote manifest SHA mismatch")
    payload = _validated_manifest(kind, json.loads(path.read_text(encoding="utf-8")))
    return payload, path


def _get_releases(client: GitHubClient, repository: str) -> dict[str, Any]:
    return {
        kind: (
            _optional_release(client, repository, tag)
            if kind == "market_cap"
            else get_release_metadata(client, repository, tag)
        )
        for kind, (tag, _) in DATASETS.items()
    }


def _remote_record(
    client: GitHubClient, metadata: Mapping[str, Any] | None, temporary: Path
) -> dict[str, Any] | None:
    if metadata is None:
        return None
    digest = metadata.get("digest")
    if isinstance(digest, str) and re.fullmatch(r"sha256:[0-9a-f]{64}", digest):
        return {"sha256": digest[7:], "size_bytes": metadata["size"]}
    path = temporary / "remote-asset"
    _download_temporary(client, metadata, path)
    record = _file_record(path)
    if record["size_bytes"] != metadata["size"]:
        raise RebuildPublicationError(f"Remote asset size differs: {metadata['name']}")
    return record


def _require_paused(client: GitHubClient, repository: str) -> None:
    url = f"{client.api_base}/repos/{quote(repository, safe='/')}/actions/workflows/{WORKFLOW_NAME}"
    workflow = client.request_json("GET", url)
    if workflow.get("state") != "disabled_manually":
        raise RebuildPublicationError(
            "Pause the daily workflow manually before publishing or rolling back; "
            "it must report disabled_manually"
        )
    for status in ("in_progress", "queued", "waiting", "pending", "requested"):
        payload = client.request_json("GET", f"{url}/runs?status={status}&per_page=1")
        runs = payload.get("workflow_runs")
        if not isinstance(runs, list):
            raise RebuildPublicationError(
                "Unable to verify that daily workflow runs have stopped"
            )
        if any(run.get("status") != "completed" for run in runs):
            raise RebuildPublicationError(
                "Wait for all active daily workflow runs to finish"
            )


def _load_marker(
    client: GitHubClient, release: Mapping[str, Any], temporary: Path
) -> dict[str, Any] | None:
    asset = _release_asset_index(release).get(PUBLICATION_MARKER)
    if asset is None:
        return None
    path = temporary / "publication-marker.json"
    _download_temporary(client, asset, path)
    if path.stat().st_size != asset["size"] or (
        asset.get("digest") is not None
        and asset["digest"] != f"sha256:{calculate_sha256(path)}"
    ):
        raise RebuildPublicationError("Publication marker size/SHA mismatch")
    payload = json.loads(path.read_text(encoding="utf-8"))
    if (
        not isinstance(payload, dict)
        or payload.get("schema_version") != "rebuild_publication_v1"
    ):
        raise RebuildPublicationError("Unknown rebuild publication marker")
    return payload


def _target_files(
    rebuild_root: Path, data_root: Path, plan: Mapping[str, Any]
) -> tuple[dict[str, Any], dict[str, dict[str, Path]]]:
    manifests: dict[str, Any] = {}
    files: dict[str, dict[str, Path]] = {}
    for kind in ("prices", "rps"):
        root = rebuild_root / kind
        manifest_path = root / "manifest.json"
        manifest = _validated_manifest(
            kind, json.loads(manifest_path.read_text(encoding="utf-8"))
        )
        if (
            manifest.get("rebuild_id") != plan["rebuild_id"]
            or manifest.get("universe_sha256") != plan["new_universe_hash"]
            or manifest.get("latest_session") != plan["target_session"]
        ):
            raise RebuildPublicationError(
                f"Staging {kind} does not match the immutable rebuild plan"
            )
        require_runtime_identity(manifest, rebuild_root / "universe" / "universe.csv")
        require_runtime_identity(manifest, data_root / "universe" / "universe.csv")
        files[kind] = {}
        for asset in manifest["assets"].values():
            path = resolve_local_asset_path(root, asset["local_path"])
            if _file_record(path) != _asset_record(asset):
                raise RebuildPublicationError(
                    f"Staging {kind} asset size/hash mismatch: {path}"
                )
            files[kind][asset["asset_name"]] = path
        files[kind][DATASETS[kind][1]] = manifest_path
        manifests[kind] = manifest
    require_same_generation(manifests["prices"], manifests["rps"])
    return manifests, files


def _source_spec(
    client: GitHubClient,
    repository: str,
    plan: Mapping[str, Any],
    files: Mapping[str, Mapping[str, Path]],
    temporary: Path,
    backup_root: Path | None,
) -> dict[str, Any]:
    releases = _get_releases(client, repository)
    spec: dict[str, Any] = {
        "repository": repository,
        "plan_sha256": _json_digest(plan),
        "rebuild_id": plan["rebuild_id"],
        "target_session": plan["target_session"],
        "datasets": {},
        "target_identity": {
            key: json.loads(files["prices"][DATASETS["prices"][1]].read_text())[key]
            for key in (
                "rebuild_id",
                "universe_sha256",
                "universe_ticker_count",
                "latest_session",
            )
        },
    }
    for kind in DATASETS:
        source, manifest_path = _read_remote_manifest(
            client, releases[kind], kind, temporary
        )
        if source != plan["source_manifests"].get(kind):
            raise RebuildPublicationError(
                f"Remote {kind} changed from the rebuild plan baseline"
            )
        if source is not None and source["latest_session"] > plan["target_session"]:
            raise RebuildPublicationError(
                f"Remote {kind} is newer than the rebuilt target session"
            )
        source_files: dict[str, Any] = {}
        if manifest_path is not None:
            source_files[DATASETS[kind][1]] = _file_record(manifest_path)
        if source is not None:
            source_files.update(
                {
                    asset["asset_name"]: _asset_record(asset)
                    for asset in source["assets"].values()
                }
            )
        target_files = {
            name: _file_record(path) for name, path in files.get(kind, {}).items()
        }
        remote_assets = _release_asset_index(releases[kind]) if releases[kind] else {}
        collisions = (
            set(target_files).intersection(remote_assets).difference(source_files)
        )
        if collisions:
            raise RebuildPublicationError(
                f"Refusing to overwrite unmanaged {kind} assets: {sorted(collisions)}"
            )
        for name, record in source_files.items():
            if name not in remote_assets:
                raise RebuildPublicationError(
                    f"Missing committed remote {kind} asset: {name}"
                )
            # Backups always download bytes and check SHA, even if GitHub supplies
            # a digest. MarketCap is verified but never copied or mutated.
            path = temporary / "source-bytes"
            _download_temporary(client, remote_assets[name], path)
            if _file_record(path) != record:
                raise RebuildPublicationError(
                    f"Remote {kind} size/hash mismatch: {name}"
                )
            if backup_root is not None and kind != "market_cap":
                destination = backup_root / kind / name
                destination.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(path, destination)
                if _file_record(destination) != record:
                    raise RebuildPublicationError(
                        "Publication backup verification failed"
                    )
        spec["datasets"][kind] = {
            "source_manifest": source,
            "source": source_files,
            "target": target_files,
        }
    marker = _load_marker(client, releases["prices"], temporary)
    if marker is not None and marker.get("status") not in {"complete", "rolled_back"}:
        raise RebuildPublicationError(
            "Another unfinished rebuild publication owns the remote Releases"
        )
    spec["previous_marker"] = marker
    return spec


def _load_journal(
    path: Path, plan: Mapping[str, Any], repository: str
) -> dict[str, Any]:
    journal = json.loads(path.read_text(encoding="utf-8"))
    spec = journal["spec"]
    if journal.get("spec_sha256") != _json_digest(spec):
        raise RebuildPublicationError("Publication journal specification seal mismatch")
    if spec["plan_sha256"] != _json_digest(plan) or spec["repository"] != repository:
        raise RebuildPublicationError(
            "Publication journal belongs to another plan or repository"
        )
    return journal


def _save_journal(root: Path, journal: Mapping[str, Any]) -> None:
    write_json_atomically(root / JOURNAL_NAME, journal)


def _validate_backup(root: Path, journal: Mapping[str, Any]) -> None:
    for kind in ("prices", "rps"):
        for name, record in journal["spec"]["datasets"][kind]["source"].items():
            if _file_record(root / "remote_backup" / kind / name) != record:
                raise RebuildPublicationError(
                    "Old Release backup size/hash mismatch; operation stopped"
                )


@contextmanager
def _publication_lock(root: Path):
    root.mkdir(parents=True, exist_ok=True)
    with (root / ".publication.lock").open("a") as handle:
        try:
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RebuildPublicationError(
                "This rebuild publication is already running"
            ) from exc
        try:
            yield
        finally:
            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


def _marker(journal: Mapping[str, Any], status: str) -> dict[str, Any]:
    spec = journal["spec"]
    restored = status in {"rolling_back", "rolled_back"}
    side = "source" if restored else "target"
    manifest = spec["datasets"]["prices"]["source_manifest"] if restored else None
    identity = (manifest or {}) if restored else spec["target_identity"]
    return {
        "schema_version": "rebuild_publication_v1",
        "status": status,
        "publication_rebuild_id": spec["rebuild_id"],
        "spec_sha256": journal["spec_sha256"],
        "rebuild_id": identity.get("rebuild_id"),
        "universe_sha256": identity.get("universe_sha256"),
        "universe_ticker_count": identity.get("universe_ticker_count"),
        "target_session": identity.get("latest_session", spec["target_session"]),
        "manifest_sha256": {
            kind: spec["datasets"][kind][side].get(DATASETS[kind][1], {}).get("sha256")
            for kind in ("prices", "rps")
        },
    }


def _require_owned_marker(
    client: GitHubClient,
    release: Mapping[str, Any],
    journal: Mapping[str, Any],
    temporary: Path,
) -> dict[str, Any] | None:
    marker = _load_marker(client, release, temporary)
    allowed = [journal["spec"]["previous_marker"]]
    if journal.get("marker_intended"):
        allowed.extend(
            _marker(journal, status)
            for status in ("publishing", "complete", "rolling_back", "rolled_back")
        )
        if marker is None:
            return (
                None  # An intended DELETE/POST marker replacement may be interrupted.
            )
    if marker not in allowed:
        raise RebuildPublicationError(
            "Remote publication marker changed outside this journal"
        )
    return marker


def _validate_remote_state(
    client: GitHubClient,
    repository: str,
    journal: Mapping[str, Any],
    temporary: Path,
) -> dict[str, Any]:
    releases = _get_releases(client, repository)
    _require_owned_marker(client, releases["prices"], journal, temporary)
    cap_manifest, _ = _read_remote_manifest(
        client, releases["market_cap"], "market_cap", temporary
    )
    if cap_manifest != journal["spec"]["datasets"]["market_cap"]["source_manifest"]:
        raise RebuildPublicationError(
            "Remote MarketCap changed during the rebuild publication"
        )
    for kind, dataset in journal["spec"]["datasets"].items():
        assets = _release_asset_index(releases[kind]) if releases[kind] else {}
        for name in set(dataset["source"]) | set(dataset["target"]):
            key = f"{kind}:{name}"
            source = dataset["source"].get(name)
            target = dataset["target"].get(name)
            actual = _remote_record(client, assets.get(name), temporary)
            allowed = [source]
            if key in journal["publish_intended"]:
                allowed.append(target)
            # Uploads can fail between DELETE and POST during either publication
            # or rollback. Each direction records its own intention first.
            if (
                key in journal["publish_intended"]
                or key in journal["rollback_intended"]
            ):
                allowed.append(None)
            if actual not in allowed:
                raise RebuildPublicationError(
                    f"Remote {kind} asset changed outside this publication: {name}"
                )
    return releases


def _set_marker(
    client: GitHubClient,
    repository: str,
    root: Path,
    journal: dict[str, Any],
    status: str,
    temporary: Path,
) -> None:
    release = get_release_metadata(client, repository, DATASETS["prices"][0])
    _require_owned_marker(client, release, journal, temporary)
    journal["marker_intended"] = True
    _save_journal(root, journal)
    marker = _marker(journal, status)
    path = temporary / "new-publication-marker.json"
    write_json_atomically(path, marker)
    upload_release_asset(
        client,
        repository=repository,
        release=release,
        asset_name=PUBLICATION_MARKER,
        path=path,
    )
    release = get_release_metadata(client, repository, DATASETS["prices"][0])
    if _load_marker(client, release, temporary) != marker:
        raise RebuildPublicationError("Publication marker verification failed")


def _client(client: GitHubClient | None) -> GitHubClient:
    return client or GitHubClient(token=resolve_github_token())


def verify_remote_baseline(
    *,
    plan: Mapping[str, Any],
    repository: str = DEFAULT_REPOSITORY,
    client: GitHubClient | None = None,
    require_paused: bool = True,
) -> dict[str, Any]:
    """Read-only activation precondition against the plan's remote baseline."""
    github = _client(client)
    repository = resolve_repository(repository)
    if require_paused:
        _require_paused(github, repository)
    with tempfile.TemporaryDirectory(prefix="rebuild-baseline-") as temp:
        temporary = Path(temp)
        releases = _get_releases(github, repository)
        manifest_hashes: dict[str, str | None] = {}
        for kind in DATASETS:
            manifest, path = _read_remote_manifest(
                github, releases[kind], kind, temporary
            )
            if manifest != plan["source_manifests"].get(kind):
                raise RebuildPublicationError(
                    f"Remote {kind} changed from the rebuild plan baseline"
                )
            if manifest is None:
                manifest_hashes[kind] = None
                continue
            if manifest["latest_session"] > plan["target_session"]:
                raise RebuildPublicationError(
                    f"Remote {kind} is newer than the rebuilt target session"
                )
            assert path is not None
            manifest_hashes[kind] = calculate_sha256(path)
            assets = _release_asset_index(releases[kind])
            for asset in manifest["assets"].values():
                if _remote_record(
                    github, assets.get(asset["asset_name"]), temporary
                ) != _asset_record(asset):
                    raise RebuildPublicationError(
                        f"Remote {kind} size/hash mismatch: {asset['asset_name']}"
                    )
        marker = _load_marker(github, releases["prices"], temporary)
        if marker is not None and marker.get("status") not in {
            "complete",
            "rolled_back",
        }:
            raise RebuildPublicationError("An unfinished publication blocks activation")
        return {
            "success": True,
            "repository": repository,
            "target_session": plan["target_session"],
            "manifest_sha256": manifest_hashes,
            "workflow_paused_verified": require_paused,
        }


def publish_rebuild(
    *,
    rebuild_root: Path,
    data_root: Path,
    plan: Mapping[str, Any],
    repository: str = DEFAULT_REPOSITORY,
    confirm: bool = False,
    dry_run: bool = False,
    client: GitHubClient | None = None,
) -> dict[str, Any]:
    """Preview or publish a locally activated, fully validated staged rebuild."""
    if confirm and dry_run:
        raise ValueError("--confirm and --dry-run are mutually exclusive")
    repository = resolve_repository(repository)
    github = _client(client)
    _require_paused(github, repository)
    _manifests, files = _target_files(rebuild_root, data_root, plan)
    preview = not confirm
    if confirm and not github.token:
        raise RebuildPublicationError(
            "A GitHub token is required for confirmed publication"
        )
    with (
        _publication_lock(rebuild_root),
        tempfile.TemporaryDirectory(prefix="rebuild-publish-") as temp,
    ):
        temporary = Path(temp)
        journal_path = rebuild_root / JOURNAL_NAME
        if journal_path.exists():
            journal = _load_journal(journal_path, plan, repository)
            if journal["phase"] in {"rolling_back", "rolled_back"}:
                raise RebuildPublicationError(
                    "This publication was rolled back; create a new rebuild plan"
                )
            for kind, paths in files.items():
                if {
                    name: _file_record(path) for name, path in paths.items()
                } != journal["spec"]["datasets"][kind]["target"]:
                    raise RebuildPublicationError(
                        "Staging files changed after the publication journal was sealed"
                    )
            _validate_remote_state(github, repository, journal, temporary)
        else:
            spec = _source_spec(
                github,
                repository,
                plan,
                files,
                temporary,
                None if preview else rebuild_root / "remote_backup",
            )
            journal = {
                "spec": spec,
                "spec_sha256": _json_digest(spec),
                "phase": "prepared",
                "marker_intended": False,
                "publish_intended": [],
                "publish_completed": [],
                "rollback_intended": [],
                "rollback_completed": [],
            }
            if not preview:
                _save_journal(rebuild_root, journal)
        planned = {kind: list(paths) for kind, paths in files.items()}
        if preview:
            return {
                "success": True,
                "dry_run": True,
                "rebuild_id": plan["rebuild_id"],
                "planned_assets": planned,
                "phase": journal["phase"],
            }
        _validate_backup(rebuild_root, journal)
        journal["phase"] = "publishing"
        _save_journal(rebuild_root, journal)
        _set_marker(github, repository, rebuild_root, journal, "publishing", temporary)
        for kind, paths in files.items():
            _require_paused(github, repository)
            # Dictionary insertion order places the manifest after every managed asset.
            for name, path in paths.items():
                release = get_release_metadata(github, repository, DATASETS[kind][0])
                _require_owned_marker(
                    github,
                    get_release_metadata(github, repository, "marketData"),
                    journal,
                    temporary,
                )
                actual = _remote_record(
                    github, _release_asset_index(release).get(name), temporary
                )
                target = journal["spec"]["datasets"][kind]["target"][name]
                source = journal["spec"]["datasets"][kind]["source"].get(name)
                key = f"{kind}:{name}"
                if actual == target:
                    continue
                if actual != source and not (
                    actual is None and key in journal["publish_intended"]
                ):
                    raise RebuildPublicationError(
                        f"Concurrent remote change before uploading {kind}:{name}"
                    )
                if key not in journal["publish_intended"]:
                    journal["publish_intended"].append(key)
                _save_journal(rebuild_root, journal)
                upload_release_asset(
                    github,
                    repository=repository,
                    release=release,
                    asset_name=name,
                    path=path,
                )
                current = get_release_metadata(github, repository, DATASETS[kind][0])
                if (
                    _remote_record(
                        github, _release_asset_index(current).get(name), temporary
                    )
                    != target
                ):
                    raise RebuildPublicationError(
                        f"Uploaded asset SHA/size verification failed: {name}"
                    )
                journal["publish_completed"].append(key)
                _save_journal(rebuild_root, journal)
        releases = _validate_remote_state(github, repository, journal, temporary)
        for kind in ("prices", "rps"):
            for name, expected in journal["spec"]["datasets"][kind]["target"].items():
                if (
                    _remote_record(
                        github,
                        _release_asset_index(releases[kind]).get(name),
                        temporary,
                    )
                    != expected
                ):
                    raise RebuildPublicationError(
                        f"Remote target is incomplete: {kind}:{name}"
                    )
        _require_paused(github, repository)
        _set_marker(github, repository, rebuild_root, journal, "complete", temporary)
        readiness = check_daily_readiness(
            universe_path=data_root / "universe" / "universe.csv",
            repository=repository,
            client=github,
            verify_assets=True,
        )
        journal["phase"] = "complete"
        _save_journal(rebuild_root, journal)
        return {
            "success": True,
            "dry_run": False,
            "rebuild_id": plan["rebuild_id"],
            "phase": "complete",
            "daily_readiness": readiness,
            "journal": str(journal_path),
        }


def rollback_publication(
    *,
    rebuild_root: Path,
    data_root: Path,
    plan: Mapping[str, Any],
    repository: str = DEFAULT_REPOSITORY,
    confirm: bool = False,
    dry_run: bool = False,
    client: GitHubClient | None = None,
) -> dict[str, Any]:
    """Restore verified old Release bytes; keep daily/email markers untouched."""
    if confirm and dry_run:
        raise ValueError("--confirm and --dry-run are mutually exclusive")
    repository = resolve_repository(repository)
    github = _client(client)
    _require_paused(github, repository)
    with (
        _publication_lock(rebuild_root),
        tempfile.TemporaryDirectory(prefix="rebuild-rollback-") as temp,
    ):
        temporary = Path(temp)
        journal = _load_journal(rebuild_root / JOURNAL_NAME, plan, repository)
        _validate_remote_state(github, repository, journal, temporary)
        _validate_backup(rebuild_root, journal)
        if not confirm:
            return {
                "success": True,
                "dry_run": True,
                "rebuild_id": plan["rebuild_id"],
                "phase": journal["phase"],
            }
        if not github.token:
            raise RebuildPublicationError(
                "A GitHub token is required for confirmed rollback"
            )
        journal["phase"] = "rolling_back"
        _save_journal(rebuild_root, journal)
        _set_marker(
            github, repository, rebuild_root, journal, "rolling_back", temporary
        )
        for kind in ("prices", "rps"):
            _require_paused(github, repository)
            dataset = journal["spec"]["datasets"][kind]
            manifest_name = DATASETS[kind][1]
            names = sorted(
                (set(dataset["source"]) | set(dataset["target"])) - {manifest_name}
            )
            names.append(manifest_name)
            for name in names:
                release = get_release_metadata(github, repository, DATASETS[kind][0])
                _require_owned_marker(
                    github,
                    get_release_metadata(github, repository, "marketData"),
                    journal,
                    temporary,
                )
                metadata = _release_asset_index(release).get(name)
                actual = _remote_record(github, metadata, temporary)
                source = dataset["source"].get(name)
                target = dataset["target"].get(name)
                key = f"{kind}:{name}"
                if actual == source:
                    continue
                if actual != target and not (
                    actual is None
                    and (
                        key in journal["publish_intended"]
                        or key in journal["rollback_intended"]
                    )
                ):
                    raise RebuildPublicationError(
                        f"Concurrent remote change before rollback: {key}"
                    )
                if key not in journal["rollback_intended"]:
                    journal["rollback_intended"].append(key)
                _save_journal(rebuild_root, journal)
                if source is None:
                    if metadata is not None:
                        github.request_empty(
                            "DELETE",
                            f"{github.api_base}/repos/{quote(repository, safe='/')}/releases/assets/{metadata['id']}",
                        )
                else:
                    upload_release_asset(
                        github,
                        repository=repository,
                        release=release,
                        asset_name=name,
                        path=rebuild_root / "remote_backup" / kind / name,
                    )
                current = get_release_metadata(github, repository, DATASETS[kind][0])
                if (
                    _remote_record(
                        github, _release_asset_index(current).get(name), temporary
                    )
                    != source
                ):
                    raise RebuildPublicationError(
                        f"Rollback verification failed: {key}"
                    )
                journal["rollback_completed"].append(key)
                _save_journal(rebuild_root, journal)
        releases = _validate_remote_state(github, repository, journal, temporary)
        for kind in ("prices", "rps"):
            dataset = journal["spec"]["datasets"][kind]
            for name in set(dataset["source"]) | set(dataset["target"]):
                if _remote_record(
                    github, _release_asset_index(releases[kind]).get(name), temporary
                ) != dataset["source"].get(name):
                    raise RebuildPublicationError(
                        f"Rollback source is incomplete: {kind}:{name}"
                    )
        _require_paused(github, repository)
        _set_marker(github, repository, rebuild_root, journal, "rolled_back", temporary)
        journal["phase"] = "rolled_back"
        _save_journal(rebuild_root, journal)
        return {
            "success": True,
            "dry_run": False,
            "phase": "rolled_back",
            "rebuild_id": plan["rebuild_id"],
        }


def check_daily_readiness(
    *,
    universe_path: Path = DEFAULT_UNIVERSE,
    repository: str = DEFAULT_REPOSITORY,
    client: GitHubClient | None = None,
    verify_assets: bool = False,
) -> dict[str, Any]:
    """Read-only generation gate; same-generation daily advancement is allowed.

    Normal daily pulls retain their SHA checks. ``verify_assets=True`` also
    downloads assets without a GitHub digest, used after full publication.
    """
    github = _client(client)
    repository = resolve_repository(repository)
    with tempfile.TemporaryDirectory(prefix="rebuild-readiness-") as temp:
        temporary = Path(temp)
        releases = _get_releases(github, repository)
        manifests: dict[str, Any] = {}
        for kind in DATASETS:
            manifest, _ = _read_remote_manifest(github, releases[kind], kind, temporary)
            if manifest is None and kind != "market_cap":
                raise RebuildPublicationError(f"Missing remote {kind} dataset")
            manifests[kind] = manifest
            if manifest is None:
                continue
            for asset in manifest["assets"].values():
                metadata = _release_asset_index(releases[kind]).get(asset["asset_name"])
                if metadata is None or metadata["size"] != asset["size_bytes"]:
                    raise RebuildPublicationError(
                        f"Remote asset missing or wrong size: {asset['asset_name']}"
                    )
                if (verify_assets or metadata.get("digest") is not None) and (
                    _remote_record(github, metadata, temporary) != _asset_record(asset)
                ):
                    raise RebuildPublicationError(
                        f"Remote asset SHA mismatch: {asset['asset_name']}"
                    )
        require_same_generation(manifests["prices"], manifests["rps"])
        require_runtime_identity(manifests["prices"], universe_path)
        require_runtime_identity(manifests["rps"], universe_path)
        marker = _load_marker(github, releases["prices"], temporary)
        rebuild_id = manifests["prices"].get("rebuild_id")
        if marker is None:
            if rebuild_id is not None:
                raise RebuildPublicationError(
                    "Rebuilt dataset has no completed publication marker"
                )
        elif marker.get("status") not in {"complete", "rolled_back"}:
            raise RebuildPublicationError(
                "Universe rebuild publication is incomplete; daily update is blocked"
            )
        elif any(
            marker.get(key) != manifests["prices"].get(key)
            for key in ("rebuild_id", "universe_sha256", "universe_ticker_count")
        ):
            raise RebuildPublicationError(
                "Publication marker and current dataset generation differ"
            )
        elif any(
            manifests[kind]["latest_session"] < marker.get("target_session", "")
            for kind in ("prices", "rps")
        ):
            raise RebuildPublicationError(
                "Remote dataset regressed behind its completed rebuild"
            )
        return {
            "ready": True,
            "rebuild_id": rebuild_id,
            "prices_latest_session": manifests["prices"]["latest_session"],
            "rps_latest_session": manifests["rps"]["latest_session"],
            "market_cap_present": manifests["market_cap"] is not None,
        }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Read-only full-rebuild daily readiness gate."
    )
    parser.add_argument("command", choices=["check-daily-readiness"])
    parser.add_argument("--universe", type=Path, default=DEFAULT_UNIVERSE)
    parser.add_argument("--repository", default=DEFAULT_REPOSITORY)
    parser.add_argument("--result-json", type=Path)
    args = parser.parse_args(argv)
    try:
        result = check_daily_readiness(
            universe_path=args.universe, repository=args.repository
        )
        if args.result_json:
            write_json_atomically(args.result_json, result)
        print(json.dumps(result, indent=2, sort_keys=True))
    except (OSError, ValueError, ReleaseStorageError) as exc:
        parser.exit(1, f"Daily dataset readiness failed: {exc}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
