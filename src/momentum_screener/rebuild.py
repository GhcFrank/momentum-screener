"""Manual, isolated full rebuilds. Daily jobs never discover a new Universe."""

from __future__ import annotations

import argparse
import csv
import fcntl
import io
import json
import logging
import os
import re
import shutil
import uuid
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import asdict
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

import exchange_calendars as xcals
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from momentum_screener import prices, rps_storage, universe
from momentum_screener.company_metadata import (
    load_company_metadata,
    refresh_company_metadata,
)
from momentum_screener.dataset_config import (
    DEFAULT_BACKFILL_START,
    DISCOVERY_TARGET_SIZE,
)
from momentum_screener.dataset_identity import (
    membership_sha256,
    require_runtime_identity,
    require_same_generation,
    universe_identity_fields,
)
from momentum_screener.market_cap_storage import validate_market_cap_dataset
from momentum_screener.storage_manifest import (
    calculate_sha256,
    load_manifest,
    replace_files_transactionally,
    resolve_local_asset_path,
    validate_managed_asset,
    write_json_atomically,
)

DEFAULT_DATA_ROOT = Path("data")
DEFAULT_REPOSITORY = "GhcFrank/momentum-screener"
PLAN_NAME = "plan/rebuild_plan.json"
MERGED_COLUMNS = (
    *universe.UNIVERSE_COLUMNS,
    "candidate_rank",
    "market_cap_status",
    "market_cap_as_of",
)
AUDIT_COLUMNS = (
    *MERGED_COLUMNS,
    "security_name",
    "listing_exchange",
    "etf",
    "test_issue",
    "membership_reason",
    "listing_evidence",
)
DATASET_ROOTS = {
    "prices": "processed/prices",
    "rps": "processed/rps",
    "market_cap": "processed/market_cap",
}
LOGGER = logging.getLogger(__name__)


class RebuildError(RuntimeError):
    """A rebuild cannot proceed without resolving the reported problem."""


def _json(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise RebuildError(f"Expected a JSON object: {path}")
    return payload


def _digest_json(payload: object) -> str:
    import hashlib

    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def _seal(payload: Mapping[str, Any]) -> dict[str, Any]:
    result = dict(payload)
    result.pop("sha256", None)
    return {**result, "sha256": _digest_json(result)}


def _check_seal(payload: Mapping[str, Any]) -> None:
    if payload.get("sha256") != _seal(payload)["sha256"]:
        raise RebuildError("Rebuild plan or transaction journal was modified")


def _write_csv(
    path: Path, rows: Sequence[Mapping[str, Any]], columns: Sequence[str]
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as destination:
        writer = csv.DictWriter(destination, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as source:
        return list(csv.DictReader(source))


def _file_hash(path: Path) -> str | None:
    return calculate_sha256(path) if path.is_file() else None


def _snapshot(data_root: Path) -> dict[str, str | None]:
    """Pin real source bytes, including metadata, exclusions and managed assets."""
    paths = {
        p
        for p in (data_root / "universe").rglob("*")
        if p.is_file()
        and not any(
            part.startswith(".") for part in p.relative_to(data_root / "universe").parts
        )
    }
    for relative in DATASET_ROOTS.values():
        root = data_root / relative
        manifest_path = root / "manifest.json"
        paths.add(manifest_path)
        if manifest_path.exists():
            for asset in _json(manifest_path).get("assets", {}).values():
                paths.add(resolve_local_asset_path(root, asset["local_path"]))
    return {
        str(path.relative_to(data_root)): _file_hash(path) for path in sorted(paths)
    }


@contextmanager
def _lock(data_root: Path) -> Iterator[None]:
    directory = data_root / "rebuild"
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / ".lock").open("a+") as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RebuildError("Another rebuild operation is running") from exc
        try:
            yield
        finally:
            fcntl.flock(handle, fcntl.LOCK_UN)


def rebuild_directory(data_root: Path, rebuild_id: str | None = None) -> Path:
    if rebuild_id is None:
        matches = sorted((data_root / "rebuild").glob(f"*/{PLAN_NAME}"))
        if len(matches) != 1:
            raise RebuildError(
                "Select an immutable plan with --rebuild-id; expected exactly one plan"
            )
        return matches[0].parent.parent
    if not re.fullmatch(
        r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}", rebuild_id
    ) or rebuild_id in {".", ".."}:
        raise RebuildError("Invalid rebuild_id")
    path = data_root / "rebuild" / rebuild_id
    if path.is_symlink():
        raise RebuildError("Rebuild directories must not be symbolic links")
    return path


def load_plan(root: Path) -> dict[str, Any]:
    plan = _json(root / PLAN_NAME)
    _check_seal(plan)
    if (
        plan.get("rebuild_id") != root.name
        or plan.get("schema_version") != "universe_full_rebuild_v1"
    ):
        raise RebuildError("Plan belongs to another rebuild")
    for relative, digest in plan["plan_files"].items():
        if _file_hash(resolve_local_asset_path(root, relative)) != digest:
            raise RebuildError(f"Immutable plan input changed: {relative}")
    return plan


def _check_not_older(data_root: Path, plan: Mapping[str, Any]) -> None:
    for name in ("prices", "rps"):
        path = data_root / DATASET_ROOTS[name] / "manifest.json"
        if (
            path.is_file()
            and _json(path).get("latest_session", "") > plan["target_session"]
        ):
            raise RebuildError(
                f"Official {name} advanced beyond {plan['target_session']}; "
                "create a new rebuild to avoid moving data backwards"
            )


def _validate_directory(
    directory: universe.SymbolDirectory, raw: Path | None, old_tickers: Sequence[str]
) -> None:
    if not directory.records or directory.raw_record_count < len(directory.records):
        raise RebuildError("Symbol Directory is empty or incomplete")
    if (
        len(old_tickers) >= 100
        and len(set(old_tickers) & set(directory.records)) < len(old_tickers) * 0.8
    ):
        raise RebuildError(
            "Symbol Directory unexpectedly omits over 20% of the old Universe; check the source files"
        )
    if raw is not None:
        for name, parser in (
            ("nasdaqlisted.txt", universe.parse_nasdaq_listed),
            ("otherlisted.txt", universe.parse_other_listed),
        ):
            text = (raw / name).read_text(encoding="utf-8-sig")
            if not text.rstrip().splitlines()[-1].startswith("File Creation Time:"):
                raise RebuildError(
                    f"Incomplete Symbol Directory: {name} has no creation footer"
                )
            if len({record.ticker for record in parser(text)}) < 1000:
                raise RebuildError(f"Symbol Directory {name} is unexpectedly small")


def plan_rebuild(
    *,
    data_root: Path = DEFAULT_DATA_ROOT,
    target_size: int = DISCOVERY_TARGET_SIZE,
    start: date = DEFAULT_BACKFILL_START,
    now: datetime | None = None,
    candidate_records: Sequence[object] | None = None,
    symbol_directory: universe.SymbolDirectory | None = None,
    screen_func: Callable[..., object] | None = None,
    cap_provider: Callable[[Sequence[str]], Mapping[str, int]] | None = None,
    directory_download_func: Callable[..., bytes] | None = None,
) -> dict[str, Any]:
    """Discover only in a new directory; the sealed plan is never rewritten."""
    if target_size <= 0:
        raise RebuildError("Discovery target size must be positive")
    with _lock(data_root):
        from momentum_screener.generation_context import (
            require_no_incomplete_activation,
        )

        require_no_incomplete_activation(data_root)
        old_path = data_root / "universe/universe.csv"
        old = _read_csv(old_path)
        old_tickers = prices.load_universe(old_path)
        baseline = _file_hash(old_path)
        timestamp = now or datetime.now(UTC)
        target = prices.determine_target_session(now=timestamp)
        if start > target:
            raise RebuildError("Start date is after the latest completed session")
        rebuild_id = (
            timestamp.astimezone(UTC).strftime("%Y%m%dT%H%M%SZ-")
            + uuid.uuid4().hex[:12]
        )
        root = rebuild_directory(data_root, rebuild_id)
        root.mkdir(parents=True, exist_ok=False)
        discovery = root / "plan/discovery"
        discovery.mkdir(parents=True)
        exclusions_path = old_path.parent / "exclude_tickers.txt"
        exclusions = universe.load_manual_exclusions(exclusions_path)
        destination_universe = root / "universe"
        destination_universe.mkdir()
        if exclusions_path.is_file():
            shutil.copy2(exclusions_path, destination_universe / exclusions_path.name)
        directory = symbol_directory or universe.download_symbol_directory(
            discovery / "raw", download_func=directory_download_func
        )
        _validate_directory(
            directory,
            discovery / "raw" if symbol_directory is None else None,
            old_tickers,
        )
        records = candidate_records
        if records is None:
            records = universe.fetch_screener_pages(
                universe.build_query(),
                symbol_directory=directory,
                target_size=target_size,
                manual_exclusions=exclusions,
                max_candidates=max(universe.DEFAULT_MAX_CANDIDATES, target_size * 3),
                screen_func=screen_func,
            ).records
        candidates, candidate_audit, processed = universe.build_universe(
            records,
            symbol_directory=directory,
            target_size=target_size,
            manual_exclusions=exclusions,
        )
        universe._write_universe_csv(discovery / "top_candidates.csv", candidates)
        universe._write_csv(
            discovery / "candidate_audit.csv",
            fieldnames=universe.FINAL_AUDIT_COLUMNS,
            rows=[asdict(item) for item in candidate_audit],
        )
        universe._write_csv(
            discovery / "excluded_securities.csv",
            fieldnames=universe.EXCLUDED_REVIEW_COLUMNS,
            rows=[asdict(item) for item in processed.excluded],
        )
        selected = {row.ticker: asdict(row) for row in candidates}
        old_by_ticker = {row["ticker"]: row for row in old}
        still_listed = set(old_tickers) & set(directory.records)
        members = (still_listed | set(selected)) - exclusions
        removed = set(old_tickers) - members
        if not members:
            raise RebuildError("The rebuilt Universe is empty")
        retained_caps: Mapping[str, int] = {}
        outside_top = sorted(members - set(selected))
        if outside_top:
            try:
                retained_caps = (cap_provider or universe.fetch_market_caps)(
                    outside_top
                )
            except Exception:
                LOGGER.warning("Retained market caps unavailable", exc_info=True)
        rows: list[dict[str, Any]] = []
        for ticker in sorted(members):
            prior = old_by_ticker.get(ticker, {})
            candidate = selected.get(ticker, {})
            cap = candidate.get("market_cap", retained_caps.get(ticker))
            if cap is not None and (
                isinstance(cap, bool) or not isinstance(cap, int) or cap <= 0
            ):
                cap = None
            status = (
                "current"
                if cap is not None
                else "stale"
                if prior.get("market_cap")
                else "missing"
            )
            cap_value = (
                cap
                if cap is not None
                else int(prior["market_cap"])
                if prior.get("market_cap")
                else None
            )
            rows.append(
                {
                    "ticker": ticker,
                    "company_name": candidate.get("company_name")
                    or directory.records[ticker].security_name
                    or prior.get("company_name")
                    or ticker,
                    "market_cap": cap_value,
                    "market_cap_rank": 0,
                    "candidate_rank": candidate.get("market_cap_rank", ""),
                    "market_cap_status": status,
                    "market_cap_as_of": timestamp.isoformat()
                    if status == "current"
                    else prior.get("market_cap_as_of", ""),
                }
            )
        rows.sort(key=lambda row: (-(row["market_cap"] or 0), row["ticker"]))
        audit = []
        for rank, row in enumerate(rows, 1):
            row["market_cap_rank"] = rank
            ticker = row["ticker"]
            record = directory.records.get(ticker)
            audit.append(
                {
                    **row,
                    "security_name": record.security_name,
                    "listing_exchange": record.listing_exchange if record else "",
                    "etf": "Y" if record and record.etf else "N",
                    "test_issue": "Y" if record and record.test_issue else "N",
                    "membership_reason": "retained"
                    if ticker in old_by_ticker
                    else "added",
                    "listing_evidence": "current_directory",
                }
            )
        _write_csv(root / "universe/universe.csv", rows, MERGED_COLUMNS)
        _write_csv(root / "plan/new_universe.csv", rows, MERGED_COLUMNS)
        _write_csv(
            root / "universe/review/final_universe_audit.csv", audit, AUDIT_COLUMNS
        )
        identity = universe_identity_fields(
            tuple(row["ticker"] for row in rows), rebuild_id=rebuild_id
        )
        write_json_atomically(
            root / "universe/dataset_identity.json",
            {**identity, "requested_start": start.isoformat()},
        )
        for name, tickers in {
            "added": members - set(old_tickers),
            "retained": members & set(old_tickers),
            "removed": removed,
        }.items():
            _write_csv(
                root / f"plan/{name}_tickers.csv",
                [
                    {
                        "ticker": ticker,
                        "reason": "manual_exclusion"
                        if ticker in exclusions
                        else "absent_from_current_directory"
                        if name == "removed"
                        else name,
                    }
                    for ticker in sorted(tickers)
                ],
                ("ticker", "reason"),
            )
        for name in (
            "added_tickers.csv",
            "removed_tickers.csv",
            "retained_tickers.csv",
        ):
            shutil.copy2(root / "plan" / name, root / "universe/review" / name)
        shutil.copy2(
            discovery / "excluded_securities.csv",
            root / "universe/review/excluded_securities.csv",
        )
        shutil.copy2(
            discovery / "candidate_audit.csv",
            root / "universe/review/candidate_audit.csv",
        )
        plan = {
            "schema_version": "universe_full_rebuild_v1",
            "rebuild_id": rebuild_id,
            "created_at": timestamp.isoformat(),
            "target_session": target.isoformat(),
            "requested_start": start.isoformat(),
            "discovery_target_size": target_size,
            "current_universe_size": len(old_tickers),
            "candidate_count": len(candidates),
            "retained_count": len(members & set(old_tickers)),
            "added_count": len(members - set(old_tickers)),
            "removed_count": len(removed),
            "manual_excluded_count": len(
                (set(old_tickers) | set(selected)) & exclusions
            ),
            "final_universe_size": len(members),
            "old_universe_hash": membership_sha256(old_tickers),
            "new_universe_hash": identity["universe_sha256"],
        }
        write_json_atomically(
            root / "universe/universe_build_report.json",
            {
                "schema_version": "full_rebuild_universe_v1",
                "validation_passed": True,
                "final_count": len(members),
                "discovery_target_size": target_size,
                "rebuild_id": rebuild_id,
                "target_session": target.isoformat(),
                "universe_sha256": identity["universe_sha256"],
                "added_count": plan["added_count"],
                "retained_count": plan["retained_count"],
                "removed_count": plan["removed_count"],
                "manual_excluded_count": plan["manual_excluded_count"],
            },
        )
        plan["plan_files"] = {
            str(p.relative_to(root)): calculate_sha256(p)
            for folder in (root / "plan", root / "universe")
            for p in sorted(folder.rglob("*"))
            if p.is_file()
        }
        plan = _seal(plan)
        universe.validate_universe_file(
            root / "universe/universe.csv", require_audit=True
        )
        if _file_hash(old_path) != baseline:
            raise RebuildError(
                "Official inputs changed during discovery; create a fresh plan"
            )
        write_json_atomically(root / PLAN_NAME, plan)
        write_json_atomically(
            root / "state.json", {"rebuild_id": rebuild_id, "status": "planned"}
        )
        return {
            **{key: value for key, value in plan.items() if key != "plan_files"},
            "rebuild_root": str(root),
            "plan_path": str(root / PLAN_NAME),
        }


def _price_coverage(root: Path, plan: Mapping[str, Any]) -> dict[str, Any]:
    report = {
        "passed": True,
        "requested_start": plan["requested_start"],
        "prices_manifest_sha256": calculate_sha256(root / "prices/manifest.json"),
        "tickers": {
            row["ticker"]: row for row in _read_csv(root / "prices/ticker_coverage.csv")
        },
    }
    write_json_atomically(root / "reports/history_coverage.json", report)
    return report


def _retry_prices(root: Path, plan: Mapping[str, Any]) -> None:
    """Discard incomplete assembled output; retain good batches from this rebuild."""
    target = plan["target_session"]
    retry = set()
    coverage = root / "prices/ticker_coverage.csv"
    if coverage.is_file():
        retry = {
            row["ticker"]
            for row in _read_csv(coverage)
            if row["status"] != "success" or row["last_date"] < target
        }
    for state_path in (root / "price-downloads").glob("*/run_state.json"):
        state = _json(state_path)
        invalid = {
            key
            for key, entry in state["batches"].items()
            if set(entry["tickers"]) & retry
        }
        for key in invalid:
            state["batches"].pop(key)
        state["completed_batches"] = [
            index
            for index in state["completed_batches"]
            if f"{index:04d}" not in invalid
        ]
        write_json_atomically(state_path, state)
    if (root / "prices").exists():
        os.replace(root / "prices", root / f".incomplete-prices-{uuid.uuid4().hex[:8]}")


HISTORICAL_STRATEGIES = (
    "monthly_reversal",
    "trend_reacceleration",
    "blue_diamond",
    "daily_watch_3",
    "blue_diamond_core",
    "daily_watch_3_core",
)


def _validate_signals(root: Path, plan: Mapping[str, Any]) -> dict[str, Any]:
    store = root / "signals/_generations" / plan["rebuild_id"]
    manifest = _json(store / "manifest.json")
    inputs = {
        name: calculate_sha256(root / name / "manifest.json")
        for name in ("prices", "rps")
    }
    if (
        manifest.get("rebuild_id") != plan["rebuild_id"]
        or manifest.get("inputs") != inputs
        or set(manifest.get("strategies", {})) != set(HISTORICAL_STRATEGIES)
        or not manifest.get("files")
        or any(
            _file_hash(store / name) != digest
            for name, digest in manifest["files"].items()
        )
    ):
        raise RebuildError(
            "Historical Signals are missing, stale or belong to another rebuild"
        )
    return manifest


def _build_signals(
    root: Path, data_root: Path, plan: Mapping[str, Any]
) -> dict[str, Any]:
    from momentum_screener.generation_context import generation_signal_root
    from momentum_screener.historical_screening import run_historical_screening
    from momentum_screener.signal_store import export_signal_csv, get_signal_calendar

    store = generation_signal_root(root / "signals", plan)
    inputs = {
        name: calculate_sha256(root / name / "manifest.json")
        for name in ("prices", "rps")
    }
    manifest_path = store / "manifest.json"
    if manifest_path.is_file():
        previous = _json(manifest_path)
        if previous.get("inputs") == inputs and all(
            _file_hash(store / name) == digest
            for name, digest in previous["files"].items()
        ):
            return previous
    run_historical_screening(
        plan["requested_start"],
        plan["target_session"],
        strategies=HISTORICAL_STRATEGIES,
        output_store=root / "signals",
        prices_root=root / "prices",
        rps_root=root / "rps",
        universe_path=root / "universe/universe.csv",
        market_cap_root=data_root / "processed/market_cap",
        allow_missing_market_cap=True,
    )
    calendar = get_signal_calendar(
        plan["requested_start"], plan["target_session"], root=store
    )
    summaries = {}
    for strategy in HISTORICAL_STRATEGIES:
        count = export_signal_csv(
            store / "csv" / f"{strategy}_signals.csv",
            plan["requested_start"],
            plan["target_session"],
            strategies=(strategy,),
            root=store,
        )
        coverage = calendar.loc[calendar["strategy_id"].eq(strategy)]
        latest = coverage.loc[
            coverage["session"].astype(str).eq(plan["target_session"]), "signal_count"
        ]
        summaries[strategy] = {
            "start": str(coverage["session"].min()),
            "end": str(coverage["session"].max()),
            "signals": count,
            "latest_signals": int(latest.sum()),
        }
    result = {
        "rebuild_id": plan["rebuild_id"],
        "inputs": inputs,
        "strategies": summaries,
        "files": {
            str(path.relative_to(store)): calculate_sha256(path)
            for path in sorted(store.rglob("*"))
            if path.is_file()
            and path != manifest_path
            and not any(part.startswith(".") for part in path.relative_to(store).parts)
        },
    }
    write_json_atomically(manifest_path, result)
    return result


def run_rebuild(
    *,
    data_root: Path = DEFAULT_DATA_ROOT,
    rebuild_id: str | None = None,
    force_metadata: bool = False,
    download_func: Callable[..., Any] | None = None,
    metadata_provider: Callable[..., Any] | None = None,
    batch_size: int = prices.DEFAULT_BATCH_SIZE,
    pause_seconds: float = prices.DEFAULT_PAUSE_SECONDS,
) -> dict[str, Any]:
    with _lock(data_root):
        root = rebuild_directory(data_root, rebuild_id)
        plan = load_plan(root)
        state = {"rebuild_id": plan["rebuild_id"], "status": "running"}
        write_json_atomically(root / "state.json", state)
        target = date.fromisoformat(plan["target_session"])
        LOGGER.info(
            "Rebuild %s: %d tickers, %s through %s, staging=%s",
            plan["rebuild_id"],
            plan["final_universe_size"],
            plan["requested_start"],
            target,
            root,
        )
        try:
            if (root / "prices").exists():
                try:
                    prices.validate_backfill_dataset(
                        root / "prices",
                        universe_path=root / "universe/universe.csv",
                        target_session=target,
                        minimum_target_coverage=prices.DEFAULT_MINIMUM_TARGET_COVERAGE,
                    )
                except (ValueError, OSError, RuntimeError):
                    _retry_prices(root, plan)
            if not (root / "prices/manifest.json").is_file():
                prices.run_backfill(
                    universe_path=root / "universe/universe.csv",
                    start_date=date.fromisoformat(plan["requested_start"]),
                    output_root=root / "prices",
                    staging_root=root / "price-downloads",
                    target_session=target,
                    rebuild_id=plan["rebuild_id"],
                    batch_size=batch_size,
                    pause_seconds=pause_seconds,
                    download_func=download_func,
                    minimum_ticker_coverage=prices.DEFAULT_MINIMUM_TARGET_COVERAGE,
                )
            prices.validate_backfill_dataset(
                root / "prices",
                universe_path=root / "universe/universe.csv",
                target_session=target,
                minimum_target_coverage=prices.DEFAULT_MINIMUM_TARGET_COVERAGE,
            )
            _price_coverage(root, plan)
            require_runtime_identity(
                load_manifest(root / "prices/manifest.json"),
                root / "universe/universe.csv",
            )
            source_prices = calculate_sha256(root / "prices/manifest.json")
            if (root / "rps/manifest.json").is_file() and _json(
                root / "rps/manifest.json"
            ).get("source_prices_sha256") != source_prices:
                os.replace(root / "rps", root / f".stale-rps-{uuid.uuid4().hex[:8]}")
            if not (root / "rps/manifest.json").is_file():
                rps_storage.backfill_rps_history(
                    start_date=date.fromisoformat(plan["requested_start"]),
                    end_date=target,
                    prices_root=root / "prices",
                    root=root / "rps",
                    universe_path=root / "universe/universe.csv",
                    rebuild_id=plan["rebuild_id"],
                )
            rps_storage.validate_rps_dataset(
                root / "rps", universe_path=root / "universe/universe.csv"
            )
            source_metadata = data_root / "universe/ticker_metadata.csv"
            output_metadata = root / "universe/ticker_metadata.csv"
            if source_metadata.exists() and not output_metadata.exists():
                shutil.copy2(source_metadata, output_metadata)
            metadata_kwargs: dict[str, Any] = (
                {"provider": metadata_provider} if metadata_provider else {}
            )
            try:
                metadata = refresh_company_metadata(
                    force=force_metadata,
                    universe_path=root / "universe/universe.csv",
                    output_path=output_metadata,
                    **metadata_kwargs,
                )
                metadata_report = {
                    key: str(value) if isinstance(value, Path) else value
                    for key, value in asdict(metadata).items()
                }
            except Exception as exc:
                LOGGER.warning("Company metadata refresh failed", exc_info=True)
                metadata_report = {
                    "warning": f"Metadata refresh failed, previous valid values retained: {type(exc).__name__}: {exc}"
                }
            write_json_atomically(root / "reports/metadata.json", metadata_report)
            _validate_market_cap(data_root)
            signals = _build_signals(root, data_root, plan)
            state.update(
                status="built",
                target_session=target.isoformat(),
                metadata=metadata_report,
            )
        except Exception as exc:
            state.update(
                status="failed",
                error=f"{type(exc).__name__}: {exc}",
                resume="Run the same rebuild_id; validated batch cache is retained",
            )
            write_json_atomically(root / "state.json", state)
            raise
        write_json_atomically(root / "state.json", state)
        left = load_manifest(root / "prices/manifest.json")
        right = rps_storage.load_rps_manifest(root / "rps")
        write_json_atomically(
            root / "reports/rebuild_summary.json",
            {
                **state,
                "universe_size": plan["final_universe_size"],
                "universe_sha256": plan["new_universe_hash"],
                "prices_rows": left["total_row_count"],
                "rps_rows": right["total_row_count"],
                "prices_partition_years": sorted(left["partition_row_counts"]),
                "rps_partition_years": sorted(right["partition_row_counts"]),
                "market_cap_history_preserved": True,
                "signals": signals["strategies"],
                "validation_required": True,
            },
        )
        return state


def full_rebuild(
    *,
    data_root: Path = DEFAULT_DATA_ROOT,
    rebuild_id: str | None = None,
    target_size: int = DISCOVERY_TARGET_SIZE,
    start: date = DEFAULT_BACKFILL_START,
    force_metadata: bool = False,
    batch_size: int = prices.DEFAULT_BATCH_SIZE,
    **providers: Any,
) -> dict[str, Any]:
    if rebuild_id is None:
        plan_keys = {
            "now",
            "candidate_records",
            "symbol_directory",
            "screen_func",
            "cap_provider",
            "directory_download_func",
        }
        result = plan_rebuild(
            data_root=data_root,
            target_size=target_size,
            start=start,
            **{key: providers.pop(key) for key in list(providers) if key in plan_keys},
        )
        rebuild_id = result["rebuild_id"]
    run_rebuild(
        data_root=data_root,
        rebuild_id=rebuild_id,
        force_metadata=force_metadata,
        batch_size=batch_size,
        **providers,
    )
    validation = validate_rebuild(data_root=data_root, rebuild_id=rebuild_id)
    root = rebuild_directory(data_root, rebuild_id)
    plan = load_plan(root)
    left = load_manifest(root / "prices/manifest.json")
    right = rps_storage.load_rps_manifest(root / "rps")
    summary = {
        "rebuild_id": rebuild_id,
        "rebuild_root": str(root),
        "universe": {
            "original_size": plan["current_universe_size"],
            "discovery_target_size": plan["discovery_target_size"],
            **{
                name: [
                    row["ticker"]
                    for row in _read_csv(root / f"plan/{name}_tickers.csv")
                ]
                for name in ("added", "removed", "retained")
            },
            "final_size": plan["final_universe_size"],
        },
        "prices": {
            "start": plan["requested_start"],
            "latest_session": left["latest_session"],
            "successful_tickers": left["successful_ticker_count"],
            "failed_tickers": left["failed_ticker_count"]
            + left["no_data_ticker_count"],
            "rows": left["total_row_count"],
        },
        "rps": {
            "lookbacks": [20, 50, 120, 250],
            "rows": right["total_row_count"],
            "latest_session": right["latest_session"],
        },
        "signals": _json(root / "signals/_generations" / rebuild_id / "manifest.json")[
            "strategies"
        ],
        "failed_tickers_path": str(root / "prices/download_failures.csv"),
        "validation_passed": validation["passed"],
        "validation_path": str(root / "reports/validation.json"),
        "activate": f"uv run python -m momentum_screener.rebuild activate --data-root {data_root} --rebuild-id {rebuild_id} --confirm",
        "publish": f"uv run python -m momentum_screener.rebuild publish --data-root {data_root} --rebuild-id {rebuild_id} --confirm",
    }
    write_json_atomically(root / "reports/rebuild_summary.json", summary)
    return summary


def _validate_market_cap(data_root: Path) -> dict[str, Any]:
    root = data_root / "processed/market_cap"
    if (root / "manifest.json").exists():
        return validate_market_cap_dataset(root)
    if root.exists() and any(root.rglob("*.parquet")):
        raise RebuildError(
            "MarketCap files without a manifest require recovery before rebuilding"
        )
    return {"status": "no_prior_observations", "preserved": True}


def _rps_spot_checks(root: Path, target: date) -> list[str]:
    from momentum_screener.rps import RPS_LOOKBACKS, calculate_rps_snapshot

    manifest = rps_storage.load_rps_manifest(root / "rps")
    checks: list[str] = []
    for year in sorted(manifest["partition_row_counts"]):
        frame = rps_storage.read_rps_history(
            root=root / "rps",
            start_date=date(int(year), 1, 1),
            end_date=min(date(int(year), 12, 31), target),
        )
        if frame.empty:
            continue
        session = max(frame["date"])
        actual = (
            frame.loc[frame["date"].eq(session)]
            .sort_values("ticker")
            .reset_index(drop=True)
        )
        expected = (
            calculate_rps_snapshot(
                session,
                prices_root=root / "prices",
                universe_path=root / "universe/universe.csv",
            )
            .reset_index(drop=True)
            .sort_values("ticker")
            .reset_index(drop=True)
        )
        if list(actual["ticker"]) != list(expected["ticker"]):
            raise RebuildError(
                f"Independent RPS check has different membership: {session}"
            )
        for lookback in RPS_LOOKBACKS:
            for column in (f"rps{lookback}", f"return_{lookback}"):
                if not np.allclose(
                    actual[column].replace(-1.0, np.nan)
                    if column.startswith("rps")
                    else actual[column],
                    expected[column].replace(-1.0, np.nan)
                    if column.startswith("rps")
                    else expected[column],
                    rtol=0,
                    atol=1e-10,
                    equal_nan=True,
                ):
                    raise RebuildError(
                        f"Independent full-cross-section RPS check failed: {session} {column}"
                    )
            if not actual[f"rps{lookback}_base_date"].equals(
                expected[f"rps{lookback}_base_date"]
            ):
                raise RebuildError(f"RPS base date mismatch: {session}")
        checks.append(session.isoformat())
    return checks


def _validate_staging(
    root: Path, data_root: Path, plan: Mapping[str, Any], *, signal_dry_run: bool = True
) -> dict[str, Any]:
    target = date.fromisoformat(plan["target_session"])
    universe_path = root / "universe/universe.csv"
    universe.validate_universe_file(universe_path, require_audit=True)
    accepted = prices.validate_backfill_dataset(
        root / "prices",
        universe_path=universe_path,
        target_session=target,
        minimum_target_coverage=prices.DEFAULT_MINIMUM_TARGET_COVERAGE,
    )
    price_manifest = load_manifest(root / "prices/manifest.json")
    rps_manifest = rps_storage.validate_rps_dataset(
        root / "rps", universe_path=universe_path
    )
    require_same_generation(price_manifest, rps_manifest)
    if rps_manifest.get("source_prices_sha256") != calculate_sha256(
        root / "prices/manifest.json"
    ):
        raise RebuildError(
            "RPS were calculated from different Prices; rerun this rebuild"
        )
    signals = _validate_signals(root, plan)
    if (
        price_manifest.get("rebuild_id") != plan["rebuild_id"]
        or price_manifest["universe_sha256"] != plan["new_universe_hash"]
    ):
        raise RebuildError("Staging belongs to another rebuild")
    if (
        price_manifest["latest_session"] != plan["target_session"]
        or rps_manifest["latest_session"] != plan["target_session"]
    ):
        raise RebuildError("Prices, RPS and plan must share the frozen target session")
    start = pd.Timestamp(plan["requested_start"])
    expected_sessions = [
        day.date()
        for day in xcals.get_calendar("XNYS").sessions_in_range(
            start, pd.Timestamp(target)
        )
    ]
    actual_sessions = set()
    for asset in rps_manifest["assets"].values():
        actual_sessions.update(
            pq.read_table(
                resolve_local_asset_path(root / "rps", asset["local_path"]),
                columns=["date"],
            )["date"].to_pylist()
        )
    if actual_sessions != set(expected_sessions):
        raise RebuildError(
            "Full RPS backfill is missing or has unexpected trading sessions"
        )
    coverage = _json(root / "reports/history_coverage.json")
    if not coverage.get("passed") or coverage.get(
        "prices_manifest_sha256"
    ) != calculate_sha256(root / "prices/manifest.json"):
        raise RebuildError(
            "Prices history completeness report is missing or stale; rerun this rebuild"
        )
    market_cap = _validate_market_cap(data_root)
    metadata = load_company_metadata(root / "universe/ticker_metadata.csv")
    active_metadata = metadata.loc[
        metadata["ticker"].isin(prices.load_universe(universe_path))
    ]
    checks = _rps_spot_checks(root, target)
    signal_report: Any = "not_requested"
    if signal_dry_run:
        from momentum_screener.daily_screening_notification import (
            run_daily_screening_notification,
        )

        stream = io.StringIO()
        result = run_daily_screening_notification(
            as_of_date=target,
            prices_root=root / "prices",
            rps_root=root / "rps",
            universe_path=universe_path,
            market_cap_root=data_root / "processed/market_cap",
            metadata_path=root / "universe/ticker_metadata.csv",
            signal_root=root / "reports/signal-preview",
            dry_run=True,
            preview_stream=stream,
            environ={},
        )
        (root / "reports").mkdir(exist_ok=True)
        (root / "reports/email-preview.txt").write_text(
            stream.getvalue(), encoding="utf-8"
        )
        signal_report = {
            key: str(value) if isinstance(value, (Path, date)) else value
            for key, value in asdict(result).items()
        }
    return {
        "passed": True,
        "rebuild_id": plan["rebuild_id"],
        "target_session": target.isoformat(),
        "universe_size": len(prices.load_universe(universe_path)),
        "prices_acceptance": accepted,
        "rps_rows": rps_manifest["total_row_count"],
        "rps_spot_check_sessions": checks,
        "market_cap_preserved": True,
        "market_cap_latest": market_cap.get("latest_session"),
        "metadata_rows": len(metadata),
        "metadata_coverage": {
            "sector_available": int(active_metadata["sector"].notna().sum()),
            "industry_available": int(active_metadata["industry"].notna().sum()),
            "active_universe_size": plan["final_universe_size"],
        },
        "historical_signals": signals["strategies"],
        "signals_and_email_dry_run": signal_report,
    }


def validate_rebuild(
    *, data_root: Path = DEFAULT_DATA_ROOT, rebuild_id: str | None = None
) -> dict[str, Any]:
    with _lock(data_root):
        root = rebuild_directory(data_root, rebuild_id)
        plan = load_plan(root)
        try:
            report = _validate_staging(root, data_root, plan)
        except Exception as exc:
            write_json_atomically(
                root / "reports/validation.json",
                {"passed": False, "error": f"{type(exc).__name__}: {exc}"},
            )
            raise
        report["artifact_hashes"] = _staging_files(root)
        write_json_atomically(root / "reports/validation.json", _seal(report))
        return report


def _staging_files(root: Path) -> dict[str, str]:
    return {
        str(path.relative_to(root)): calculate_sha256(path)
        for directory in ("universe", "prices", "rps", "signals")
        for path in sorted((root / directory).rglob("*"))
        if path.is_file()
        and not any(part.startswith(".") for part in path.relative_to(root).parts)
    }


def _require_validation(root: Path) -> None:
    report = _json(root / "reports/validation.json")
    _check_seal(report)
    if report.get("passed") is not True or report.get(
        "artifact_hashes"
    ) != _staging_files(root):
        raise RebuildError(
            "Staging validation is missing, failed or stale; run rebuild validate"
        )


def _activation_files(root: Path) -> dict[str, Path]:
    result = {}
    for source, destination in (
        ("universe", "universe"),
        ("prices", "processed/prices"),
        ("rps", "processed/rps"),
        ("signals", "signals"),
    ):
        for path in (root / source).rglob("*"):
            if path.is_file() and not any(
                part.startswith(".") for part in path.relative_to(root / source).parts
            ):
                result[str(Path(destination) / path.relative_to(root / source))] = path
    return result


def _restore_activation(data_root: Path, marker: Mapping[str, Any]) -> dict[str, Any]:
    _check_seal(marker)
    archive = data_root / marker["archive_relative"]
    for relative, item in marker["files"].items():
        current = _file_hash(data_root / relative)
        moved_to_transaction_backup = (
            current is None
            and item["old"] is not None
            and _file_hash(archive / "transaction" / relative) == item["old"]
        )
        if (
            current not in {item["old"], item["new"]}
            and not moved_to_transaction_backup
        ):
            raise RebuildError(f"Unknown concurrent changes block rollback: {relative}")
        if (
            item["old"] is not None
            and _file_hash(archive / "original" / relative) != item["old"]
        ):
            raise RebuildError(f"Rollback backup is missing or corrupt: {relative}")
    write_json_atomically(
        data_root / "rebuild/activation.json",
        _seal({**marker, "status": "rolling_back"}),
    )
    for relative, item in marker["files"].items():
        destination = data_root / relative
        if item["old"] is None:
            destination.unlink(missing_ok=True)
        else:
            destination.parent.mkdir(parents=True, exist_ok=True)
            temp = destination.with_name(destination.name + ".rebuild-restore")
            shutil.copy2(archive / "original" / relative, temp)
            os.replace(temp, destination)
    result = _seal({**marker, "status": "rolled_back"})
    write_json_atomically(data_root / "rebuild/activation.json", result)
    return {
        "status": "rolled_back",
        "rebuild_id": marker["rebuild_id"],
        "archive": str(archive),
    }


def activate_rebuild(
    *,
    data_root: Path = DEFAULT_DATA_ROOT,
    rebuild_id: str | None = None,
    confirm: bool = False,
    dry_run: bool = False,
) -> dict[str, Any]:
    if confirm and dry_run:
        raise RebuildError("--dry-run and --confirm are mutually exclusive")
    with _lock(data_root):
        root = rebuild_directory(data_root, rebuild_id)
        plan = load_plan(root)
        _require_validation(root)
        marker_path = data_root / "rebuild/activation.json"
        marker = _json(marker_path) if marker_path.exists() else None
        if marker and marker.get("status") in {
            "installing",
            "rolling_back",
            "incomplete",
        }:
            if marker.get("rebuild_id") != plan["rebuild_id"]:
                raise RebuildError(
                    "Recover the interrupted activation before starting another rebuild"
                )
            if not confirm:
                return {
                    "dry_run": True,
                    "recovery_required": True,
                    "rebuild_id": plan["rebuild_id"],
                }
            _restore_activation(data_root, marker)
        if (
            marker
            and marker.get("status") == "active"
            and marker.get("rebuild_id") == plan["rebuild_id"]
        ):
            _validate_active(data_root, plan, strict=False)
            return {"status": "already_active", "rebuild_id": plan["rebuild_id"]}
        _check_not_older(data_root, plan)
        _validate_staging(root, data_root, plan)
        incoming = _activation_files(root)
        obsolete = {
            str(path.relative_to(data_root))
            for directory in ("processed/prices", "processed/rps")
            for path in (data_root / directory).rglob("*.parquet")
            if str(path.relative_to(data_root)) not in incoming
        }
        result = {
            "dry_run": not confirm,
            "rebuild_id": plan["rebuild_id"],
            "replacement_files": sorted(incoming),
            "archived_obsolete_partitions": sorted(obsolete),
            "market_cap_preserved": True,
        }
        if not confirm:
            return result
        activation_snapshot = _snapshot(data_root)
        archive = data_root / "archive" / plan["rebuild_id"]
        if archive.exists():
            archive = (
                data_root / "archive" / f"{plan['rebuild_id']}-{uuid.uuid4().hex[:8]}"
            )
        archive.mkdir(parents=True, exist_ok=False)
        for directory in ("universe", "processed/prices", "processed/rps"):
            source = data_root / directory
            if source.exists():
                shutil.copytree(source, archive / "original" / directory)
        for relative in incoming:
            source = data_root / relative
            if relative.startswith("signals/") and source.is_file():
                backup = archive / "original" / relative
                backup.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(source, backup)
        write_json_atomically(
            archive / "signal-context.json",
            {
                "preserved_in_place": True,
                "old_generation": _json(
                    data_root / "processed/prices/manifest.json"
                ).get("rebuild_id")
                if (data_root / "processed/prices/manifest.json").is_file()
                else None,
                "signal_store": str(data_root / "signals"),
            },
        )
        _check_not_older(data_root, plan)
        if _snapshot(data_root) != activation_snapshot:
            raise RebuildError(
                "Official data changed while preparing activation; retry activation"
            )
        marker = _seal(
            {
                "status": "installing",
                "rebuild_id": plan["rebuild_id"],
                "archive_relative": str(archive.relative_to(data_root)),
                "files": {
                    relative: {
                        "old": _file_hash(data_root / relative),
                        "new": _file_hash(incoming[relative])
                        if relative in incoming
                        else None,
                    }
                    for relative in sorted(set(incoming) | obsolete)
                },
            }
        )
        write_json_atomically(marker_path, marker)
        install = root / f".install-{uuid.uuid4().hex}"
        for relative, source in incoming.items():
            target_path = install / relative
            target_path.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, target_path)
        try:
            for relative in obsolete:
                (data_root / relative).unlink()
            replace_files_transactionally(
                data_root,
                install,
                sorted(incoming),
                backup_root=archive / "transaction",
                validate_after=lambda: _validate_active(data_root, plan),
            )
        except Exception:
            _restore_activation(data_root, marker)
            raise
        finally:
            shutil.rmtree(install, ignore_errors=True)
        write_json_atomically(marker_path, _seal({**marker, "status": "active"}))
        write_json_atomically(
            root / "state.json",
            {
                "rebuild_id": plan["rebuild_id"],
                "status": "active",
                "archive": str(archive),
            },
        )
        return {**result, "status": "active", "archive": str(archive)}


def _validate_active(
    data_root: Path, plan: Mapping[str, Any], *, strict: bool = True
) -> None:
    path = data_root / "universe/universe.csv"
    universe.validate_universe_file(path, require_audit=True)
    left = load_manifest(data_root / "processed/prices/manifest.json")
    if strict:
        prices.validate_backfill_dataset(
            data_root / "processed/prices",
            universe_path=path,
            target_session=date.fromisoformat(plan["target_session"]),
            minimum_target_coverage=prices.DEFAULT_MINIMUM_TARGET_COVERAGE,
        )
    else:
        for key, asset in left["assets"].items():
            validate_managed_asset(
                resolve_local_asset_path(
                    data_root / "processed/prices", asset["local_path"]
                ),
                key=key,
                asset=asset,
            )
        prices.validate_complete_dataset(
            data_root / "processed/prices",
            start_date=date.fromisoformat(left["requested_start"]),
            end_exclusive=date.fromisoformat(left["requested_end_exclusive"]),
            tickers=prices.load_universe(path),
            expected_partition_counts=left["partition_row_counts"],
            expected_total_rows=left["total_row_count"],
        )
    right = rps_storage.validate_rps_dataset(
        data_root / "processed/rps", universe_path=path
    )
    require_runtime_identity(left, path)
    require_same_generation(left, right)
    if left.get("rebuild_id") != plan["rebuild_id"]:
        raise RebuildError("The selected rebuild is not active")
    _validate_market_cap(data_root)


def rollback_rebuild(
    *,
    data_root: Path = DEFAULT_DATA_ROOT,
    rebuild_id: str | None = None,
    confirm: bool = False,
    dry_run: bool = False,
) -> dict[str, Any]:
    if confirm and dry_run:
        raise RebuildError("--dry-run and --confirm are mutually exclusive")
    with _lock(data_root):
        marker = _json(data_root / "rebuild/activation.json")
        _check_seal(marker)
        if rebuild_id is not None and marker.get("rebuild_id") != rebuild_id:
            raise RebuildError("Activation belongs to another rebuild")
        if not confirm:
            return {
                "dry_run": True,
                "rebuild_id": marker["rebuild_id"],
                "archive_relative": marker["archive_relative"],
            }
        return _restore_activation(data_root, marker)


def publish_rebuild(
    *,
    data_root: Path = DEFAULT_DATA_ROOT,
    rebuild_id: str | None = None,
    confirm: bool = False,
    dry_run: bool = False,
    repository: str = DEFAULT_REPOSITORY,
    client: Any = None,
) -> dict[str, Any]:
    from momentum_screener.rebuild_publication import publish_rebuild as publish

    with _lock(data_root):
        root = rebuild_directory(data_root, rebuild_id)
        plan = load_plan(root)
        _require_validation(root)
        _validate_active(data_root, plan)
        if any(
            _file_hash(data_root / relative) != calculate_sha256(source)
            for relative, source in _activation_files(root).items()
            if relative != "universe/universe.csv"
        ):
            raise RebuildError(
                "Active data advanced or changed after activation; do not publish the frozen rebuild over daily updates"
            )
        return publish(
            rebuild_root=root,
            data_root=data_root,
            plan=plan,
            repository=repository,
            confirm=confirm,
            dry_run=dry_run,
            client=client,
        )


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for command in (
        "full",
        "plan",
        "run",
        "validate",
        "activate",
        "publish",
        "rollback",
        "rollback-publication",
        "check-readiness",
    ):
        child = commands.add_parser(command)
        child.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
        if command not in {"plan", "check-readiness"}:
            child.add_argument("--rebuild-id")
        if command in {"activate", "publish", "rollback", "rollback-publication"}:
            choice = child.add_mutually_exclusive_group()
            choice.add_argument("--dry-run", action="store_true")
            choice.add_argument("--confirm", action="store_true")
        if command in {
            "publish",
            "rollback-publication",
            "check-readiness",
        }:
            child.add_argument("--repository", default=DEFAULT_REPOSITORY)
        if command == "check-readiness":
            child.add_argument(
                "--verify-assets",
                action="store_true",
                help="Download and hash assets when GitHub supplies no digest",
            )
        if command in {"plan", "full"}:
            child.add_argument("--target-size", type=int, default=DISCOVERY_TARGET_SIZE)
            child.add_argument(
                "--start", type=date.fromisoformat, default=DEFAULT_BACKFILL_START
            )
        if command in {"run", "full"}:
            child.add_argument("--force-metadata", action="store_true")
            child.add_argument(
                "--batch-size", type=int, default=prices.DEFAULT_BATCH_SIZE
            )
    return parser


def _print_summary(summary: Mapping[str, Any]) -> None:
    print(f"Rebuild {summary['rebuild_id']} — validation passed")
    print(f"Data: {summary['rebuild_root']}")
    counts = summary["universe"]
    print(
        f"Universe: {counts['original_size']} original, Top {counts['discovery_target_size']} discovery, {counts['final_size']} final"
    )
    for name in ("added", "removed", "retained"):
        tickers = counts[name]
        sample = ", ".join(tickers[:12]) + (", ..." if len(tickers) > 12 else "")
        print(f"  {name}: {len(tickers)} ({sample or 'none'})")
        print(f"    {summary['rebuild_root']}/plan/{name}_tickers.csv")
    values = summary["prices"]
    print(
        f"Prices: {values['start']} .. {values['latest_session']}; {values['successful_tickers']} successful, {values['failed_tickers']} failed/no data; {values['rows']:,} rows"
    )
    values = summary["rps"]
    print(
        f"RPS {values['lookbacks']}: {values['rows']:,} rows; latest {values['latest_session']}"
    )
    for strategy, values in summary["signals"].items():
        print(
            f"Signals {strategy}: {values['start']} .. {values['end']}; {values['signals']:,} total; {values['latest_signals']} latest"
        )
    print(f"Failures: {summary['failed_tickers_path']}")
    print(f"Validation: {summary['validation_path']}")
    print(f"Activate: {summary['activate']}")
    print(f"Publish: {summary['publish']}")


def main(argv: Sequence[str] | None = None) -> int:
    args = vars(_parser().parse_args(argv))
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s"
    )
    command = args.pop("command")
    try:
        if command == "check-readiness":
            from momentum_screener.rebuild_publication import check_daily_readiness

            result = check_daily_readiness(
                universe_path=args.pop("data_root") / "universe/universe.csv", **args
            )
        elif command == "rollback-publication":
            from momentum_screener.rebuild_publication import rollback_publication

            data_root = args.pop("data_root")
            root = rebuild_directory(data_root, args.pop("rebuild_id"))
            with _lock(data_root):
                result = rollback_publication(
                    rebuild_root=root, data_root=data_root, plan=load_plan(root), **args
                )
        else:
            handlers: dict[str, Callable[..., dict[str, Any]]] = {
                "full": full_rebuild,
                "plan": plan_rebuild,
                "run": run_rebuild,
                "validate": validate_rebuild,
                "activate": activate_rebuild,
                "publish": publish_rebuild,
                "rollback": rollback_rebuild,
            }
            result = handlers[command](**args)
        if command == "full":
            _print_summary(result)
        else:
            print(json.dumps(result, indent=2, default=str, sort_keys=True))
        return 0
    except Exception as exc:
        LOGGER.exception("Full rebuild operation failed")
        print(f"Full rebuild failed: {type(exc).__name__}: {exc}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
