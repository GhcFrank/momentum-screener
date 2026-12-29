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
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any

import exchange_calendars as xcals
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import yfinance as yf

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


class HistoryCompletenessError(RebuildError):
    def __init__(self, tickers: Sequence[str], truncated: Sequence[str]):
        self.truncated = tuple(truncated)
        super().__init__(
            f"History completeness needs review for {list(tickers)}; see reports/history_coverage.json"
        )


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


def _check_baseline(data_root: Path, plan: Mapping[str, Any]) -> None:
    if _snapshot(data_root) != plan["source_snapshot"]:
        raise RebuildError(
            "Official inputs changed after plan; pull/review the current baseline and create a new plan"
        )


def _evidence(path: Path | None, *, status: str) -> dict[str, dict[str, Any]]:
    if path is None:
        return {}
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, list):
        raise RebuildError("Evidence must be a JSON array")
    result = {}
    for item in payload:
        if not isinstance(item, dict):
            raise RebuildError("Each evidence record must be an object")
        ticker = universe.normalize_ticker(item.get("ticker"))
        timestamp = datetime.fromisoformat(str(item.get("confirmed_at", "")))
        if (
            ticker is None
            or ticker in result
            or item.get("status") != status
            or not str(item.get("source_url", "")).startswith(("https://", "http://"))
            or not str(item.get("reason", "")).strip()
            or timestamp.utcoffset() is None
        ):
            raise RebuildError(
                "Evidence requires unique ticker, status, source_url, timezone-aware confirmed_at and reason"
            )
        result[ticker] = item
    return result


def plan_rebuild(
    *,
    data_root: Path = DEFAULT_DATA_ROOT,
    target_size: int = DISCOVERY_TARGET_SIZE,
    confirmed_delistings: Path | None = None,
    identity_decisions: Path | None = None,
    allow_large_removal: bool = False,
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
        baseline = _snapshot(data_root)
        timestamp = now or datetime.now(UTC)
        target = prices.determine_target_session(now=timestamp)
        for name, relative in DATASET_ROOTS.items():
            path = data_root / relative / "manifest.json"
            if (
                path.exists()
                and _json(path).get("latest_session", "") > target.isoformat()
            ):
                raise RebuildError(
                    f"Frozen target would be older than the official {name} dataset"
                )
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
        delisted = _evidence(confirmed_delistings, status="confirmed_delisted")
        decisions = _evidence(identity_decisions, status="same_security")
        if set(delisted) - set(old_tickers):
            raise RebuildError(
                "Delisting evidence references a ticker outside the original Universe"
            )
        if set(delisted) & (
            set(directory.records) | {item.ticker for item in candidates}
        ):
            raise RebuildError(
                "Confirmed-delisted evidence conflicts with a current listing; review it manually"
            )
        selected = {row.ticker: asdict(row) for row in candidates}
        old_by_ticker = {row["ticker"]: row for row in old}
        members = (set(old_tickers) | set(selected)) - set(delisted) - exclusions
        removed = set(old_tickers) - members
        if not members or (
            len(removed) > max(1, len(old_tickers) * 0.05) and not allow_large_removal
        ):
            raise RebuildError(
                "Large Universe reduction requires reviewed evidence/exclusions and --allow-large-removal"
            )
        retained_caps: Mapping[str, int] = {}
        cap_error = ""
        outside_top = sorted(members - set(selected))
        if outside_top:
            try:
                retained_caps = (cap_provider or universe.fetch_market_caps)(
                    outside_top
                )
            except Exception as exc:
                LOGGER.warning("Retained market caps unavailable", exc_info=True)
                cap_error = f"{type(exc).__name__}: {exc}"
        previous_audit_path = old_path.parent / "review/final_universe_audit.csv"
        previous_audit = (
            {row["ticker"]: row for row in _read_csv(previous_audit_path)}
            if previous_audit_path.exists()
            else {}
        )
        reviews: list[dict[str, Any]] = []
        rows: list[dict[str, Any]] = []
        for ticker in sorted(members):
            prior = old_by_ticker.get(ticker, {})
            candidate = selected.get(ticker, {})
            directory_record = directory.records.get(ticker)
            old_security = previous_audit.get(ticker, {}).get("security_name", "")
            changed_identity = bool(
                ticker in old_by_ticker
                and directory_record
                and old_security
                and old_security != directory_record.security_name
            )
            if (
                ticker in old_by_ticker
                and not old_security
                and candidate.get("company_name")
                and prior.get("company_name") != candidate["company_name"]
            ):
                changed_identity = True
            if (
                directory_record
                and ticker in old_by_ticker
                and (
                    directory_record.etf
                    or directory_record.test_issue
                    or universe.non_common_security_reason(
                        directory_record.security_name
                    )
                    or universe.adr_exclusion_reason(directory_record.security_name)
                )
            ):
                changed_identity = True
            if changed_identity:
                reviews.append(
                    {
                        "ticker": ticker,
                        "reason": "security_identity_changed",
                        "blocking": ticker not in decisions,
                        "detail": f"{old_security} -> {directory_record.security_name if directory_record else ''}",
                    }
                )
            if directory_record is None and ticker in old_by_ticker:
                reviews.append(
                    {
                        "ticker": ticker,
                        "reason": "listing_status_unconfirmed_retained",
                        "blocking": False,
                        "detail": "Directory absence alone is not delisting evidence",
                    }
                )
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
            if status != "current":
                reviews.append(
                    {
                        "ticker": ticker,
                        "reason": f"market_cap_{status}",
                        "blocking": False,
                        "detail": cap_error or "Retained outside discovery Top N",
                    }
                )
            rows.append(
                {
                    "ticker": ticker,
                    "company_name": candidate.get("company_name")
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
            qualified = (
                record is not None
                and not record.etf
                and not record.test_issue
                and record.listing_exchange in universe.ALLOWED_LISTING_EXCHANGES
                and universe.non_common_security_reason(record.security_name) is None
                and universe.adr_exclusion_reason(record.security_name) is None
            )
            audit.append(
                {
                    **row,
                    "security_name": record.security_name
                    if record
                    else previous_audit.get(ticker, {}).get("security_name", ""),
                    "listing_exchange": record.listing_exchange if record else "",
                    "etf": "Y" if record and record.etf else "N",
                    "test_issue": "Y" if record and record.test_issue else "N",
                    "membership_reason": "retained"
                    if ticker in old_by_ticker
                    else "added",
                    "listing_evidence": "current_directory"
                    if qualified
                    else "previous_universe_review",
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
        write_json_atomically(root / "universe/dataset_identity.json", identity)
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
                        "reason": "confirmed_delisted"
                        if ticker in delisted
                        else "manual_exclusion"
                        if ticker in exclusions
                        else name,
                    }
                    for ticker in sorted(tickers)
                ],
                ("ticker", "reason"),
            )
        _write_csv(
            root / "plan/review_required.csv",
            reviews,
            ("ticker", "reason", "blocking", "detail"),
        )
        for name in (
            "added_tickers.csv",
            "removed_tickers.csv",
            "retained_tickers.csv",
            "review_required.csv",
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
        write_json_atomically(
            root / "plan/evidence.json",
            {"confirmed_delistings": delisted, "identity_decisions": decisions},
        )
        plan = {
            "schema_version": "universe_full_rebuild_v1",
            "rebuild_id": rebuild_id,
            "created_at": timestamp.isoformat(),
            "target_session": target.isoformat(),
            "requested_start": DEFAULT_BACKFILL_START.isoformat(),
            "discovery_target_size": target_size,
            "current_universe_size": len(old_tickers),
            "candidate_count": len(candidates),
            "retained_count": len(members & set(old_tickers)),
            "added_count": len(members - set(old_tickers)),
            "confirmed_delisted_count": len(delisted),
            "manual_excluded_count": len(
                (set(old_tickers) | set(selected)) & exclusions
            ),
            "review_required_count": len({row["ticker"] for row in reviews}),
            "blocking_review_count": sum(row["blocking"] for row in reviews),
            "final_universe_size": len(members),
            "old_universe_hash": membership_sha256(old_tickers),
            "new_universe_hash": identity["universe_sha256"],
            "source_snapshot": baseline,
            "source_manifests": {
                name: _json(data_root / relative / "manifest.json")
                if (data_root / relative / "manifest.json").exists()
                else None
                for name, relative in DATASET_ROOTS.items()
            },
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
                "confirmed_delisted_count": plan["confirmed_delisted_count"],
                "manual_excluded_count": plan["manual_excluded_count"],
                "review_required_count": plan["review_required_count"],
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
        if _snapshot(data_root) != baseline:
            raise RebuildError(
                "Official inputs changed during discovery; create a fresh plan"
            )
        write_json_atomically(root / PLAN_NAME, plan)
        write_json_atomically(
            root / "state.json", {"rebuild_id": rebuild_id, "status": "planned"}
        )
        return {
            **{
                key: value
                for key, value in plan.items()
                if key not in {"source_snapshot", "source_manifests", "plan_files"}
            },
            "rebuild_root": str(root),
            "plan_path": str(root / PLAN_NAME),
        }


def _default_first_trade(ticker: str) -> date:
    value = yf.Ticker(ticker).get_history_metadata().get("firstTradeDate")
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        raise RebuildError(f"Cannot verify IPO history start for {ticker}")
    return datetime.fromtimestamp(value, tz=UTC).date()


def _price_coverage(
    root: Path, plan: Mapping[str, Any], first_trade_provider: Callable[[str], date]
) -> dict[str, Any]:
    facts: dict[str, list[Any]] = {}
    manifest = load_manifest(root / "prices/manifest.json")
    for key, asset in manifest["assets"].items():
        if not key.isdigit():
            continue
        frame = pq.read_table(
            resolve_local_asset_path(root / "prices", asset["local_path"]),
            columns=["date", "ticker"],
        ).to_pandas()
        for ticker, group in frame.groupby("ticker", sort=False):
            first, last, count = min(group["date"]), max(group["date"]), len(group)
            old = facts.get(ticker)
            facts[ticker] = (
                [min(first, old[0]), max(last, old[1]), count + old[2]]
                if old
                else [first, last, count]
            )
    covered = _read_csv(root / "prices/ticker_coverage.csv")
    prior = (
        _json(root / "reports/history_coverage.json")
        if (root / "reports/history_coverage.json").exists()
        else {}
    )
    prior = (
        prior.get("tickers", {})
        if prior.get("prices_manifest_sha256")
        == calculate_sha256(root / "prices/manifest.json")
        else {}
    )
    start = date.fromisoformat(plan["requested_start"])
    calendar = xcals.get_calendar("XNYS")
    first_session = calendar.date_to_session(
        pd.Timestamp(start), direction="next"
    ).date()
    report: dict[str, Any] = {
        "prices_manifest_sha256": calculate_sha256(root / "prices/manifest.json"),
        "tickers": {},
    }
    failures = []
    truncated = []
    for row in covered:
        ticker = row["ticker"]
        observed = facts.get(ticker)
        if observed is None or observed != [
            date.fromisoformat(row["first_date"]),
            date.fromisoformat(row["last_date"]),
            int(row["row_count"]),
        ]:
            raise RebuildError(
                f"Coverage metadata does not match actual Prices: {ticker}"
            )
        first, last, count = observed
        item = {
            "first_date": first.isoformat(),
            "last_date": last.isoformat(),
            "row_count": count,
            "status": "complete_requested_history",
        }
        if first > first_session + timedelta(days=4):
            try:
                listing_start = (
                    date.fromisoformat(prior[ticker]["listing_start"])
                    if ticker in prior and prior[ticker].get("listing_start")
                    else first_trade_provider(ticker)
                )
                expected = calendar.date_to_session(
                    pd.Timestamp(max(first_session, listing_start)), direction="next"
                ).date()
                if first > expected + timedelta(days=4):
                    truncated.append(ticker)
                    raise RebuildError(
                        f"History is truncated: first bar {first}, expected near {expected}"
                    )
                item.update(
                    status="normal_short_listing_history",
                    listing_start=listing_start.isoformat(),
                )
            except Exception as exc:
                LOGGER.warning(
                    "History completeness needs review for %s", ticker, exc_info=True
                )
                item.update(
                    status="unverified_or_truncated_history",
                    error=f"{type(exc).__name__}: {exc}",
                )
                failures.append(ticker)
        report["tickers"][ticker] = item
    report["passed"] = not failures
    write_json_atomically(root / "reports/history_coverage.json", report)
    if failures:
        raise HistoryCompletenessError(failures, truncated)
    return report


def _quarantine_truncated_batches(root: Path, tickers: Sequence[str]) -> None:
    """Preserve invalid responses and retry only their logical batches."""
    quarantine = root / "quarantine" / uuid.uuid4().hex
    quarantine.mkdir(parents=True)
    os.replace(root / "prices", quarantine / "prices")
    for state_path in (root / "price-downloads").glob("*/run_state.json"):
        state = _json(state_path)
        invalid = [
            key
            for key, entry in state["batches"].items()
            if set(entry["tickers"]) & set(tickers)
        ]
        for key in invalid:
            state["batches"].pop(key)
        state["completed_batches"] = [
            value
            for value in state["completed_batches"]
            if f"{value:04d}" not in invalid
        ]
        write_json_atomically(state_path, state)
        for key in invalid:
            batch_path = state_path.parent / f"batch_{key}.parquet"
            if batch_path.exists():
                os.replace(batch_path, quarantine / batch_path.name)


def run_rebuild(
    *,
    data_root: Path = DEFAULT_DATA_ROOT,
    rebuild_id: str | None = None,
    force_metadata: bool = False,
    download_func: Callable[..., Any] | None = None,
    metadata_provider: Callable[..., Any] | None = None,
    first_trade_provider: Callable[[str], date] = _default_first_trade,
    batch_size: int = prices.DEFAULT_BATCH_SIZE,
    pause_seconds: float = prices.DEFAULT_PAUSE_SECONDS,
) -> dict[str, Any]:
    with _lock(data_root):
        root = rebuild_directory(data_root, rebuild_id)
        plan = load_plan(root)
        _check_baseline(data_root, plan)
        if plan["blocking_review_count"]:
            raise RebuildError(
                "Resolve security identity reviews with evidence and generate a new plan before downloading"
            )
        state = {"rebuild_id": plan["rebuild_id"], "status": "running"}
        write_json_atomically(root / "state.json", state)
        target = date.fromisoformat(plan["target_session"])
        try:
            if not (root / "prices/manifest.json").is_file():
                prices.run_backfill(
                    universe_path=root / "universe/universe.csv",
                    start_date=DEFAULT_BACKFILL_START,
                    output_root=root / "prices",
                    staging_root=root / "price-downloads",
                    target_session=target,
                    rebuild_id=plan["rebuild_id"],
                    batch_size=batch_size,
                    pause_seconds=pause_seconds,
                    download_func=download_func,
                )
            prices.validate_backfill_dataset(
                root / "prices",
                universe_path=root / "universe/universe.csv",
                target_session=target,
                minimum_target_coverage=prices.DEFAULT_MINIMUM_TARGET_COVERAGE,
            )
            _price_coverage(root, plan, first_trade_provider)
            require_runtime_identity(
                load_manifest(root / "prices/manifest.json"),
                root / "universe/universe.csv",
            )
            if not (root / "rps/manifest.json").is_file():
                rps_storage.backfill_rps_history(
                    start_date=DEFAULT_BACKFILL_START,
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
            _check_baseline(data_root, plan)
            state.update(
                status="built",
                target_session=target.isoformat(),
                metadata=metadata_report,
            )
        except Exception as exc:
            if isinstance(exc, HistoryCompletenessError) and exc.truncated:
                _quarantine_truncated_batches(root, exc.truncated)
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
                "validation_required": True,
            },
        )
        return state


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
                    actual[column], expected[column], rtol=0, atol=1e-10, equal_nan=True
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
        for directory in ("universe", "prices", "rps")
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
    repository: str = DEFAULT_REPOSITORY,
    client: Any = None,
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
        _check_baseline(data_root, plan)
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
        from momentum_screener.rebuild_publication import verify_remote_baseline

        verify_remote_baseline(
            plan=plan, repository=repository, client=client, require_paused=True
        )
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
        write_json_atomically(
            archive / "signal-context.json",
            {
                "preserved_in_place": True,
                "old_generation": plan["source_manifests"]["prices"].get("rebuild_id")
                if plan["source_manifests"]["prices"]
                else None,
                "signal_store": str(data_root / "signals"),
            },
        )
        _check_baseline(data_root, plan)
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
            "activate",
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
        if command == "plan":
            child.add_argument("--target-size", type=int, default=DISCOVERY_TARGET_SIZE)
            child.add_argument("--confirmed-delistings", type=Path)
            child.add_argument("--identity-decisions", type=Path)
            child.add_argument("--allow-large-removal", action="store_true")
        if command == "run":
            child.add_argument("--force-metadata", action="store_true")
            child.add_argument(
                "--batch-size", type=int, default=prices.DEFAULT_BATCH_SIZE
            )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = vars(_parser().parse_args(argv))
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
                "plan": plan_rebuild,
                "run": run_rebuild,
                "validate": validate_rebuild,
                "activate": activate_rebuild,
                "publish": publish_rebuild,
                "rollback": rollback_rebuild,
            }
            result = handlers[command](**args)
        print(json.dumps(result, indent=2, default=str, sort_keys=True))
        return 0
    except Exception as exc:
        LOGGER.exception("Full rebuild operation failed")
        print(f"Full rebuild failed: {type(exc).__name__}: {exc}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
