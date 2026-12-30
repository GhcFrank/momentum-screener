"""Isolated lifecycle checks, using real local writers and synthetic providers."""

from __future__ import annotations

import json
from dataclasses import replace
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

import exchange_calendars as xcals
import numpy as np
import pandas as pd
import pytest

from momentum_screener import prices, rebuild, rps_storage, universe
from momentum_screener.dataset_identity import (
    DatasetIdentityError,
    universe_identity_fields,
)
from momentum_screener.storage_manifest import write_json_atomically

NOW = datetime(2017, 5, 2, 2, tzinfo=UTC)


def seed(data: Path, tickers: tuple[str, ...] = ("AAA", "BBB")) -> None:
    path = data / "universe/universe.csv"
    path.parent.mkdir(parents=True)
    path.write_text(
        "ticker,company_name,market_cap,market_cap_rank\n"
        + "".join(
            f"{ticker},{ticker} Inc.,{2000 - index},{index + 1}\n"
            for index, ticker in enumerate(tickers)
        )
    )
    (path.parent / "exclude_tickers.txt").write_text("# manual exclusions\n")
    (data / "signals").mkdir()
    (data / "signals/old-research.csv").write_text("session,ticker\n2016-10-03,AAA\n")


def directory(tickers: tuple[str, ...]) -> universe.SymbolDirectory:
    return universe.SymbolDirectory(
        records={
            ticker: universe.SymbolDirectoryRecord(
                ticker,
                ticker,
                f"{ticker} Inc. - Common Stock",
                "NASDAQ",
                False,
                False,
                "Q",
                "N",
            )
            for ticker in tickers
        },
        raw_record_count=len(tickers),
    )


def records(tickers: tuple[str, ...]) -> list[dict[str, Any]]:
    return [
        {
            "symbol": ticker,
            "longName": f"{ticker} Inc.",
            "marketCap": 1000000000 - index * 100,
            "exchange": "NMS",
            "quoteType": "EQUITY",
        }
        for index, ticker in enumerate(tickers)
    ]


def make_plan(data: Path, **kwargs: Any) -> dict[str, Any]:
    return rebuild.plan_rebuild(
        data_root=data,
        target_size=2,
        now=NOW,
        candidate_records=records(("BBB", "CCC")),
        symbol_directory=directory(("AAA", "BBB", "CCC")),
        cap_provider=lambda tickers: {},
        **kwargs,
    )


def download(**kwargs: Any) -> pd.DataFrame:
    sessions = xcals.get_calendar("XNYS").sessions_in_range(
        pd.Timestamp(kwargs["start"]),
        pd.Timestamp(kwargs["end"]) - pd.Timedelta(days=1),
    )
    values = np.arange(len(sessions), dtype=float)
    result = {}
    for ticker in kwargs["tickers"]:
        offset = sum(map(ord, ticker))
        close = 20 + values * (0.01 + offset % 7 / 1000)
        result[ticker] = pd.DataFrame(
            {
                "Open": close,
                "High": close + 1,
                "Low": close - 1,
                "Close": close,
                "Adj Close": close,
                "Volume": np.full(len(sessions), 100000),
            },
            index=sessions,
        )
    return pd.concat(result, axis=1)


def build(data: Path) -> tuple[dict[str, Any], Path]:
    plan = make_plan(data)
    rebuild.run_rebuild(
        data_root=data,
        rebuild_id=plan["rebuild_id"],
        download_func=download,
        metadata_provider=lambda ticker: {
            "sector": "Technology",
            "industry": "Software",
        },
        pause_seconds=0,
    )
    return plan, Path(plan["rebuild_root"])


def test_plan_merge_isolated_keeps_old_missing_caps_and_rejects_mutated_inputs(
    tmp_path: Path,
) -> None:
    data = tmp_path / "data"
    seed(data)
    before = rebuild._snapshot(data)
    result = make_plan(data)
    root = Path(result["rebuild_root"])
    assert (
        result["final_universe_size"] == 3
        and result["added_count"] == 1
        and result["retained_count"] == 2
    )
    assert rebuild._snapshot(data) == before
    assert set(prices.load_universe(root / "universe/universe.csv")) == {
        "AAA",
        "BBB",
        "CCC",
    }
    rows = {
        row["ticker"]: row for row in rebuild._read_csv(root / "universe/universe.csv")
    }
    assert (
        rows["AAA"]["market_cap_status"] == "stale"
        and rows["AAA"]["candidate_rank"] == ""
    )
    with (root / "universe/universe.csv").open("a") as handle:
        handle.write("DDD,changed,1,4,,,\n")
    with pytest.raises(rebuild.RebuildError, match="Immutable"):
        rebuild.run_rebuild(
            data_root=data, rebuild_id=result["rebuild_id"], download_func=download
        )


def test_legacy_discovery_preview_cannot_overwrite_official_review(
    tmp_path: Path,
) -> None:
    data = tmp_path / "data"
    seed(data)
    review = data / "universe/review/final_universe_audit.csv"
    review.parent.mkdir()
    review.write_text("saved source evidence\n")
    manifest = data / "processed/prices/manifest.json"
    manifest.parent.mkdir(parents=True)
    manifest.write_text("{}")
    before = rebuild._snapshot(data)
    with pytest.raises(universe.UniverseBuildError, match="rebuild plan"):
        universe.run_build(
            output_path=data / "universe/preview.csv",
            target_size=2,
            screen_func=lambda **kwargs: pytest.fail("Provider must not be called"),
        )
    assert rebuild._snapshot(data) == before
    assert not (data / "universe/preview.csv").exists()


def test_membership_uses_directory_and_exclusions_without_identity_reviews(
    tmp_path: Path,
) -> None:
    data = tmp_path / "data"
    seed(data, ("AAA", "BBB", "DDD", "GONE"))
    (data / "universe/exclude_tickers.txt").write_text("DDD\n")
    listings = directory(("AAA", "BBB", "CCC", "DDD"))
    listings.records["AAA"] = replace(
        listings.records["AAA"],
        security_name="Renamed & Reorganized, Inc. Class A",
        listing_exchange="Texas Stock Exchange",
    )
    result = rebuild.plan_rebuild(
        data_root=data,
        target_size=2,
        now=NOW,
        candidate_records=records(("BBB", "CCC")),
        symbol_directory=listings,
        cap_provider=lambda tickers: {},
    )
    root = Path(result["rebuild_root"])
    assert set(prices.load_universe(root / "universe/universe.csv")) == {
        "AAA",
        "BBB",
        "CCC",
    }
    assert result["removed_count"] == 2 and result["manual_excluded_count"] == 1
    assert universe.validate_universe_file(root / "universe/universe.csv")["rows"] == 3
    removed = {
        row["ticker"]: row["reason"]
        for row in rebuild._read_csv(root / "plan/removed_tickers.csv")
    }
    assert removed == {
        "GONE": "absent_from_current_directory",
        "DDD": "manual_exclusion",
    }
    assert not (root / "plan/review_required.csv").exists()


def test_downloaded_directory_must_be_complete(tmp_path: Path) -> None:
    data = tmp_path / "data"
    seed(data)
    before = rebuild._snapshot(data)

    def truncated(url: str, timeout: float) -> bytes:
        if "nasdaqlisted" in url:
            return b"Symbol|Security Name|Market Category|Test Issue|Financial Status|Round Lot Size|ETF|NextShares\nAAA|AAA Common Stock|Q|N|N|100|N|N\n"
        return b"ACT Symbol|Security Name|Exchange|CQS Symbol|ETF|Round Lot Size|Test Issue|NASDAQ Symbol\nBBB|BBB Common Stock|F|BBB|N|100|N|BBB\n"

    with pytest.raises(rebuild.RebuildError, match="Incomplete Symbol Directory"):
        rebuild.plan_rebuild(
            data_root=data,
            now=NOW,
            candidate_records=records(("AAA", "BBB")),
            target_size=2,
            directory_download_func=truncated,
        )
    assert rebuild._snapshot(data) == before
    assert universe._OTHER_EXCHANGE_NAMES["F"] == "Texas Stock Exchange"
    assert "Texas Stock Exchange" not in universe.ALLOWED_LISTING_EXCHANGES


def test_dynamic_size_2150_and_reordering_validate(tmp_path: Path) -> None:
    data = tmp_path / "data"
    old = tuple(f"S{index:04d}" for index in range(2000))
    candidates = old[150:] + tuple(f"N{index:04d}" for index in range(150))
    seed(data, old)
    result = rebuild.plan_rebuild(
        data_root=data,
        target_size=2000,
        now=NOW,
        candidate_records=records(candidates),
        symbol_directory=directory(tuple(set(old) | set(candidates))),
        cap_provider=lambda tickers: {},
    )
    path = Path(result["rebuild_root"]) / "universe/universe.csv"
    assert universe.validate_universe_file(path)["rows"] == 2150
    rows = rebuild._read_csv(path)
    rebuild._write_csv(path, list(reversed(rows)), rebuild.MERGED_COLUMNS)
    assert universe.validate_universe_file(path)["rows"] == 2150
    output = tmp_path / "prices-2150"
    prices.run_backfill(
        universe_path=path,
        output_root=output,
        staging_root=tmp_path / "batches-2150",
        rebuild_id=result["rebuild_id"],
        target_session=date(2016, 1, 4),
        now=datetime(2016, 1, 5, tzinfo=UTC),
        download_func=download,
        pause_seconds=0,
    )
    accepted = prices.validate_backfill_dataset(
        output,
        universe_path=path,
        target_session=date(2016, 1, 4),
        minimum_target_coverage=1,
    )
    assert accepted["universe_ticker_count"] == 2150
    from momentum_screener.rps import calculate_rps_snapshot

    snapshot = calculate_rps_snapshot(
        date(2016, 1, 4), prices_root=output, universe_path=path
    )
    root = tmp_path / "rps-2150"
    rps_storage.persist_rps_snapshot(snapshot, root=root, universe_path=path)
    assert (
        rps_storage.validate_rps_dataset(root, universe_path=path)["total_row_count"]
        == 2150
    )


def test_download_failure_resumes_valid_batches_and_never_touches_official_data(
    tmp_path: Path,
) -> None:
    data = tmp_path / "data"
    seed(data)
    plan = make_plan(data)
    before = rebuild._snapshot(data)
    calls = []

    def flaky(**kwargs: Any) -> pd.DataFrame:
        calls.extend(kwargs["tickers"])
        if "CCC" in kwargs["tickers"]:
            raise TimeoutError("temporary provider failure")
        return download(**kwargs)

    with pytest.raises(prices.BackfillIncompleteError):
        rebuild.run_rebuild(
            data_root=data,
            rebuild_id=plan["rebuild_id"],
            download_func=flaky,
            batch_size=1,
            pause_seconds=0,
        )
    assert rebuild._snapshot(data) == before
    calls.clear()

    def healthy(**kwargs: Any) -> pd.DataFrame:
        calls.extend(kwargs["tickers"])
        return download(**kwargs)

    result = rebuild.run_rebuild(
        data_root=data,
        rebuild_id=plan["rebuild_id"],
        download_func=healthy,
        batch_size=1,
        pause_seconds=0,
        metadata_provider=lambda ticker: {},
    )
    assert result["status"] == "built" and calls == ["CCC"]
    assert rebuild._snapshot(data) == before


def test_full_staging_validate_activate_daily_and_rollback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    data = tmp_path / "data"
    seed(data)
    from momentum_screener.market_cap_storage import refresh_market_cap_snapshot

    prices.run_backfill(
        universe_path=data / "universe/universe.csv",
        output_root=data / "processed/prices",
        staging_root=tmp_path / "old-downloads",
        target_session=date(2017, 5, 1),
        now=NOW,
        download_func=download,
        pause_seconds=0,
    )
    rps_storage.backfill_rps_history(
        prices_root=data / "processed/prices",
        root=data / "processed/rps",
        universe_path=data / "universe/universe.csv",
    )
    refresh_market_cap_snapshot(
        prices_root=data / "processed/prices",
        root=data / "processed/market_cap",
        universe_path=data / "universe/universe.csv",
        now=NOW,
        fetch_func=lambda tickers: {ticker: 10000 for ticker in tickers},
    )
    cap_path = data / "processed/market_cap/daily/year=2017/market_cap.parquet"
    cap_bytes = cap_path.read_bytes()
    before = rebuild._snapshot(data)
    original_signals = (data / "signals/old-research.csv").read_bytes()
    plan, root = build(data)
    assert rebuild._snapshot(data) == before
    report = rebuild.validate_rebuild(data_root=data, rebuild_id=plan["rebuild_id"])
    assert report["passed"] and len(report["rps_spot_check_sessions"]) == 2
    assert (
        json.loads((root / "reports/rebuild_summary.json").read_text())["status"]
        == "built"
    )
    assert report["metadata_coverage"]["active_universe_size"] == 3
    assert (root / "reports/email-preview.txt").stat().st_size > 0
    assert rebuild.activate_rebuild(data_root=data, rebuild_id=plan["rebuild_id"])[
        "dry_run"
    ]
    assert rebuild._snapshot(data) == before
    active = rebuild.activate_rebuild(
        data_root=data, rebuild_id=plan["rebuild_id"], confirm=True
    )
    assert active["status"] == "active"
    assert cap_path.read_bytes() == cap_bytes
    formal = data / "processed/prices"
    result = prices.run_update(
        universe_path=data / "universe/universe.csv",
        prices_root=formal,
        target_date=date(2017, 5, 2),
        now=datetime(2017, 5, 3, tzinfo=UTC),
        download_func=download,
        pause_seconds=0,
    )
    assert result["local_update_success"]
    rps_storage.update_daily_rps(
        as_of_date=date(2017, 5, 2),
        prices_root=formal,
        root=data / "processed/rps",
        universe_path=data / "universe/universe.csv",
    )
    assert (
        json.loads((formal / "manifest.json").read_text())["rebuild_id"]
        == plan["rebuild_id"]
    )
    assert (data / "signals/old-research.csv").read_bytes() == original_signals
    with pytest.raises(rebuild.RebuildError, match="concurrent"):
        rebuild.rollback_rebuild(
            data_root=data, rebuild_id=plan["rebuild_id"], confirm=True
        )
    # Restore the frozen stage, then rollback demonstrates preservation of old inputs.
    for relative, source in rebuild._activation_files(root).items():
        target = data / relative
        target.write_bytes(source.read_bytes())
    assert (
        rebuild.rollback_rebuild(
            data_root=data, rebuild_id=plan["rebuild_id"], confirm=True
        )["status"]
        == "rolled_back"
    )
    assert rebuild._snapshot(data) == before
    assert cap_path.read_bytes() == cap_bytes
    assert (data / "signals/old-research.csv").read_bytes() == original_signals


def test_wrong_prices_generation_fails_rps_before_read(
    tmp_path: Path,
) -> None:
    data = tmp_path / "data"
    seed(data)
    plan, root = build(data)
    manifest_path = root / "prices/manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["rebuild_id"] = "wrong"
    write_json_atomically(manifest_path, manifest)
    with pytest.raises(
        (rps_storage.RpsStorageError, DatasetIdentityError), match="identity|generation"
    ):
        rps_storage.backfill_rps_history(
            prices_root=root / "prices",
            root=root / "wrong-rps",
            universe_path=root / "universe/universe.csv",
            rebuild_id=plan["rebuild_id"],
        )


def test_interrupted_activation_recovers_missing_destination_and_marker_blocks_readers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import momentum_screener.storage_manifest as storage
    from momentum_screener.generation_context import require_no_incomplete_activation

    data = tmp_path / "data"
    seed(data)
    plan, _root = build(data)
    rebuild.validate_rebuild(data_root=data, rebuild_id=plan["rebuild_id"])
    original = (data / "universe/universe.csv").read_bytes()
    real_replace = storage.os.replace

    def process_dies(source: Any, destination: Any) -> None:
        if Path(source).name == "universe.csv" and ".install-" in str(source):
            raise KeyboardInterrupt("simulated process death after old file moved")
        real_replace(source, destination)

    monkeypatch.setattr(storage.os, "replace", process_dies)
    with pytest.raises(KeyboardInterrupt):
        rebuild.activate_rebuild(
            data_root=data, rebuild_id=plan["rebuild_id"], confirm=True
        )
    with pytest.raises(DatasetIdentityError, match="Incomplete"):
        require_no_incomplete_activation(data)
    monkeypatch.setattr(storage.os, "replace", real_replace)
    rebuild.rollback_rebuild(
        data_root=data, rebuild_id=plan["rebuild_id"], confirm=True
    )
    assert (data / "universe/universe.csv").read_bytes() == original
    require_no_incomplete_activation(data)


def test_manifest_with_low_target_coverage_retries_only_incomplete_batch(
    tmp_path: Path,
) -> None:
    data = tmp_path / "data"
    seed(data)
    plan = make_plan(data)
    root = Path(plan["rebuild_root"])
    before = rebuild._snapshot(data)

    def stale(**kwargs: Any) -> pd.DataFrame:
        rows = download(**kwargs)
        return rows.iloc[:-1] if kwargs["tickers"] == ["CCC"] else rows

    arguments = {
        "data_root": data,
        "rebuild_id": plan["rebuild_id"],
        "batch_size": 1,
        "pause_seconds": 0,
        "metadata_provider": lambda ticker: {},
    }
    with pytest.raises(prices.DataValidationError, match="coverage"):
        rebuild.run_rebuild(download_func=stale, **arguments)
    assert (root / "prices/manifest.json").is_file()
    calls = []

    def complete(**kwargs: Any) -> pd.DataFrame:
        calls.extend(kwargs["tickers"])
        return download(**kwargs)

    summary = rebuild.full_rebuild(download_func=complete, **arguments)
    assert calls == ["CCC"] and summary["validation_passed"]
    assert rebuild._snapshot(data) == before


def test_full_allows_ipo_and_custom_start_without_old_data_or_github(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from momentum_screener.release_storage import GitHubClient, runtime_dataset_identity
    from momentum_screener.signal_ui import default_signal_path

    monkeypatch.setattr(
        GitHubClient,
        "__init__",
        lambda *args, **kwargs: pytest.fail("Local rebuild must be offline"),
    )
    data = tmp_path / "data"
    seed(data)
    before = rebuild._snapshot(data)

    def with_ipo(**kwargs: Any) -> pd.DataFrame:
        rows = download(**kwargs)
        rows.loc[rows.index[:-5], "CCC"] = np.nan
        return rows

    summary = rebuild.full_rebuild(
        data_root=data,
        target_size=2,
        start=date(2016, 5, 1),
        now=NOW,
        candidate_records=records(("BBB", "CCC")),
        symbol_directory=directory(("AAA", "BBB", "CCC")),
        cap_provider=lambda tickers: {},
        download_func=with_ipo,
        metadata_provider=lambda ticker: {},
        pause_seconds=0,
    )
    root = Path(summary["rebuild_root"])
    plan = rebuild.load_plan(root)
    assert summary["validation_passed"] and summary["universe"]["final_size"] == 3
    assert summary["prices"]["start"] == "2016-05-01"
    history = rps_storage.read_rps_history(
        root=root / "rps", start_date=date(2016, 5, 1), end_date=date(2017, 5, 1)
    )
    assert (
        history.loc[history["ticker"].eq("CCC"), ["rps20", "rps50", "rps120", "rps250"]]
        .isna()
        .all()
        .all()
    )
    for strategy in rebuild.HISTORICAL_STRATEGIES:
        csv_path = (
            root
            / "signals/_generations"
            / plan["rebuild_id"]
            / "csv"
            / f"{strategy}_signals.csv"
        )
        assert "signal_streak" in pd.read_csv(csv_path).columns
        assert summary["signals"][strategy]["end"] == plan["target_session"]
    assert rebuild._snapshot(data) == before
    advanced = data / "processed/prices/manifest.json"
    write_json_atomically(advanced, {"latest_session": "2017-05-02"})
    with pytest.raises(rebuild.RebuildError, match="advanced"):
        rebuild.activate_rebuild(
            data_root=data, rebuild_id=plan["rebuild_id"], confirm=True
        )
    advanced.unlink()
    rebuild.activate_rebuild(
        data_root=data, rebuild_id=plan["rebuild_id"], confirm=True
    )
    assert default_signal_path(
        prices_root=data / "processed/prices", signal_root=data / "signals"
    ).endswith(f"{plan['rebuild_id']}/csv")
    identity, _ = runtime_dataset_identity(universe_path=data / "universe/universe.csv")
    assert identity.requested_start == "2016-05-01"
    assert (data / "signals/old-research.csv").exists()
    # The normal daily updater accepts the configured start and retains this generation.
    assert prices.run_update(
        universe_path=data / "universe/universe.csv",
        prices_root=data / "processed/prices",
        target_date=date(2017, 5, 2),
        now=datetime(2017, 5, 3, tzinfo=UTC),
        download_func=with_ipo,
        pause_seconds=0,
    )["local_update_success"]
    rps_storage.update_daily_rps(
        as_of_date=date(2017, 5, 2),
        prices_root=data / "processed/prices",
        root=data / "processed/rps",
        universe_path=data / "universe/universe.csv",
    )
    latest = rps_storage.read_rps_snapshot(
        date(2017, 5, 2), root=data / "processed/rps"
    )
    assert (
        latest.loc[latest["ticker"].eq("CCC"), ["rps20", "rps50", "rps120", "rps250"]]
        .isna()
        .all()
        .all()
    )


def test_small_missing_ticker_fraction_is_reported_not_fabricated(
    tmp_path: Path,
) -> None:
    data = tmp_path / "data"
    tickers = tuple(f"S{index:02d}" for index in range(34))
    seed(data, tickers)

    def partly_empty(**kwargs: Any) -> pd.DataFrame:
        rows = download(**kwargs)
        return rows.drop(columns="S33", level=0, errors="ignore")

    path = data / "universe/universe.csv"
    root = tmp_path / "prices"
    manifest = prices.run_backfill(
        universe_path=path,
        start_date=date(2017, 4, 28),
        target_session=date(2017, 5, 1),
        now=NOW,
        output_root=root,
        staging_root=tmp_path / "batches",
        download_func=partly_empty,
        pause_seconds=0,
        minimum_ticker_coverage=0.97,
        max_retries=0,
    )
    report = prices.validate_backfill_dataset(
        root,
        universe_path=path,
        target_session=date(2017, 5, 1),
        minimum_target_coverage=0.97,
    )
    assert manifest["no_data_ticker_count"] == report["no_data_ticker_count"] == 1
    assert rebuild._read_csv(root / "download_failures.csv")[0]["ticker"] == "S33"


def test_same_universe_rebuild_changes_generation_without_changing_four_signals(
    tmp_path: Path,
) -> None:
    from momentum_screener.blue_diamond import screen_blue_diamond
    from momentum_screener.daily_watch_3 import screen_daily_watch_3
    from momentum_screener.monthly_reversal import screen_monthly_reversal
    from momentum_screener.trend_reacceleration import screen_trend_reacceleration

    data = tmp_path / "data"
    seed(data)
    plan, root = build(data)
    other = tmp_path / "other"
    other.mkdir()
    shutil = __import__("shutil")
    shutil.copytree(root / "universe", other / "universe")
    shutil.copytree(root / "prices", other / "prices")
    tickers = prices.load_universe(other / "universe/universe.csv")
    identity = universe_identity_fields(tickers, rebuild_id="second-generation")
    write_json_atomically(other / "universe/dataset_identity.json", identity)
    source = json.loads((other / "prices/manifest.json").read_text())
    write_json_atomically(other / "prices/manifest.json", {**source, **identity})
    rps_storage.backfill_rps_history(
        prices_root=other / "prices",
        root=other / "rps",
        universe_path=other / "universe/universe.csv",
        rebuild_id="second-generation",
    )
    for screen in (
        screen_monthly_reversal,
        screen_trend_reacceleration,
        screen_blue_diamond,
        screen_daily_watch_3,
    ):
        kwargs = (
            {
                "apply_turnover_filter": False,
                "market_cap_root": data / "processed/market_cap",
            }
            if screen in (screen_blue_diamond, screen_daily_watch_3)
            else {}
        )
        first = screen(
            plan["target_session"],
            prices_root=root / "prices",
            rps_root=root / "rps",
            universe_path=root / "universe/universe.csv",
            **kwargs,
        )
        second = screen(
            plan["target_session"],
            prices_root=other / "prices",
            rps_root=other / "rps",
            universe_path=other / "universe/universe.csv",
            **kwargs,
        )
        pd.testing.assert_frame_equal(first, second)
