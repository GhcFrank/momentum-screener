from __future__ import annotations

import json
from datetime import date
from pathlib import Path
from unittest.mock import Mock

import pandas as pd
import pytest

from momentum_screener import daily_screening_notification, daily_update, strategy_data
from momentum_screener import generation_context as context
from momentum_screener.dataset_identity import (
    DatasetIdentityError,
    universe_identity_fields,
)
from momentum_screener.local_price_data import LocalFile


@pytest.mark.parametrize(
    ("prices_generation", "rps_generation", "valid"),
    [
        (None, None, True),
        ("batch_1", "batch_1", True),
        ("batch_1", "batch_2", False),
        (None, "batch_1", False),
        ("batch_1", None, False),
    ],
)
def test_daily_pair_requires_same_membership_generation_and_runtime(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    prices_generation: str | None,
    rps_generation: str | None,
    valid: bool,
) -> None:
    universe = tmp_path / "universe.csv"
    universe.write_text("ticker\nBBB\nAAA\n", encoding="utf-8")
    price_identity = universe_identity_fields(
        ("BBB", "AAA"), rebuild_id=prices_generation
    )
    if prices_generation is not None:
        (tmp_path / "dataset_identity.json").write_text(json.dumps(price_identity))
    monkeypatch.setattr(context, "load_manifest", lambda path: price_identity)
    rps_root = tmp_path / "rps"
    rps_root.mkdir()
    (rps_root / "manifest.json").write_text(
        json.dumps(universe_identity_fields(("BBB", "AAA"), rebuild_id=rps_generation))
    )
    kwargs = {
        "universe_path": universe,
        "prices_root": tmp_path / "prices",
        "rps_root": rps_root,
    }
    if valid:
        prices, rps = context.validate_prices_rps_pair(**kwargs)
        assert prices.get("rebuild_id") == rps.get("rebuild_id")
    else:
        with pytest.raises(DatasetIdentityError):
            context.validate_prices_rps_pair(**kwargs)


def test_signal_generation_namespace_preserves_legacy_and_same_membership_batches(
    tmp_path: Path,
) -> None:
    root = tmp_path / "signals"
    root.mkdir()
    legacy = root / "research.csv"
    legacy.write_text("ticker\nAAA\n")
    first = universe_identity_fields(("AAA", "BBB"), rebuild_id="first")
    second = universe_identity_fields(("AAA", "BBB"), rebuild_id="second")
    first_root = context.generation_signal_root(root, first)
    second_root = context.generation_signal_root(root, second)
    assert first_root != second_root != root
    assert context.generation_signal_root(first_root, first) == first_root
    assert context.generation_signal_root(root, {}) == root
    assert context.generation_fingerprint(first) != context.generation_fingerprint(
        second
    )
    assert legacy.read_text() == "ticker\nAAA\n"


def test_interrupted_activation_blocks_daily_before_downloader_or_email(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    data = tmp_path / "data"
    marker = data / "rebuild" / "activation.json"
    marker.parent.mkdir(parents=True)
    marker.write_text(json.dumps({"status": "installing"}))
    prices_root = data / "processed" / "prices"
    update = Mock(side_effect=AssertionError("must not start downloads"))
    smtp = Mock(side_effect=AssertionError("must not load email configuration"))
    monkeypatch.setattr(daily_update.prices, "run_update", update)
    monkeypatch.setattr(
        daily_screening_notification.SmtpEmailConfig, "from_environment", smtp
    )
    with pytest.raises(DatasetIdentityError, match="Incomplete"):
        daily_update.run_price_attempt(date(2026, 9, 3), prices_root=prices_root)
    with pytest.raises(DatasetIdentityError, match="Incomplete"):
        daily_screening_notification.run_daily_screening_notification(
            prices_root=prices_root
        )
    update.assert_not_called()
    smtp.assert_not_called()
    marker.write_text(json.dumps({"status": "rolled_back"}))
    context.require_no_incomplete_activation(data)


@pytest.mark.parametrize("cached_members", [("AAA",), ("AAA", "OUTSIDE")])
def test_partial_or_foreign_rps_cross_section_is_recomputed_whole(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    cached_members: tuple[str, ...],
) -> None:
    session = date(2026, 9, 3)
    source = pd.DataFrame({"date": session, "ticker": cached_members, "rps50": 99.0})
    calculated = pd.DataFrame(
        {"date": session, "ticker": ["AAA", "BBB"], "rps50": [50.0, 100.0]}
    )
    calculate = Mock(return_value=calculated)
    monkeypatch.setattr(strategy_data, "calculate_rps_snapshots", calculate)
    result = strategy_data.load_or_calculate_rps(
        (session,),
        lookbacks=(50,),
        universe=("AAA", "BBB"),
        rps_snapshots=source,
        rps_root=None,
        prices_root=tmp_path / "prices",
        result_tickers=("AAA",),
    )
    assert result["rps50"].tolist() == [50.0]
    assert calculate.call_args.kwargs["universe"] == ("AAA", "BBB")
    assert calculate.call_args.kwargs["result_tickers"] is None


@pytest.mark.parametrize("cached_generation", [None, "old"])
def test_full_but_wrong_generation_rps_injection_is_not_reused(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    cached_generation: str | None,
) -> None:
    session = date(2026, 9, 3)
    root = tmp_path / "prices"
    root.mkdir()
    (root / "manifest.json").write_text("{}")
    identity = universe_identity_fields(("AAA", "BBB"), rebuild_id="new")
    universe_path = tmp_path / "universe.csv"
    universe_path.write_text("ticker\nAAA\nBBB\n")
    (tmp_path / "dataset_identity.json").write_text(json.dumps(identity))
    monkeypatch.setattr(strategy_data, "load_manifest", lambda path: identity)
    source = pd.DataFrame({"date": session, "ticker": ["AAA", "BBB"], "rps50": 99.0})
    source.attrs["rebuild_id"] = cached_generation
    calculate = Mock(return_value=source.assign(rps50=[50.0, 100.0]))
    monkeypatch.setattr(strategy_data, "calculate_rps_snapshots", calculate)
    result = strategy_data.load_or_calculate_rps(
        (session,),
        lookbacks=(50,),
        universe=("AAA", "BBB"),
        rps_snapshots=source,
        rps_root=None,
        prices_root=root,
        universe_path=universe_path,
    )
    assert result["rps50"].tolist() == [50.0, 100.0]
    assert result.attrs["rebuild_id"] == "new"
    calculate.assert_called_once()


def test_manifest_cache_fingerprint_carries_generation(tmp_path: Path) -> None:
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"rebuild_id": "one"}))
    before = LocalFile.inspect(manifest)
    manifest.write_text(json.dumps({"rebuild_id": "two"}))
    after = LocalFile.inspect(manifest)
    assert before.rebuild_id == "one"
    assert after.rebuild_id == "two"
    assert before != after


def test_stored_rps_from_different_generation_fails_before_read_or_rank(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    identity = universe_identity_fields(("AAA", "BBB"), rebuild_id="new")
    universe = tmp_path / "universe.csv"
    universe.write_text("ticker\nAAA\nBBB\n")
    (tmp_path / "dataset_identity.json").write_text(json.dumps(identity))
    prices, rps = tmp_path / "prices", tmp_path / "rps"
    prices.mkdir()
    rps.mkdir()
    for root in (prices, rps):
        (root / "manifest.json").write_text("{}")
    monkeypatch.setattr(strategy_data, "load_manifest", lambda path: identity)
    monkeypatch.setattr(
        "momentum_screener.rps_storage.load_rps_manifest",
        lambda root: universe_identity_fields(("AAA", "BBB"), rebuild_id="old"),
    )
    read = Mock(side_effect=AssertionError("do not reuse old RPS rows"))
    calculate = Mock(
        side_effect=AssertionError("a mismatched authoritative cache must fail")
    )
    monkeypatch.setattr(strategy_data, "read_rps_history", read)
    monkeypatch.setattr(strategy_data, "calculate_rps_snapshots", calculate)
    with pytest.raises(DatasetIdentityError, match="generations"):
        strategy_data.load_or_calculate_rps(
            (date(2026, 9, 3),),
            prices_root=prices,
            rps_root=rps,
            universe_path=universe,
        )
    read.assert_not_called()
    calculate.assert_not_called()


def test_missing_market_cap_snapshot_is_optional_only_for_non_turnover_consumers(
    tmp_path: Path,
) -> None:
    universe_path = tmp_path / "universe.csv"
    universe_path.write_text("ticker\nAAA\nBBB\n")
    session = date(2026, 9, 3)
    root = tmp_path / "caps"
    rows = strategy_data.load_strategy_market_cap(
        (session,),
        root=root,
        universe_path=universe_path,
        allow_missing_snapshots=True,
    )
    assert rows.empty
    assert rows.attrs["session_counts"][session.isoformat()] == {
        "market_cap_available_count": 0,
        "market_cap_missing_ticker_count": 2,
    }
    with pytest.raises(strategy_data.StrategyDataError, match="MarketCap"):
        strategy_data.load_strategy_market_cap(
            (session,), root=root, universe_path=universe_path
        )
