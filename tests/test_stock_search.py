"""Small local stores and real Streamlit reruns for independent stock search."""

import json
import os
from datetime import date

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from streamlit.testing.v1 import AppTest

from momentum_screener.dataset_identity import ordered_universe_sha256
from momentum_screener.local_price_data import LocalFile
from momentum_screener.market_cap_storage import MARKET_CAP_SCHEMA
from momentum_screener.rps_storage import persist_rps_snapshot
from momentum_screener.signal_ui_data import (
    compute_moving_averages,
    load_rps_for_session,
    local_market_cap_files,
    local_rps_files,
    ticker_table_context,
    ticker_table_key,
)
from momentum_screener.stock_search_data import (
    SearchCoverage,
    load_search_coverage,
    load_stock_market_cap,
    load_stock_price_history,
    load_stock_snapshot,
    normalize_search_ticker,
    resolve_search_session,
    stock_price_files,
)
from momentum_screener.storage_manifest import (
    PRICE_SCHEMA,
    SCHEMA_VERSION,
    build_asset_record,
)
from momentum_screener.strategy_data import sessions_in_range

SESSION = date(2026, 6, 17)


def _write_prices(root, rows):
    tickers = tuple(sorted({row["ticker"] for row in rows}))
    assets, counts = {}, {}
    for year in sorted({row["date"].year for row in rows}):
        path = root / "daily" / f"year={year}" / "prices.parquet"
        path.parent.mkdir(parents=True, exist_ok=True)
        records = [row for row in rows if row["date"].year == year]
        pq.write_table(pa.Table.from_pylist(records, schema=PRICE_SCHEMA), path)
        assets[str(year)] = build_asset_record(
            path,
            asset_name=f"prices-year-{year}.parquet",
            local_path=str(path.relative_to(root)),
        )
        counts[str(year)] = len(records)
    coverage = root / "ticker_coverage.csv"
    coverage.write_text(
        "ticker,status,first_date,last_date,row_count,attempt_count,last_error\n"
    )
    assets["ticker_coverage"] = build_asset_record(
        coverage, asset_name="prices-ticker-coverage.csv", local_path=coverage.name
    )
    first, last = min(row["date"] for row in rows), max(row["date"] for row in rows)
    (root / "manifest.json").write_text(
        json.dumps(
            {
                "schema_version": SCHEMA_VERSION,
                "completed": True,
                "source": "yahoo_finance_via_yfinance",
                "universe_sha256": ordered_universe_sha256(tickers),
                "universe_ticker_count": len(tickers),
                "requested_start": first.isoformat(),
                "actual_min_date": first.isoformat(),
                "actual_max_date": last.isoformat(),
                "latest_session": last.isoformat(),
                "last_successful_update_utc": "2026-06-23T00:00:00Z",
                "total_row_count": len(rows),
                "partition_row_counts": counts,
                "assets": assets,
            }
        )
    )


def _write_caps(root, value=1_000_000):
    path = root / "daily/year=2026/market_cap.parquet"
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(
        pa.Table.from_pylist(
            [
                {"date": SESSION, "ticker": "BF-B", "market_cap": value},
            ],
            schema=MARKET_CAP_SCHEMA,
        ),
        path,
    )
    (root / "manifest.json").write_text(
        json.dumps(
            {
                "schema_version": "market_cap_v1",
                "dataset_type": "point_in_time_market_cap",
                "completed": True,
                "universe_sha256": "a" * 64,
                "universe_ticker_count": 1,
                "earliest_session": str(SESSION),
                "latest_session": str(SESSION),
                "total_row_count": 1,
                "partition_row_counts": {"2026": 1},
                "updated_at": "2026-06-17T22:00:00Z",
                "snapshots": {
                    str(SESSION): {
                        "stored_ticker_count": 1,
                        "requested_ticker_count": 1,
                        "missing_ticker_count": 0,
                        "observed_at": "2026-06-17T22:00:00Z",
                    }
                },
                "assets": {
                    "2026": build_asset_record(
                        path,
                        asset_name="market-cap-year-2026.parquet",
                        local_path=str(path.relative_to(root)),
                    )
                },
            }
        )
    )


@pytest.fixture
def stock_store(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    root = tmp_path / "data/processed/prices"
    days = [date(2023, 1, 3), *sessions_in_range(date(2025, 10, 1), date(2026, 6, 22))]
    rows = [
        {
            "date": day,
            "ticker": "BF-B",
            "open": 200.0,
            "high": 210.0,
            "low": 190.0,
            "close": 200.0,
            "adj_close": 100.0 + i,
            "volume": 1_000 + i,
        }
        for i, day in enumerate(days)
    ]
    _write_prices(root, rows)
    universe = tmp_path / "data/universe/universe.csv"
    universe.parent.mkdir(parents=True)
    universe.write_text("ticker\nBF-B\n")
    rps = pd.DataFrame(
        {
            "date": [SESSION],
            "ticker": ["BF-B"],
            "rps20": [80.0],
            "rps50": [91.0],
            "rps120": [-1.0],
            "rps250": [99.0],
            **{f"return_{n}": [0.1] for n in (20, 50, 120, 250)},
            **{f"rps{n}_base_date": [date(2025, 1, 2)] for n in (20, 50, 120, 250)},
        }
    )
    persist_rps_snapshot(rps, universe_path=universe)
    # Current Universe membership is deliberately unrelated to retained prices.
    universe.write_text("ticker\nUNRELATED\n")
    _write_caps(tmp_path / "data/processed/market_cap")
    (universe.parent / "ticker_metadata.csv").write_text(
        "ticker,sector,industry\nBF.B,Financials,Insurance\n"
    )
    return root, rows


@pytest.mark.parametrize(
    "requested, actual",
    [
        (date(2026, 6, 17), date(2026, 6, 17)),
        (date(2026, 6, 20), date(2026, 6, 18)),  # Weekend after Juneteenth.
        (date(2026, 6, 19), date(2026, 6, 18)),  # Exchange holiday.
    ],
)
def test_session_resolution_uses_only_xnys(requested, actual):
    assert (
        resolve_search_session(
            requested, SearchCoverage(date(2026, 1, 2), date(2026, 6, 22))
        )
        == actual
    )
    assert normalize_search_ticker(" bf.b ") == "BF-B"


@pytest.mark.parametrize(
    "requested", [date(2025, 12, 31), date(2026, 6, 23), date(2026, 6, 27)]
)
def test_outside_coverage_is_rejected_including_unupdated_sessions(requested):
    with pytest.raises(ValueError, match="outside local marketData coverage"):
        resolve_search_session(
            requested, SearchCoverage(date(2026, 1, 2), date(2026, 6, 22))
        )


def _snapshot(prices, *, session=SESSION, rps=None, caps=None):
    return load_stock_snapshot(
        " bf.b ",
        session,
        prices=prices,
        rps_snapshot=rps if rps is not None else pd.DataFrame(),
        market_caps=caps if caps is not None else pd.DataFrame(),
        metadata=pd.DataFrame(),
    )


def test_snapshot_reuses_history_persisted_rps_and_turnover_without_lookahead(
    stock_store, monkeypatch
):
    root, _ = stock_store
    files = stock_price_files(SESSION, root)
    # The old unrelated year is not read. Each selected year is projected to one ticker.
    assert not any("year=2023" in source.path for source in files)
    reads = []
    reader = pq.read_table

    def tracked(path, **kwargs):
        reads.append((path, kwargs))
        return reader(path, **kwargs)

    monkeypatch.setattr(pq, "read_table", tracked)
    prices = load_stock_price_history(" bf.b ", SESSION, files)
    assert all(args["filters"][0] == ("ticker", "in", ["BF-B"]) for _, args in reads)
    assert all(
        set(args["columns"]) == {"date", "ticker", "close", "adj_close", "volume"}
        for _, args in reads
    )
    assert len(reads) == len(files) - 1
    rps = load_rps_for_session(SESSION, local_rps_files(SESSION))
    caps = load_stock_market_cap("BF-B", SESSION, local_market_cap_files(SESSION))
    result = _snapshot(prices, rps=rps, caps=caps)
    past = prices.loc[prices["date"].le(pd.Timestamp(SESSION))]
    current = past.iloc[-1]
    assert result.ticker == "BF-B"
    assert result.values["close"] == 200
    assert result.values["adjusted_close"] == current.adjusted_close
    assert result.values["daily_change_pct"] == pytest.approx(
        (current.adjusted_close / past.iloc[-2].adjusted_close - 1) * 100
    )
    assert result.values["turnover"] == pytest.approx(200 * current.volume / 1_000_000)
    assert result.values["rps50"] == 91
    assert np.isnan(result.values["rps120"])
    assert result.values["rps250"] == 99
    assert result.values["avg_volume_50"] == pytest.approx(
        past.iloc[-51:-1].volume.mean()
    )
    # Recompute the common MA definition after discarding every future row.
    causal = compute_moving_averages(past).iloc[-1]
    for name in ("ma10", "ma20", "ma50", "ma10w"):
        assert result.values[name] == pytest.approx(causal[name])


def test_exact_price_and_previous_session_are_never_filled(stock_store):
    root, _ = stock_store
    history = load_stock_price_history(
        "BF-B", SESSION, stock_price_files(SESSION, root)
    )
    missing = history.loc[~history["date"].eq(pd.Timestamp(SESSION))]
    result = _snapshot(missing)
    assert all(
        np.isnan(result.values[name])
        for name in ("close", "volume", "avg_volume_50", "ma10w", "daily_change_pct")
    )
    previous_missing = history.loc[~history["date"].eq(pd.Timestamp("2026-06-16"))]
    result = _snapshot(previous_missing)
    assert np.isnan(result.values["daily_change_pct"])
    assert np.isfinite(result.values["adjusted_close"])
    assert result.values["market_cap"] != 0  # Missing remains NaN.
    wrong_date_rps = pd.DataFrame(
        {"date": [date(2026, 6, 16)], "ticker": ["BF-B"], "rps50": [99]}
    )
    assert np.isnan(_snapshot(history, rps=wrong_date_rps).values["rps50"])


@pytest.mark.parametrize("invalid", [-1, np.nan, np.inf, -0.1, 100.1])
def test_invalid_rps_is_missing_without_losing_prices(invalid):
    rps = pd.DataFrame(
        {
            "date": [SESSION],
            "ticker": ["BF-B"],
            "rps50": [invalid],
            "rps120": [0],
            "rps250": [100],
        }
    )
    result = _snapshot(pd.DataFrame(), rps=rps)
    assert np.isnan(result.values["rps50"])
    assert result.values["rps120"] == 0 and result.values["rps250"] == 100


def _app():
    return AppTest.from_string(
        "from momentum_screener.signal_ui import render_app\nrender_app()",
        default_timeout=15,
    ).run()


def _search(app, ticker=" bf.b ", day=SESSION):
    app.text_input(key="stock_search_ticker_input").set_value(ticker)
    app.date_input(key="stock_search_date_input").set_value(day)
    return (
        next(button for button in app.button if button.label == "Search").click().run()
    )


def _metrics(app):
    return {metric.label: metric.value for metric in app.metric}


def test_stock_search_without_signals_and_failed_search_clears_previous_result(
    stock_store,
):
    app = _app()
    app.session_state["hidden_tickers_by_context"] = {
        (str(SESSION), ("blue_diamond",)): {"BF-B"}
    }
    app.radio(key="research_mode").set_value("Stock Search").run()
    assert not app.exception
    assert app.date_input(key="stock_search_date_input").value == date(2026, 6, 22)
    _search(app)
    assert not app.exception
    assert _metrics(app)["RPS50"] == "91.0"
    assert _metrics(app)["Turnover (%)"] == "23.58%"  # Ratio converted exactly once.
    assert app.session_state["stock_search_last_successful_query"] == ("BF-B", SESSION)
    assert any(expander.label == "Historical Price Data" for expander in app.expander)
    # Ordinary reruns and unsubmitted edits keep the last submitted identity.
    app.text_input(key="stock_search_ticker_input").set_value("UNSUBMITTED").run()
    assert app.subheader[0].value == "BF-B"
    assert _metrics(app)["RPS50"] == "91.0"
    _search(app, "bad/ticker")
    assert any("Invalid ticker" in error.value for error in app.error)
    assert not app.metric
    _search(app, "BF-B", None)
    assert not app.exception
    assert any("valid requested date" in error.value for error in app.error)
    assert not app.metric
    _search(app, "UNKNOWN")
    assert not app.exception
    assert app.subheader[0].value == "UNKNOWN"
    assert all(value == "N/A" for value in _metrics(app).values())
    assert any("No valid price or indicator results" in info.value for info in app.info)


def test_mode_switch_preserves_signal_and_search_state(stock_store, tmp_path):
    signals = tmp_path / "signals.csv"
    signals.write_text(
        f"session,ticker,strategy_id\n{SESSION},BF-B,blue_diamond\n2026-06-18,BF-B,blue_diamond\n"
    )
    app = _app()
    app.text_area(key="signal_paths_input").set_value(str(signals))
    next(
        button for button in app.button if button.label == "Load Signals"
    ).click().run()
    app.date_input(key="signal_date").set_value(SESSION)
    app.pills(key="selected_strategies").set_value(["blue_diamond"]).run()
    context = ticker_table_context(1, SESSION, ["blue_diamond"])
    key = ticker_table_key(context)
    # AppTest has no cell-selection helper; use Streamlit's actual selection representation.
    app.session_state[key] = {
        "selection": {"rows": [], "columns": [], "cells": [[0, "Ticker"]]}
    }
    app.run()
    assert not app.exception
    before_signals = app.session_state["signals"].copy()
    before_notebook = app.session_state["signal_notebook"].copy()
    app.session_state["hidden_tickers_by_context"] = {
        ("2026-06-18", ("blue_diamond",)): {"BF-B"}
    }
    app.radio(key="research_mode").set_value("Stock Search").run()
    _search(app)
    app.radio(key="research_mode").set_value("Signal Research").run()
    assert not app.exception
    assert app.text_area(key="signal_paths_input").value == str(signals)
    assert app.date_input(key="signal_date").value == SESSION
    assert app.pills(key="selected_strategies").value == ["blue_diamond"]
    assert app.session_state[key]["selection"]["cells"] == [[0, "Ticker"]]
    pd.testing.assert_frame_equal(app.session_state["signals"], before_signals)
    pd.testing.assert_frame_equal(app.session_state["signal_notebook"], before_notebook)
    assert app.session_state["hidden_tickers_by_context"] == {
        ("2026-06-18", ("blue_diamond",)): {"BF-B"}
    }
    app.radio(key="research_mode").set_value("Stock Search").run()
    assert not app.exception
    assert app.text_input(key="stock_search_ticker_input").value == " bf.b "
    assert app.date_input(key="stock_search_date_input").value == SESSION
    assert _metrics(app)["RPS50"] == "91.0"


def test_cache_observes_replacements_manifest_and_optional_source_updates(
    stock_store, tmp_path
):
    root, _ = stock_store
    app = _app()
    app.radio(key="research_mode").set_value("Stock Search").run()
    _search(app)
    before = _metrics(app)["Adjusted Close"]
    files = stock_price_files(SESSION, root)
    old_coverage = LocalFile.inspect(root / "manifest.json")
    partition = root / "daily/year=2026/prices.parquet"
    table = pq.read_table(partition).to_pandas()
    table.loc[table["date"].eq(SESSION), "adj_close"] = 999.0
    replacement = tmp_path / "replacement.parquet"
    pq.write_table(
        pa.Table.from_pandas(table, schema=PRICE_SCHEMA, preserve_index=False),
        replacement,
    )
    os.replace(replacement, partition)
    assert stock_price_files(SESSION, root) != files
    app.run()
    assert _metrics(app)["Adjusted Close"] == "999.00" != before
    with pytest.raises(ValueError, match="changed while loading"):
        load_stock_price_history("BF-B", SESSION, files)
    _write_caps(tmp_path / "data/processed/market_cap", value=2_000_000)
    app.run()
    assert _metrics(app)["Market Cap"] == "2,000,000"
    rps_files = local_rps_files(SESSION)
    rps = load_rps_for_session(SESSION, rps_files)
    rps.loc[:, "rps50"] = 95.0
    source_universe = tmp_path / "rps_source_universe.csv"
    source_universe.write_text("ticker\nBF-B\n")
    persist_rps_snapshot(rps, universe_path=source_universe)
    assert local_rps_files(SESSION) != rps_files
    app.run()
    assert _metrics(app)["RPS50"] == "95.0"
    metadata = tmp_path / "data/universe/ticker_metadata.csv"
    metadata.write_text(
        "ticker,sector,industry\nBF-B,Updated sector,Updated industry\n"
    )
    app.run()
    assert any("Updated industry" in caption.value for caption in app.caption)
    # A committed manifest replacement also invalidates its cached coverage.
    manifest = json.loads((root / "manifest.json").read_text())
    manifest["latest_session"] = manifest["actual_max_date"] = "2026-06-16"
    (root / "manifest.json").write_text(json.dumps(manifest))
    app.run()
    assert not app.metric
    assert any(
        "outside local marketData coverage" in error.value for error in app.error
    )
    with pytest.raises(ValueError, match="changed while loading"):
        load_search_coverage(old_coverage)


def test_replacement_during_price_read_is_rejected(stock_store, monkeypatch):
    from momentum_screener import stock_search_data

    root, _ = stock_store
    files = stock_price_files(SESSION, root)
    original = stock_search_data.read_local_prices

    def replaced(*args, **kwargs):
        result = original(*args, **kwargs)
        manifest = root / "manifest.json"
        manifest.write_text(manifest.read_text() + "\n")
        return result

    monkeypatch.setattr(stock_search_data, "read_local_prices", replaced)
    with pytest.raises(ValueError, match="changed while loading"):
        load_stock_price_history("BF-B", SESSION, files)


def test_missing_price_session_still_shows_history_and_exact_rps(stock_store):
    root, rows = stock_store
    _write_prices(root, [row for row in rows if row["date"] != SESSION])
    app = _app()
    app.radio(key="research_mode").set_value("Stock Search").run()
    _search(app)
    assert not app.exception
    assert _metrics(app)["Adjusted Close"] == "N/A"
    assert _metrics(app)["MA10W"] == "N/A"
    assert _metrics(app)["RPS50"] == "91.0"
    assert app.get("plotly_chart")
    assert any(
        "no earlier price was substituted" in warning.value for warning in app.warning
    )


@pytest.mark.parametrize("source", ["rps", "market_cap", "metadata", "prices"])
def test_corrupt_source_does_not_hide_other_sources(stock_store, tmp_path, source):
    app = _app()
    app.radio(key="research_mode").set_value("Stock Search").run()
    _search(app)
    paths = {
        "rps": "data/processed/rps/daily/year=2026/rps.parquet",
        "market_cap": "data/processed/market_cap/daily/year=2026/market_cap.parquet",
        "metadata": "data/universe/ticker_metadata.csv",
        "prices": "data/processed/prices/daily/year=2026/prices.parquet",
    }
    (tmp_path / paths[source]).write_bytes(b"corrupt")
    app.run()
    assert not app.exception
    assert app.warning
    if source == "prices":
        assert _metrics(app)["Adjusted Close"] == "N/A"
        assert _metrics(app)["RPS50"] == "91.0"
    else:
        assert _metrics(app)["Adjusted Close"] != "N/A"


def test_missing_manifest_is_explicit_and_does_not_default_to_today(
    tmp_path, monkeypatch
):
    monkeypatch.chdir(tmp_path)
    app = _app()
    app.radio(key="research_mode").set_value("Stock Search").run()
    assert not app.exception
    assert not app.date_input
    assert any("manifest unavailable" in error.value for error in app.error)
