from __future__ import annotations

import json
from dataclasses import replace
from datetime import date

import numpy as np
import pandas as pd
import pytest
from test_stock_search import SESSION, _app, _search, _write_caps, _write_prices

import momentum_screener.signal_diagnostics as diagnostics
from momentum_screener.blue_diamond import BlueDiamondConfig, blue_diamond_conditions
from momentum_screener.daily_watch_3 import DailyWatch3Config, daily_watch_3_conditions
from momentum_screener.historical_screening import SUPPORTED_STRATEGIES
from momentum_screener.monthly_reversal import calculate_monthly_reversal_features
from momentum_screener.rps_storage import _manifest_for_partitions, _write_rps_parquet
from momentum_screener.signal_diagnostics import (
    DiagnosticStatus as S,
)
from momentum_screener.signal_diagnostics import (
    aggregate_status,
    blocking_ids,
    diagnose_conditions,
    diagnostic_identity,
    evaluate_stock_signals,
    walk_conditions,
)
from momentum_screener.signal_diagnostics_ui import condition_rows
from momentum_screener.strategy_conditions import compare, definitions, group
from momentum_screener.strategy_data import resolve_strategy_sessions
from momentum_screener.trend_reacceleration import (
    TrendReaccelerationConfig,
    trend_reacceleration_conditions,
)


def price_frame(length=340):
    close = 100 + np.arange(length) * 0.02
    return pd.DataFrame(
        {
            "date": resolve_strategy_sessions(SESSION, length),
            "ticker": "BF-B",
            "open": close,
            "high": close + 0.1,
            "low": close - 0.1,
            "close": close,
            "adj_close": close,
            "volume": 100.0,
            "market_cap": 1e8,
            "rps20": 99.0,
            "rps50": 99.0,
            "rps120": 98.0,
            "rps250": 98.0,
        }
    )


def write_rps(root, frame):
    rows = frame[["date", "ticker", "rps20", "rps50", "rps120", "rps250"]].copy()
    for n in (20, 50, 120, 250):
        rows[f"return_{n}"] = 0.1
        rows[f"rps{n}_base_date"] = date(2024, 1, 2)
    partitions = {}
    for year in sorted({d.year for d in rows["date"]}):
        path = root / f"daily/year={year}/rps.parquet"
        path.parent.mkdir(parents=True, exist_ok=True)
        part = rows.loc[rows["date"].map(lambda d: d.year).eq(year)]
        _write_rps_parquet(path, part)
        partitions[year] = (path, len(part))
    (root / "manifest.json").write_text(
        json.dumps(_manifest_for_partitions(universe=("BF-B",), partitions=partitions))
    )


@pytest.fixture
def diagnostic_store(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    frame = price_frame()
    roots = {
        "prices_root": tmp_path / "data/processed/prices",
        "rps_root": tmp_path / "data/processed/rps",
        "market_cap_root": tmp_path / "data/processed/market_cap",
    }
    _write_prices(
        roots["prices_root"],
        frame.drop(
            columns=["market_cap", "rps20", "rps50", "rps120", "rps250"]
        ).to_dict("records"),
    )
    write_rps(roots["rps_root"], frame)
    _write_caps(roots["market_cap_root"], 1e8)
    return roots, frame


def by_id(result):
    return {s.strategy_id: s for s in result.strategies}


def leaves(result):
    return {
        c.condition_id: c for root in result.conditions for c in walk_conditions(root)
    }


def assert_described(strategy):
    for condition in leaves(strategy).values():
        assert condition.label.strip()
        assert condition.label.lower() != condition.condition_id.lower()
        assert len(condition.description.strip()) > 20
        assert condition.description.strip().lower() != condition.condition_id.lower()
        assert any("\u4e00" <= char <= "\u9fff" for char in condition.description)
        if condition.children:
            assert condition.logical_operator in condition.description
            assert condition.threshold is True


def test_public_api_parity_all_registry_strategies_and_shared_loads(
    diagnostic_store, monkeypatch
):
    roots, frame = diagnostic_store
    calls = {"prices": 0, "rps": 0, "cap": 0, "features": []}
    for name, key in (
        ("read_local_price_rows", "prices"),
        ("read_stock_rps_history", "rps"),
        ("read_market_cap", "cap"),
    ):
        original = getattr(diagnostics, name)

        def counted(*args, _read=original, _key=key, **kwargs):
            calls[_key] += 1
            return _read(*args, **kwargs)

        monkeypatch.setattr(diagnostics, name, counted)
    original = diagnostics._shared_features

    def shared(strategy, frame, cache):
        result = original(strategy, frame, cache)
        calls["features"].append(len(cache))
        return result

    monkeypatch.setattr(diagnostics, "_shared_features", shared)
    result = evaluate_stock_signals(" bf.b ", SESSION, **roots)
    assert result.session == SESSION and result.ticker == "BF-B"
    assert len(result.strategies) == len(SUPPORTED_STRATEGIES) == 7
    assert calls["prices"] == calls["rps"] == calls["cap"] == 1
    assert calls["features"][-1] == 4
    for strategy in result.strategies:
        assert_described(strategy)
        expected = (
            SUPPORTED_STRATEGIES[strategy.strategy_id]
            .calculate_features(frame)
            .iloc[-1]
        )
        assert strategy.signal is bool(expected["signal"])
        assert strategy.status == (S.PASS if strategy.signal else S.FAIL)
    assert by_id(result)["blue_diamond_core"].signal
    assert by_id(result)["daily_watch_3_core"].signal
    assert by_id(result)["trend_reacceleration"].signal


@pytest.mark.parametrize(
    "op, values, expected",
    [
        ("AND", [S.FAIL, S.UNAVAILABLE], S.FAIL),
        ("AND", [S.PASS, S.UNAVAILABLE], S.UNAVAILABLE),
        ("OR", [S.PASS, S.UNAVAILABLE], S.PASS),
        ("OR", [S.FAIL, S.UNAVAILABLE], S.UNAVAILABLE),
        ("OR", [S.FAIL, S.FAIL], S.FAIL),
        ("AND", [S.PASS, S.NOT_APPLICABLE], S.PASS),
    ],
)
def test_logical_truth_table(op, values, expected):
    assert aggregate_status(op, values) == expected


def test_nested_or_blockers_missing_and_strict_gaps():
    frame = pd.DataFrame({"rps50": [98.0], "ratio": [1.005], "missing": [np.nan]})
    root = group(
        "root",
        "AND",
        group(
            "alternative",
            "OR",
            compare("strict", "rps50", ">", 98, unit="RPS points"),
            compare("inclusive", "rps50", ">=", 98, unit="RPS points"),
        ),
        compare("ratio_limit", "ratio", "<", 1.005, unit="ratio"),
        compare("missing", "missing", ">", 0),
    )
    frame.attrs["signal_condition"] = root
    result = diagnose_conditions(frame)
    found = {c.condition_id: c for c in walk_conditions(result)}
    assert result.status == S.FAIL
    assert found["alternative"].status == S.PASS
    assert blocking_ids(result) == ("ratio_limit",)
    assert found["missing"].status == S.UNAVAILABLE
    assert found["ratio_limit"].gap == 0
    assert "Equality is insufficient" in found["ratio_limit"].reason
    assert found["strict"].gap == 0
    frame.loc[0, "ratio"] = 1.012
    assert diagnose_conditions(frame).children[1].gap == pytest.approx(0.7)


def test_core_missing_cap_and_exact_rps_sentinel(diagnostic_store):
    roots, frame = diagnostic_store
    roots["market_cap_root"] = roots["market_cap_root"] / "absent"
    result = by_id(evaluate_stock_signals("BF-B", SESSION, **roots))
    for formal, core in (
        ("blue_diamond", "blue_diamond_core"),
        ("daily_watch_3", "daily_watch_3_core"),
    ):
        assert result[core].signal is True and result[core].status == S.PASS
        assert result[formal].signal is False and result[formal].status == S.UNAVAILABLE
        assert leaves(result[core])["turnover_information"].status == S.NOT_APPLICABLE
        assert result[formal].conditions[0].children[0] == result[core].conditions[0]
    frame.loc[frame.index[-1], "rps20"] = -1
    write_rps(roots["rps_root"], frame)
    result = by_id(evaluate_stock_signals("BF-B", SESSION, **roots))
    assert (
        leaves(result["blue_diamond_core"])["rps20_available"].status == S.UNAVAILABLE
    )
    assert result["daily_watch_3_core"].status == S.PASS


def test_all_strategy_failures_and_missing_exact_rps_are_not_filled(diagnostic_store):
    roots, frame = diagnostic_store
    frame[["rps20", "rps50", "rps120", "rps250"]] = 0.0
    write_rps(roots["rps_root"], frame)
    result = evaluate_stock_signals("BF-B", SESSION, **roots)
    assert all(s.signal is False and s.status == S.FAIL for s in result.strategies)
    for strategy in result.strategies:
        assert_described(strategy)
    # Prior observations contain excellent scores, but the chosen date has no row.
    frame[["rps20", "rps50", "rps120", "rps250"]] = 99.0
    write_rps(roots["rps_root"], frame.iloc[:-1])
    result = by_id(evaluate_stock_signals("BF-B", SESSION, **roots))
    assert result["trend_reacceleration"].signal is False
    assert result["trend_reacceleration"].status == S.UNAVAILABLE
    assert_described(result["trend_reacceleration"])
    assert (
        leaves(result["trend_reacceleration"])["rps120_available"].actual_value is None
    )


def test_filter_excludes_unavailable_sibling_of_passing_or():
    frame = pd.DataFrame({"rps50": [99.0], "missing": [np.nan], "fail": [0.0]})
    frame.attrs["signal_condition"] = group(
        "root",
        "AND",
        group(
            "optional",
            "OR",
            compare("good", "rps50", ">", 98),
            compare("missing", "missing", ">", 0),
            # A shared predicate required elsewhere remains irrelevant here.
            compare("required", "fail", ">", 0),
        ),
        compare("required", "fail", ">", 0),
    )
    root = diagnose_conditions(frame)
    result = diagnostics.StrategyDiagnostic(
        "example",
        "1",
        "BF-B",
        SESSION,
        False,
        root.status,
        (root,),
        blocking_ids(root),
        ("missing",),
    )
    assert {r["ID"] for r in condition_rows(result, filtered=True)} == {
        "root",
        "required",
    }
    assert len(condition_rows(result, filtered=True)) == 2


def test_entry_prior_observation_not_previous_calendar_session(diagnostic_store):
    roots, frame = diagnostic_store
    result = by_id(evaluate_stock_signals("BF-B", SESSION, **roots))[
        "trend_reacceleration_entry"
    ]
    assert result.signal is False
    assert leaves(result)["previous_setup_not_satisfied"].actual_value is True
    frame.loc[frame.index[-2], ["rps120", "rps250"]] = 50.0
    write_rps(roots["rps_root"], frame)
    assert (
        by_id(evaluate_stock_signals("BF-B", SESSION, **roots))[
            "trend_reacceleration_entry"
        ].signal
        is True
    )
    # Remove yesterday's ticker row: canonical shift now uses two sessions ago.
    gap = frame.drop(index=frame.index[-2])
    _write_prices(roots["prices_root"], gap.to_dict("records"))
    result = by_id(evaluate_stock_signals("BF-B", SESSION, **roots))[
        "trend_reacceleration_entry"
    ]
    assert result.signal is False
    assert (
        "skipped exchange sessions: True"
        in leaves(result)["previous_observation"].reason
    )


def test_history_missing_exact_session_and_future_isolation(diagnostic_store):
    roots, frame = diagnostic_store
    original = evaluate_stock_signals("BF-B", SESSION, **roots)
    future = frame.iloc[[-1]].copy()
    future["date"] = resolve_strategy_sessions(date(2026, 6, 22), 1)[0]
    future[["close", "adj_close", "high", "low", "open"]] = 1e6
    _write_prices(roots["prices_root"], pd.concat([frame, future]).to_dict("records"))
    changed = evaluate_stock_signals("BF-B", SESSION, **roots)
    assert changed.strategies == original.strategies
    _write_prices(
        roots["prices_root"], pd.concat([frame.iloc[:-1], future]).to_dict("records")
    )
    missing = evaluate_stock_signals("BF-B", SESSION, **roots)
    assert all(
        s.signal is None and s.status == S.UNAVAILABLE for s in missing.strategies
    )
    _write_prices(roots["prices_root"], frame.tail(20).to_dict("records"))
    short = by_id(evaluate_stock_signals("BF-B", SESSION, **roots))
    assert (
        leaves(short["trend_reacceleration"])["history_sufficient"].status
        == S.UNAVAILABLE
    )
    assert (
        leaves(short["trend_reacceleration"])["history_sufficient"].actual_value == 20
    )
    assert (
        leaves(short["trend_reacceleration_entry"])[
            "previous_setup_not_satisfied"
        ].status
        == S.UNAVAILABLE
    )


def test_error_isolation_unknown_adapter_and_identity(
    diagnostic_store, monkeypatch, caplog
):
    roots, _ = diagnostic_store
    baseline = diagnostic_identity("BF-B", SESSION, **roots)
    registry = dict(SUPPORTED_STRATEGIES)

    def broken(frame):
        raise RuntimeError("adapter broke")

    registry["monthly_reversal"] = replace(
        registry["monthly_reversal"], calculate_features=broken
    )

    def future(frame):
        result = frame.copy()
        result["signal"] = False
        return result

    registry["future"] = replace(
        registry["monthly_reversal"], strategy_id="future", calculate_features=future
    )
    monkeypatch.setattr(diagnostics, "SUPPORTED_STRATEGIES", registry)
    result = by_id(evaluate_stock_signals("BF-B", SESSION, **roots))
    assert result["monthly_reversal"].status == S.ERROR
    assert result["future"].reason == "Diagnostics not implemented"
    assert result["blue_diamond_core"].status == S.PASS
    assert "adapter broke" in caplog.text
    assert baseline != diagnostic_identity("BF-B", SESSION, **roots)


def test_corrupt_optional_cap_manifest_does_not_block_core(diagnostic_store, caplog):
    roots, _ = diagnostic_store
    (roots["market_cap_root"] / "manifest.json").write_text('{"assets": []}')
    result = evaluate_stock_signals("BF-B", SESSION, **roots)
    assert by_id(result)["blue_diamond_core"].status == S.PASS
    assert by_id(result)["daily_watch_3_core"].status == S.PASS
    assert any(
        issue.source == "market_cap" and issue.status == S.ERROR
        for issue in result.data_issues
    )
    assert "market_cap loading failed" in caplog.text


def test_ui_evaluation_is_explicit_filter_does_not_recalculate_and_invalidates(
    diagnostic_store, monkeypatch
):
    import momentum_screener.signal_diagnostics_ui as ui

    roots, _ = diagnostic_store
    calls = []
    original = ui.evaluate_stock_signals

    def counted(*args, **kwargs):
        calls.append(args)
        return original(*args, **kwargs)

    monkeypatch.setattr(ui, "evaluate_stock_signals", counted)
    app = _app()
    app.radio(key="research_mode").set_value("Stock Search").run()
    _search(app)
    assert not calls and not app.exception
    app.button(key="stock_evaluate_signals").click().run(timeout=30)
    assert not app.exception and len(calls) == 1
    result = app.session_state["stock_signal_diagnostics"]
    detail_tables = [
        table.value for table in app.dataframe if "Description" in table.value
    ]
    assert len(detail_tables) == len(result.strategies)
    for table in detail_tables:
        assert list(table.columns[:7]) == [
            "Condition",
            "Description",
            "Actual",
            "Requirement",
            "Status",
            "Gap",
            "Reason",
        ]
        assert table["Description"].str.len().gt(20).all()
    app.checkbox(
        key=f"diagnostics_descriptions:BF-B:{SESSION}:blue_diamond_core"
    ).check().run()
    assert not app.exception and len(calls) == 1
    full_text = leaves(by_id(result)["blue_diamond_core"])[
        "turnover_information"
    ].description
    assert any(markdown.value == full_text for markdown in app.markdown)
    app.radio(key="stock_diagnostics_filter").set_value("Blocking / Unavailable").run()
    app.run()
    assert not app.exception and len(calls) == 1
    assert app.session_state["stock_signal_diagnostics"] == result
    assert not condition_rows(by_id(result)["daily_watch_3_core"], filtered=True)
    path = roots["rps_root"] / f"daily/year={SESSION.year}/rps.parquet"
    path.touch()
    app.run()
    assert "stock_signal_diagnostics" not in app.session_state
    assert len(calls) == 1
    app.button(key="stock_evaluate_signals").click().run(timeout=30)
    _search(app, "OTHER")
    assert "stock_signal_diagnostics" not in app.session_state
    assert len(calls) == 2


def test_monthly_all_fyx_and_current_trigger_suppression_coverage(diagnostic_store):
    roots, frame = diagnostic_store
    # A long, narrow base with a few closes below MA200 permits a new reversal.
    frame.loc[frame.index[-40:-35], ["open", "high", "low", "close", "adj_close"]] = (
        99.0
    )
    frame.loc[frame.index[:-1], ["rps50", "rps120"]] = 0.0
    features = calculate_monthly_reversal_features(frame)
    row = features.iloc[-1]
    result = diagnose_conditions(features)
    assert {f"fyx{i}" for i in range(1, 8)} <= {
        c.condition_id for c in walk_conditions(result)
    }
    assert row["signal"] and result.status == S.PASS
    _write_prices(roots["prices_root"], frame.to_dict("records"))
    write_rps(roots["rps_root"], frame)
    public = evaluate_stock_signals(
        "BF-B", SESSION, strategy_ids=["monthly_reversal"], **roots
    )
    assert len(public.strategies) == 1 and public.strategies[0].signal is True
    # Repeated YXFZ suppresses the second day's signal, while FYX still passes.
    frame.loc[frame.index[-2], ["rps50", "rps120"]] = 99.0
    features = calculate_monthly_reversal_features(frame)
    result = diagnose_conditions(features)
    assert features.iloc[-1]["yxfz"] and not features.iloc[-1]["signal"]
    assert "prior_yxfz_count" in blocking_ids(result)


def test_monthly_formula_identifiers_have_explicit_meanings():
    from momentum_screener.monthly_reversal import (
        FYX_BOOLEAN_COLUMNS,
        monthly_reversal_conditions,
    )

    conditions = definitions(monthly_reversal_conditions())
    formula_ids = {
        key for key in FYX_BOOLEAN_COLUMNS if key.startswith("fyx") or key == "yxfz"
    }
    assert formula_ids <= conditions.keys()
    for key in formula_ids:
        condition = conditions[key]
        assert key.upper() in condition.label
        assert condition.label != key.upper()
        assert (
            "公式" in condition.description or "规范结果要求" in condition.description
        )
    # Derived extrema and historical references are explained without requiring
    # readers to know HHV, LLV or REF abbreviations.
    assert (
        "70" in conditions["fyx131"].description
        and "复权收盘价最大值" in conditions["fyx131"].description
    )
    assert (
        "200" in conditions["low50_above_low200"].description
        and "复权最低价最小值" in conditions["low50_above_low200"].description
    )
    assert (
        "15" in conditions["ma120_ref15"].description
        and "本股观测" in conditions["ma120_ref15"].description
    )
    assert "当前观测不计入" in conditions["prior_yxfz_count"].description


def test_descriptions_follow_configured_thresholds_and_windows():
    blue_config = BlueDiamondConfig(
        rps_sum_threshold=187.25, ma20=23, turnover_max=0.07125
    )
    blue = definitions(blue_diamond_conditions(blue_config))
    assert blue["rps_sum_min"].threshold == 187.25
    assert "rps_sum >= 187.25" in blue["rps_sum_min"].description
    assert "23 条观测" in blue["near_ma20"].description
    assert "7.125%" in blue["turnover_limit"].description
    daily_config = DailyWatch3Config(
        recent_high_days=7, long_high_lookback=210, breakout_rps_threshold=92.375
    )
    daily = definitions(daily_watch_3_conditions(daily_config))
    assert (
        "7" in daily["recent_250d_close_high"].description
        and "210" in daily["recent_250d_close_high"].description
    )
    assert "rps120 > 92.375" in daily["breakout_rps120"].description
    trend_config = TrendReaccelerationConfig(
        ma_long_count_window=42,
        ma_long_min_days=37,
        ma_trend_confirm_days=7,
        rps_sum_threshold=181.625,
    )
    trend = definitions(trend_reacceleration_conditions(trend_config))
    assert "42" in trend["above_ma250_30"].description
    assert "above_ma250_count >= 37" in trend["above_ma250_30"].description
    assert "rps_sum > 181.625" in trend["rps_sum_min"].description
    assert (
        "COUNT(MA20 ≥ REF(MA20, 1), 7) = 7"
        in trend["ma20_non_decreasing_5"].description
    )
