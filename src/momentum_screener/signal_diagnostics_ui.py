"""Presentation and explicit evaluation state for Stock Search diagnostics."""

from __future__ import annotations

import inspect
import logging
from datetime import date
from functools import partial

import pandas as pd
import streamlit as st

from momentum_screener.historical_screening import SUPPORTED_STRATEGIES
from momentum_screener.signal_diagnostics import (
    ConditionDiagnostic,
    DiagnosticStatus,
    StrategyDiagnostic,
    diagnostic_identity,
    evaluate_stock_signals,
)

_RESULT_KEY = "stock_signal_diagnostics"
LOGGER = logging.getLogger(__name__)
_COLORS = {
    "PASS": "#16803c",
    "FAIL": "#c62828",
    "UNAVAILABLE": "#9c6500",
    "NOT APPLICABLE": "#757575",
    "ERROR": "#8e24aa",
}


def _status(status: DiagnosticStatus) -> str:
    return status.value.replace("_", " ").upper()


def _format(value: object, unit: str | None = None) -> str:
    if value is None:
        return "N/A"
    if isinstance(value, bool):
        return str(value)
    if isinstance(value, (float, int)):
        if unit == "ratio":
            return f"{value * 100:,.4f}%"
        return f"{value:,.6g}"
    return str(value)


def condition_rows(
    strategy: StrategyDiagnostic, *, filtered: bool = False
) -> list[dict]:
    """Presentation-only filter retaining ancestors of relevant leaf paths."""

    rows = []

    def visit(
        condition: ConditionDiagnostic, depth: int, blocking_path: bool = True
    ) -> bool:
        if filtered and condition.status in (
            DiagnosticStatus.PASS,
            DiagnosticStatus.NOT_APPLICABLE,
        ):
            return False
        blocking_path = blocking_path and condition.status == DiagnosticStatus.FAIL
        children = []
        original = len(rows)
        for child in condition.children:
            start = len(rows)
            visit(child, depth + 1, blocking_path)
            children.extend(rows[start:])
            del rows[start:]
        if (
            filtered
            and not children
            and not blocking_path
            and condition.status
            not in (DiagnosticStatus.UNAVAILABLE, DiagnosticStatus.ERROR)
        ):
            return False
        if condition.logical_operator:
            requirement = f"{condition.logical_operator} → True"
        elif condition.status == DiagnosticStatus.NOT_APPLICABLE:
            requirement = "Not applied"
        else:
            requirement = (
                f"{condition.operator} {_format(condition.threshold, condition.unit)}"
                if condition.operator
                else "—"
            )
        gap_unit = (
            "percentage points" if condition.unit == "ratio" else condition.unit or ""
        )
        rows.insert(
            original,
            {
                "Condition": "│  " * depth + ("└─ " if depth else "") + condition.label,
                "Description": condition.description,
                "Actual": _format(condition.actual_value, condition.unit),
                "Requirement": requirement,
                "Status": _status(condition.status),
                "Gap": "—"
                if condition.gap is None
                else f"{condition.gap:+.6g} {gap_unit}",
                "Reason": condition.reason or "—",
                "ID": condition.condition_id,
            },
        )
        rows.extend(children)
        return True

    for condition in strategy.conditions:
        visit(condition, 0)
    return rows


def _colored(frame: pd.DataFrame):
    return frame.style.map(
        lambda text: f"color: {_COLORS.get(text, 'inherit')}; font-weight: 600",
        subset=["Status"],
    )


def _strategy_label(strategy_id: str) -> str:
    function = SUPPORTED_STRATEGIES[strategy_id].calculate_features
    module = inspect.getmodule(
        function.func if isinstance(function, partial) else function
    )
    name = (
        getattr(module, "CORE_STRATEGY_NAME", None)
        if strategy_id.endswith("_core")
        else None
    )
    name = name or getattr(module, "STRATEGY_NAME", None)
    return f"{name} ({strategy_id})" if name else strategy_id


def render_signal_diagnostics(ticker: str, session: date) -> None:
    st.subheader("Signal Diagnostics")
    st.caption("Current strategy definitions applied to historical local data.")
    result = st.session_state.get(_RESULT_KEY)
    if result is not None:
        try:
            valid = (
                result.ticker == ticker
                and result.session == session
                and result.identity == diagnostic_identity(ticker, session)
            )
        except Exception:
            LOGGER.exception("Unable to validate retained signal diagnostics")
            valid = False
        if not valid:
            st.session_state.pop(_RESULT_KEY, None)
            result = None
            st.info(
                "Selection, local datasets or strategy configuration changed. Evaluate Signals again."
            )
    if st.button("Evaluate Signals", key="stock_evaluate_signals"):
        st.session_state.pop(_RESULT_KEY, None)
        try:
            with st.spinner("Evaluating local strategy conditions…"):
                result = evaluate_stock_signals(ticker, session)
        except Exception as exc:
            LOGGER.exception("Unable to evaluate stock signals")
            st.error(f"Signal Diagnostics evaluation failed: {exc}")
            return
        st.session_state[_RESULT_KEY] = result
    if result is None:
        st.caption(
            "Evaluate all registered strategies using persisted local observations through this session."
        )
        return
    st.caption(f"{result.ticker} · Effective session: {result.session}")
    for issue in result.data_issues:
        st.warning(f"{issue.source}: {_status(issue.status)} · {issue.reason}")
    summary = pd.DataFrame(
        [
            {
                "Strategy": _strategy_label(s.strategy_id),
                "Version": s.strategy_version,
                "Canonical signal": "UNKNOWN"
                if s.signal is None
                else str(s.signal).upper(),
                "Status": _status(s.status),
                "Blocking conditions": len(s.blocking_condition_ids),
                "Data availability": ", ".join(s.unavailable_condition_ids)
                or s.reason
                or "Complete",
            }
            for s in result.strategies
        ]
    )
    st.dataframe(_colored(summary), hide_index=True, width="stretch")
    display = st.radio(
        "Condition display",
        ("All Conditions", "Blocking / Unavailable"),
        horizontal=True,
        key="stock_diagnostics_filter",
    )
    for strategy in result.strategies:
        with st.expander(
            f"{_strategy_label(strategy.strategy_id)} · {_status(strategy.status)}"
        ):
            st.caption(
                f"Version {strategy.strategy_version} · {strategy.session} · Canonical signal: {strategy.signal}"
            )
            if strategy.reason:
                st.info(strategy.reason)
            st.write(
                "Blocking paths: "
                + (", ".join(strategy.blocking_condition_ids) or "None")
            )
            st.write(
                "Unavailable conditions: "
                + (", ".join(strategy.unavailable_condition_ids) or "None")
            )
            rows = condition_rows(strategy, filtered=display != "All Conditions")
            if rows:
                st.dataframe(
                    _colored(pd.DataFrame(rows)),
                    hide_index=True,
                    width="stretch",
                    row_height=100,
                    column_config={
                        "Condition": st.column_config.TextColumn(
                            width="medium", pinned=True
                        ),
                        "Description": st.column_config.TextColumn(width="large"),
                        "Reason": st.column_config.TextColumn(width="large"),
                        "Gap": st.column_config.TextColumn(
                            help="Actual minus threshold. Ratio gaps use percentage points."
                        ),
                    },
                )
                if st.checkbox(
                    "Read Full Descriptions",
                    key=f"diagnostics_descriptions:{ticker}:{session}:{strategy.strategy_id}",
                ):
                    # Normal text wraps naturally and is never confined to a
                    # grid hover. Repeated shared predicates need only one full
                    # explanation; their paths remain visible in the table.
                    seen = set()
                    for row in rows:
                        if row["ID"] in seen:
                            continue
                        seen.add(row["ID"])
                        st.markdown(f"**{row['Condition']}** · `{row['ID']}`")
                        st.write(row["Description"])
                        st.caption(
                            f"Actual: {row['Actual']} · Requirement: {row['Requirement']} · Status: {row['Status']} · Gap: {row['Gap']}"
                        )
                        if row["Reason"] != "—":
                            st.write(f"Reason: {row['Reason']}")
            else:
                st.caption("No conditions in this display filter.")
    st.caption(
        "Gaps describe individual conditions and are not predictions of a future signal. Turnover uses raw Close × Volume / exact-date Market Cap."
    )
