"""Streamlit presentation for independent, local-only historical stock search."""

from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd
import pyarrow as pa
import streamlit as st

from momentum_screener.company_metadata import DEFAULT_METADATA_PATH
from momentum_screener.local_price_data import LocalFile, require_unchanged_files
from momentum_screener.market_cap_storage import MarketCapStorageError
from momentum_screener.prices import DEFAULT_OUTPUT_ROOT
from momentum_screener.research_charts import build_price_volume_figure
from momentum_screener.rps_storage import RpsStorageError
from momentum_screener.signal_diagnostics_ui import render_signal_diagnostics
from momentum_screener.signal_ui_data import (
    clip_price_window,
    load_company_metadata_for_ui,
    load_rps_for_session,
    local_company_metadata_file,
    local_market_cap_files,
    local_rps_files,
)
from momentum_screener.stock_search_data import (
    StockSnapshot,
    load_search_coverage,
    load_stock_market_cap,
    load_stock_price_history,
    load_stock_snapshot,
    normalize_search_ticker,
    resolve_search_session,
    stock_price_files,
)
from momentum_screener.storage_manifest import ManifestError

_READ_ERRORS = (
    OSError,
    ValueError,
    TypeError,
    ManifestError,
    RpsStorageError,
    MarketCapStorageError,
    pa.ArrowException,
)


def _metric(value: float, *, decimals: int = 2, percent: bool = False) -> str:
    if not np.isfinite(value):
        return "N/A"
    return f"{value:,.{decimals}f}" + ("%" if percent else "")


def render_stock_snapshot(snapshot: StockSnapshot, requested_date: date) -> None:
    """Render one session, separately from any historical chart components."""
    title = snapshot.ticker
    if snapshot.company_name:
        title += f" · {snapshot.company_name}"
    st.subheader(title)
    st.caption(f"Requested Date: {requested_date} · Actual Session: {snapshot.session}")
    if requested_date != snapshot.session:
        st.info("Non-trading date: using the preceding official XNYS session.")
    st.caption(
        f"Sector: {snapshot.sector or 'N/A'} · Industry: {snapshot.industry or 'N/A'}"
    )
    rows = (
        (
            ("Close", "close", 2, False),
            ("Adjusted Close", "adjusted_close", 2, False),
            ("Daily Change (%)", "daily_change_pct", 2, True),
            ("Volume", "volume", 0, False),
            ("AvgVol50", "avg_volume_50", 2, False),
        ),
        (
            ("RPS50", "rps50", 1, False),
            ("RPS120", "rps120", 1, False),
            ("RPS250", "rps250", 1, False),
            ("Market Cap", "market_cap", 0, False),
            ("Turnover (%)", "turnover", 2, True),
        ),
        (
            ("MA10", "ma10", 2, False),
            ("MA20", "ma20", 2, False),
            ("MA50", "ma50", 2, False),
            ("MA10W", "ma10w", 2, False),
        ),
    )
    for row in rows:
        for column, (label, name, decimals, percent) in zip(
            st.columns(len(row)), row, strict=True
        ):
            value = snapshot.values[name]
            if name == "turnover":
                value *= 100  # Domain ratio -> displayed percentage, exactly once.
            column.metric(label, _metric(value, decimals=decimals, percent=percent))
    st.caption("Turnover = raw Close × Volume / Market Cap (MarketCap proxy).")
    for warning in snapshot.warnings:
        st.warning(warning)


def render_stock_price_history(
    prices: pd.DataFrame, ticker: str, session: date
) -> None:
    """Price chart/table component; future RPS charts can share its PriceWindow."""
    if prices.empty:
        st.info(
            f"No local price history for {ticker} in the permitted -2 year / +1 year window."
        )
        return
    window = clip_price_window(
        session, prices["date"].min().date(), prices["date"].max().date()
    )
    if window is None:
        st.info("No price data in the permitted date window.")
        return
    st.caption(f"Available price data: {window.start} → {window.end}")
    if window.viewport_fallback:
        st.caption(
            "No price span inside the default viewport; showing the available window."
        )
    st.plotly_chart(
        build_price_volume_figure(prices, session, window),
        width="stretch",
        config={"displayModeBar": True, "scrollZoom": True, "displaylogo": False},
        key=f"stock_search_price_chart:{ticker}:{session}",
    )
    with st.expander("Historical Price Data"):
        labels = {
            "date": "Date",
            "adjusted_close": "Adjusted Close",
            "volume": "Volume",
            "avg_volume_50": "AvgVol50",
            "ma10": "MA10",
            "ma20": "MA20",
            "ma50": "MA50",
            "ma10w": "MA10W",
        }
        st.dataframe(
            prices.sort_values("date").loc[:, list(labels)].rename(columns=labels),
            hide_index=True,
            width="stretch",
            placeholder="N/A",
        )


def render_stock_search() -> None:
    st.title("Stock Search")
    st.caption(
        "Local historical prices and persisted indicators · No Signal CSV required"
    )
    # Cache source readers separately. No second cache for assembled snapshots
    # or copies of the large price frame in session_state.
    cached_coverage = st.cache_data(
        load_search_coverage, show_spinner=False, max_entries=4
    )
    cached_prices = st.cache_data(
        load_stock_price_history, show_spinner=False, max_entries=16
    )
    cached_rps = st.cache_data(load_rps_for_session, show_spinner=False, max_entries=32)
    cached_caps = st.cache_data(
        load_stock_market_cap, show_spinner=False, max_entries=32
    )
    cached_metadata = st.cache_data(
        load_company_metadata_for_ui, show_spinner=False, max_entries=4
    )
    try:
        manifest_source = LocalFile.inspect(DEFAULT_OUTPUT_ROOT / "manifest.json")
        coverage = cached_coverage(manifest_source)
        require_unchanged_files((manifest_source,))
    except _READ_ERRORS as exc:
        st.error(
            f"Local marketData manifest unavailable; search cannot resolve a session. {exc}"
        )
        return

    st.caption(
        f"Local marketData coverage: {coverage.first_session} → {coverage.latest_session}"
    )
    if "stock_search_ticker_input" not in st.session_state:
        st.session_state["stock_search_ticker_input"] = ""
    if "stock_search_date_input" not in st.session_state:
        st.session_state["stock_search_date_input"] = coverage.latest_session
    saved_date = st.session_state["stock_search_date_input"]
    latest_input_date = coverage.latest_session
    if isinstance(saved_date, date) and pd.notna(saved_date):
        latest_input_date = max(latest_input_date, saved_date)
    with st.form("stock_search_form", enter_to_submit=True):
        ticker_column, date_column, search_column = st.columns([2, 2, 1])
        ticker_input = ticker_column.text_input(
            "Ticker", key="stock_search_ticker_input"
        )
        requested_date = date_column.date_input(
            "Date",
            key="stock_search_date_input",
            min_value=coverage.first_session,
            max_value=latest_input_date,
        )
        submitted = search_column.form_submit_button("Search", type="primary")
    if submitted:
        # Clear before validation: a failed new request must never inherit the
        # last ticker's result. Editable form values are not result identity.
        st.session_state.pop("stock_search_query", None)
        st.session_state.pop("stock_signal_diagnostics", None)
        st.session_state.pop("stock_search_error", None)
        try:
            ticker = normalize_search_ticker(ticker_input)
            resolve_search_session(requested_date, coverage)
        except ValueError as exc:
            st.session_state["stock_search_error"] = str(exc)
        else:
            st.session_state["stock_search_query"] = (ticker, requested_date)
    if error := st.session_state.get("stock_search_error"):
        st.error(error)
    query = st.session_state.get("stock_search_query")
    if query is None:
        return
    ticker, requested_date = query
    try:
        session = resolve_search_session(requested_date, coverage)
    except ValueError as exc:
        st.error(str(exc))
        return

    # A failed source is reported independently and never replaced with an
    # older cached result. Re-inspection on every rerun invalidates source caches.
    prices, rps, caps, metadata = (pd.DataFrame() for _ in range(4))
    try:
        files = stock_price_files(session)
        if files[0] != manifest_source:
            raise ValueError(
                "marketData manifest changed while loading; submit Search again."
            )
        prices = cached_prices(ticker, session, files)
        require_unchanged_files(files)
    except _READ_ERRORS as exc:
        prices = pd.DataFrame()
        st.warning(f"Local prices could not be read for {ticker}: {exc}")
    try:
        files = local_rps_files(session)
        rps = cached_rps(session, files)
        require_unchanged_files(files)
    except _READ_ERRORS as exc:
        rps = pd.DataFrame()
        st.warning(f"Local RPS unavailable: {exc}")
    try:
        files = local_market_cap_files(session)
        caps = cached_caps(ticker, session, files)
        require_unchanged_files(files)
    except _READ_ERRORS as exc:
        caps = pd.DataFrame()
        st.warning(f"Local Market Cap unavailable: {exc}")
    try:
        source = local_company_metadata_file(DEFAULT_METADATA_PATH)
        metadata = cached_metadata(source)
        if source is not None:
            require_unchanged_files((source,))
    except _READ_ERRORS as exc:
        metadata = pd.DataFrame()
        st.warning(f"Company metadata unavailable: {exc}")
    try:
        snapshot = load_stock_snapshot(
            ticker,
            session,
            prices=prices,
            rps_snapshot=rps,
            market_caps=caps,
            metadata=metadata,
        )
    except _READ_ERRORS as exc:
        st.error(f"Unable to assemble snapshot for {ticker} on {session}: {exc}")
        render_stock_price_history(prices, ticker, session)
        render_signal_diagnostics(ticker, session)
        return
    render_stock_snapshot(snapshot, requested_date)
    if not snapshot.has_data and prices.empty:
        st.info(
            f"No valid price or indicator results for {ticker} on {session} or in the chart window."
        )
    else:
        st.session_state["stock_search_last_successful_query"] = query
    render_stock_price_history(prices, ticker, session)
    render_signal_diagnostics(ticker, session)
