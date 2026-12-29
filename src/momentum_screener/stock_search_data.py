"""Independent, read-only stock snapshots and bounded local price history.

No Streamlit, signals, Universe membership, downloads or persistence. History
and snapshots have separate interfaces so another date/ticker series (such as
persisted RPS history) can be added without changing snapshot assembly.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path

import exchange_calendars as xcals
import numpy as np
import pandas as pd

from momentum_screener.generation_context import require_no_incomplete_activation
from momentum_screener.local_price_data import LocalFile, require_unchanged_files
from momentum_screener.market_cap_storage import (
    DEFAULT_MARKET_CAP_ROOT,
    read_market_cap,
)
from momentum_screener.prices import DEFAULT_OUTPUT_ROOT
from momentum_screener.rps import RPS_CALENDAR_NAME
from momentum_screener.signal_ui_data import (
    build_ticker_rps_table,
    local_price_files,
    read_local_prices,
)
from momentum_screener.storage_manifest import load_manifest
from momentum_screener.strategy_data import calculate_turnover_columns
from momentum_screener.universe import normalize_ticker


@dataclass(frozen=True)
class SearchCoverage:
    first_session: date
    latest_session: date


@dataclass(frozen=True)
class StockSnapshot:
    ticker: str
    session: date
    values: dict[str, float]
    sector: str | None
    industry: str | None
    company_name: str | None
    warnings: tuple[str, ...]

    @property
    def has_data(self) -> bool:
        return any(np.isfinite(value) for value in self.values.values())


def normalize_search_ticker(value: object) -> str:
    ticker = normalize_ticker(value)
    if ticker is None:
        raise ValueError("Invalid ticker. Enter a valid local stock symbol.")
    return ticker


def load_search_coverage(source: LocalFile) -> SearchCoverage:
    """Read committed marketData bounds, guarded by a manifest cache identity."""
    require_no_incomplete_activation(Path(source.path).parent.parent.parent)
    require_unchanged_files((source,))
    manifest = load_manifest(Path(source.path))
    result = SearchCoverage(
        date.fromisoformat(manifest["actual_min_date"]),
        date.fromisoformat(manifest["latest_session"]),
    )
    require_unchanged_files((source,))
    return result


def resolve_search_session(requested_date: date, coverage: SearchCoverage) -> date:
    """Resolve only calendar closures; never clamp an unavailable session.

    The requested calendar date must itself be within committed local bounds.
    In particular, dates after latest_session are not silently moved backward.
    """
    if (
        not isinstance(requested_date, date)
        or isinstance(requested_date, datetime)
        or pd.isna(requested_date)
    ):
        raise ValueError("Enter a valid requested date.")
    if not coverage.first_session <= requested_date <= coverage.latest_session:
        raise ValueError(
            f"Requested date {requested_date} is outside local marketData coverage "
            f"({coverage.first_session} to {coverage.latest_session})."
        )
    calendar = xcals.get_calendar(RPS_CALENDAR_NAME)
    try:
        session = calendar.date_to_session(
            pd.Timestamp(requested_date), direction="previous"
        ).date()
    except ValueError as exc:
        raise ValueError(
            f"XNYS calendar cannot resolve {requested_date}: {exc}"
        ) from exc
    if session < coverage.first_session:
        raise ValueError(
            "The preceding XNYS session is outside local marketData coverage."
        )
    return session


def stock_price_files(
    session: date, prices_root: Path = DEFAULT_OUTPUT_ROOT
) -> tuple[LocalFile, ...]:
    """Include the manifest and only the shared chart/warm-up year partitions."""
    manifest = LocalFile.inspect(prices_root / "manifest.json")
    files = (manifest, *local_price_files(session, prices_root))
    require_unchanged_files(files)
    return files


def load_stock_price_history(
    ticker: str, session: date, files: tuple[LocalFile, ...]
) -> pd.DataFrame:
    """One projected ticker read, shared MA/volume warm-up and chart bounds.

    Includes date/ticker keys for future historical indicator joins. The anchor
    session defines the common -2y/+1y range; PriceWindow clips its viewport.
    """
    ticker = normalize_search_ticker(ticker)
    require_unchanged_files(files)
    partitions = tuple(item for item in files if Path(item.path).suffix == ".parquet")
    prices = read_local_prices(ticker, session, partitions, include_raw_close=True)
    prices.insert(1, "ticker", ticker)
    require_unchanged_files(files)
    return prices


def load_stock_market_cap(
    ticker: str,
    session: date,
    files: tuple[LocalFile, ...],
    root: Path = DEFAULT_MARKET_CAP_ROOT,
) -> pd.DataFrame:
    """One exact-session cap query; no second price read for turnover."""
    ticker = normalize_search_ticker(ticker)
    require_unchanged_files(files)
    caps = (
        read_market_cap(
            tickers=(ticker,), start_date=session, end_date=session, root=root
        )
        if files
        else pd.DataFrame(columns=["date", "ticker", "market_cap"])
    )
    require_unchanged_files(files)
    return caps


def _number(
    value: object, *, positive: bool = False, nonnegative: bool = False
) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return float("nan")
    if (
        not np.isfinite(result)
        or (positive and result <= 0)
        or (nonnegative and result < 0)
    ):
        return float("nan")
    return result


def _session_rows(frame: pd.DataFrame, ticker: str, session: date) -> pd.DataFrame:
    if frame.empty:
        return frame
    if not {"date", "ticker"}.issubset(frame.columns):
        raise ValueError("Stock source requires date/ticker keys.")
    dates = pd.to_datetime(frame["date"], errors="raise").dt.date
    rows = frame.loc[frame["ticker"].eq(ticker) & dates.eq(session)]
    if len(rows) > 1:
        raise ValueError(f"Duplicate observations for {ticker} on {session}.")
    return rows


def load_stock_snapshot(
    ticker: str,
    session: date,
    *,
    prices: pd.DataFrame,
    rps_snapshot: pd.DataFrame,
    market_caps: pd.DataFrame,
    metadata: pd.DataFrame,
) -> StockSnapshot:
    """Assemble exact-session metrics from separately loaded/cached sources.

    Shared history calculations are causal. The only extra price calculation
    is Daily Change, which explicitly requires the previous official session.
    Future chart rows and other sessions' RPS/caps cannot fill a snapshot.
    """
    ticker = normalize_search_ticker(ticker)
    names = (
        "close",
        "adjusted_close",
        "daily_change_pct",
        "volume",
        "avg_volume_50",
        "ma10",
        "ma20",
        "ma50",
        "ma10w",
        "rps50",
        "rps120",
        "rps250",
        "market_cap",
        "turnover",
    )
    values = dict.fromkeys(names, float("nan"))
    warnings = []
    current = _session_rows(prices, ticker, session)
    if current.empty:
        warnings.append(
            f"No price for {ticker} on {session}; no earlier price was substituted."
        )
    else:
        row = current.iloc[0]
        for name in ("close", "adjusted_close", "ma10", "ma20", "ma50", "ma10w"):
            values[name] = _number(row.get(name), positive=True)
        for name in ("volume", "avg_volume_50"):
            values[name] = _number(row.get(name), nonnegative=True)
        previous_session = (
            xcals.get_calendar(RPS_CALENDAR_NAME)
            .previous_session(pd.Timestamp(session))
            .date()
        )
        previous = _session_rows(prices, ticker, previous_session)
        previous_close = (
            _number(previous.iloc[0].get("adjusted_close"), positive=True)
            if not previous.empty
            else float("nan")
        )
        if np.isfinite(previous_close):
            values["daily_change_pct"] = _number(
                (values["adjusted_close"] / previous_close - 1) * 100
            )
        else:
            warnings.append(
                f"No adjusted close for previous XNYS session {previous_session}; Daily Change is N/A."
            )

    rps = build_ticker_rps_table(
        (ticker,), _session_rows(rps_snapshot, ticker, session)
    )
    for name in ("rps50", "rps120", "rps250"):
        values[name] = _number(rps.iloc[0][name.upper()])
    if not any(np.isfinite(values[name]) for name in ("rps50", "rps120", "rps250")):
        warnings.append(
            f"Persisted RPS is missing or invalid for {ticker} on {session}."
        )

    cap = _session_rows(market_caps, ticker, session)
    if not cap.empty:
        values["market_cap"] = _number(cap.iloc[0].get("market_cap"), positive=True)
    if not np.isfinite(values["market_cap"]):
        warnings.append(
            f"No valid Market Cap for {ticker} on {session}; Turnover is N/A."
        )
    values["turnover"] = _number(
        calculate_turnover_columns(
            pd.DataFrame(
                [
                    {
                        "close": values["close"],
                        "volume": values["volume"],
                        "market_cap": values["market_cap"],
                    }
                ]
            )
        )["turnover"].iloc[0]
    )

    company = (
        metadata.loc[metadata["ticker"].eq(ticker)]
        if "ticker" in metadata
        else metadata.iloc[:0]
    )
    if len(company) > 1:
        raise ValueError(f"Duplicate company metadata for {ticker}.")

    def text(name: str) -> str | None:
        value = company.iloc[0].get(name) if not company.empty else None
        return str(value).strip() or None if pd.notna(value) else None

    return StockSnapshot(
        ticker,
        session,
        values,
        text("sector"),
        text("industry"),
        text("company_name"),
        tuple(warnings),
    )
