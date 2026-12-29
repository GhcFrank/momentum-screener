"""Shared point-in-time price, RPS and MarketCap access for strategy queries.

This layer reads existing stores and never persists data. RPS fallback always
ranks the complete Universe, even when only one ticker's result is requested.
"""

from __future__ import annotations

from collections.abc import Iterable
from datetime import date
from pathlib import Path

import exchange_calendars as xcals  # type: ignore[import-untyped]
import numpy as np
import pandas as pd  # type: ignore[import-untyped]
import pyarrow as pa

from momentum_screener.dataset_identity import (
    DatasetIdentityError,
    require_runtime_identity,
    require_same_generation,
    validate_universe_identity,
)
from momentum_screener.generation_context import require_no_incomplete_activation
from momentum_screener.local_price_data import (
    price_files_in_range,
    read_local_price_rows,
    require_unchanged_files,
)
from momentum_screener.market_cap_storage import (
    DEFAULT_MARKET_CAP_ROOT,
    MarketCapStorageError,
    read_market_cap,
    validate_market_cap_dataset,
)
from momentum_screener.prices import (
    DEFAULT_OUTPUT_ROOT,
    DEFAULT_UNIVERSE,
    PriceUpdateError,
    load_universe,
    read_affected_partitions,
)
from momentum_screener.rps import (
    RPS_CALENDAR_NAME,
    RPS_LOOKBACKS,
    InvalidRpsSessionError,
    RpsTickerNotFoundError,
    _normalize_lookbacks,
    calculate_rps_snapshots,
    resolve_rps_session_dates,
)
from momentum_screener.rps_storage import (
    DEFAULT_RPS_ROOT,
    RPS_MANIFEST_NAME,
    RpsStorageError,
    read_rps_history,
)
from momentum_screener.storage_manifest import load_manifest
from momentum_screener.technical_features import safe_ratio
from momentum_screener.universe import normalize_ticker


class StrategyDataError(RuntimeError):
    """A strategy date range cannot be queried safely."""


_TURNOVER_COLUMNS = (
    "date",
    "ticker",
    "raw_close",
    "volume",
    "market_cap",
    "dollar_volume",
    "turnover",
    "turnover_available",
)


def calculate_turnover_columns(rows: pd.DataFrame) -> pd.DataFrame:
    """Add raw-close turnover diagnostics without changing or dropping rows."""

    required = {"close", "volume", "market_cap"}
    missing = sorted(required.difference(rows.columns))
    if missing:
        raise ValueError(f"Turnover input is missing columns: {missing}")

    result = rows.copy()
    original_attrs = rows.attrs.copy()
    raw_close = pd.to_numeric(result["close"], errors="coerce").astype("float64")
    volume = pd.to_numeric(result["volume"], errors="coerce").astype("float64")
    market_cap = pd.to_numeric(result["market_cap"], errors="coerce").astype("float64")
    result["raw_close"] = raw_close
    result["volume"] = volume
    result["market_cap"] = market_cap
    result["turnover_available"] = (
        np.isfinite(market_cap)
        & market_cap.gt(0)
        & np.isfinite(raw_close)
        & raw_close.gt(0)
        & np.isfinite(volume)
        & volume.ge(0)
    )
    with np.errstate(over="ignore", invalid="ignore"):
        dollar_volume = raw_close * volume
    result["dollar_volume"] = dollar_volume.where(np.isfinite(dollar_volume))
    result["turnover"] = safe_ratio(result["dollar_volume"], market_cap).where(
        result["turnover_available"]
    )
    result.attrs = original_attrs
    return result


def load_session_turnover(
    session: date,
    tickers: Iterable[str],
    *,
    prices_root: Path = DEFAULT_OUTPUT_ROOT,
    market_cap_root: Path = DEFAULT_MARKET_CAP_ROOT,
    universe_path: Path = DEFAULT_UNIVERSE,
    market_cap_rows: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Load one exact session once and calculate turnover for requested tickers."""

    requested = coerce_session_date(session)
    normalized: list[str] = []
    for ticker in tickers:
        value = normalize_ticker(ticker)
        if value is None:
            raise ValueError(f"Invalid ticker for turnover lookup: {ticker!r}")
        if value not in normalized:
            normalized.append(value)
    if not normalized:
        return pd.DataFrame(
            {
                "date": pd.Series(dtype="object"),
                "ticker": pd.Series(dtype="string"),
                "raw_close": pd.Series(dtype="float64"),
                "volume": pd.Series(dtype="float64"),
                "market_cap": pd.Series(dtype="float64"),
                "dollar_volume": pd.Series(dtype="float64"),
                "turnover": pd.Series(dtype="float64"),
                "turnover_available": pd.Series(dtype="bool"),
            }
        ).loc[:, _TURNOVER_COLUMNS]

    prices, _ = load_strategy_price_history(
        start_date=requested,
        end_date=requested,
        required_sessions=1,
        tickers=tuple(normalized),
        prices_root=prices_root,
        universe_path=universe_path,
    )
    prices = prices.loc[
        prices["date"].eq(requested), ["date", "ticker", "close", "volume"]
    ]
    if market_cap_rows is None:
        caps = load_strategy_market_cap(
            (requested,), root=market_cap_root, universe_path=universe_path
        )
    else:
        required_caps = {"date", "ticker", "market_cap"}
        missing_caps = sorted(required_caps.difference(market_cap_rows.columns))
        if missing_caps:
            raise ValueError(f"MarketCap rows are missing columns: {missing_caps}")
        caps = market_cap_rows.loc[:, ["date", "ticker", "market_cap"]].copy()
        caps["date"] = normalize_date_values(caps["date"])
        caps = caps.loc[caps["date"].eq(requested)].copy()
        if caps["ticker"].isna().any():
            raise ValueError("MarketCap rows contain an invalid ticker")
        caps["ticker"] = caps["ticker"].map(normalize_ticker).astype("string")
        if caps["ticker"].isna().any():
            raise ValueError("MarketCap rows contain an invalid ticker")
        if bool(caps.duplicated(["date", "ticker"]).any()):
            raise ValueError("MarketCap rows contain duplicate date/ticker keys")

    keys = pd.DataFrame({"date": requested, "ticker": pd.Series(normalized)})
    prepared = keys.merge(
        prices, on=["date", "ticker"], how="left", validate="one_to_one"
    ).merge(caps, on=["date", "ticker"], how="left", validate="one_to_one")
    return calculate_turnover_columns(prepared).loc[:, _TURNOVER_COLUMNS]


def enrich_signal_turnover(
    rows: pd.DataFrame, turnover_rows: pd.DataFrame
) -> pd.DataFrame:
    """Left-enrich signal rows by exact date/ticker while preserving their attrs."""

    required = {"date", "ticker"}
    missing = sorted(required.difference(rows.columns))
    if missing:
        raise ValueError(f"Signal rows are missing columns: {missing}")
    lookup_required = {"date", "ticker", "turnover"}
    lookup_missing = sorted(lookup_required.difference(turnover_rows.columns))
    if lookup_missing:
        raise ValueError(f"Turnover rows are missing columns: {lookup_missing}")

    result = rows.copy()
    original_attrs = rows.attrs.copy()
    lookup = turnover_rows.loc[:, ["date", "ticker", "turnover"]].copy()
    lookup["date"] = normalize_date_values(lookup["date"])
    if lookup["ticker"].isna().any():
        raise ValueError("Turnover rows contain an invalid ticker")
    lookup["ticker"] = lookup["ticker"].map(normalize_ticker)
    if lookup["ticker"].isna().any():
        raise ValueError("Turnover rows contain an invalid ticker")
    if bool(lookup.duplicated(["date", "ticker"]).any()):
        raise ValueError("Turnover rows contain duplicate date/ticker keys")

    dates = normalize_date_values(result["date"])
    if result["ticker"].isna().any():
        raise ValueError("Signal rows contain an invalid ticker")
    tickers_normalized = result["ticker"].map(normalize_ticker)
    if tickers_normalized.isna().any():
        raise ValueError("Signal rows contain an invalid ticker")
    values = lookup.set_index(["date", "ticker"])["turnover"].reindex(
        pd.MultiIndex.from_arrays([dates, tickers_normalized])
    )
    result["turnover"] = pd.to_numeric(
        pd.Series(values.to_numpy(), index=result.index), errors="coerce"
    ).astype("float64")
    result.attrs = original_attrs
    return result


def _signal_volume_keys(rows: pd.DataFrame) -> pd.DataFrame:
    missing = sorted({"date", "ticker"}.difference(rows.columns))
    if missing:
        raise ValueError(f"Signal volume rows are missing columns: {missing}")
    keys = rows.loc[:, ["date", "ticker"]].copy()
    keys["date"] = normalize_date_values(keys["date"])
    keys["ticker"] = keys["ticker"].map(normalize_ticker)
    if keys["ticker"].isna().any():
        raise ValueError("Signal volume rows contain an invalid ticker")
    return keys


def compute_volume_averages(
    volumes: pd.Series, *, windows: tuple[int, ...] = (20, 50)
) -> pd.DataFrame:
    """Average strictly preceding XNYS volumes without skipping missing sessions.

    The input describes one ticker, indexed by date. Results keep that index and
    order; non-session dates have unavailable averages. A complete calendar grid
    keeps absent observations in every rolling window as NaN.
    """

    if any(
        isinstance(window, bool) or not isinstance(window, int) or window <= 0
        for window in windows
    ):
        raise ValueError("Volume average windows must be positive integers")
    windows = tuple(dict.fromkeys(windows))
    result = pd.DataFrame(
        index=volumes.index,
        columns=[f"avg_volume_{window}" for window in windows],
        dtype="float64",
    )
    if volumes.empty or not windows:
        return result
    dates = pd.Index(normalize_date_values(pd.Series(volumes.index)))
    if dates.has_duplicates:
        raise ValueError("Volume averages contain duplicate dates")
    calendar = xcals.get_calendar(RPS_CALENDAR_NAME)
    sessions = calendar.sessions_in_range(
        pd.Timestamp(min(dates)), pd.Timestamp(max(dates))
    )
    session_dates = pd.Index([session.date() for session in sessions])
    values = pd.to_numeric(volumes, errors="coerce").astype("float64")
    values = values.where(np.isfinite(values) & values.ge(0))
    prior = pd.Series(values.to_numpy(), index=dates).reindex(session_dates).shift(1)
    for window in windows:
        average = prior.rolling(window=window, min_periods=window).mean()
        result[f"avg_volume_{window}"] = average.reindex(dates).to_numpy()
    return result


def load_signal_volumes(
    signal_keys: pd.DataFrame,
    *,
    prices_root: Path = DEFAULT_OUTPUT_ROOT,
    price_rows: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Load exact signal volume and preceding 20/50-session averages for email.

    Duplicate strategy occurrences share one calculation. Each signal-date batch
    projects only volume for its selected tickers and 51-session date range.
    Missing sessions or invalid volumes make the fixed historical window
    unavailable; older observations never substitute for those sessions.
    """

    keys = _signal_volume_keys(signal_keys).drop_duplicates()
    columns = ["date", "ticker", "volume", "avg_volume_20", "avg_volume_50"]
    if keys.empty:
        return pd.DataFrame(columns=columns).astype(
            {column: "float64" for column in columns[2:]}
        )

    results: list[dict[str, object]] = []
    for signal_date, daily_keys in keys.groupby("date", sort=True):
        sessions = resolve_strategy_sessions(signal_date, 51)
        tickers = tuple(daily_keys["ticker"])
        if price_rows is None:
            sources = price_files_in_range(
                sessions[0], signal_date, prices_root=prices_root
            )
            require_unchanged_files(sources)
            source = read_local_price_rows(
                tickers,
                sessions[0],
                signal_date,
                sources[1:],
                columns=("volume",),
            )
            require_unchanged_files(sources)
        else:
            source = price_rows
        if "volume" not in source:
            raise ValueError("Signal volume price rows are missing columns: ['volume']")
        prices = _signal_volume_keys(source)
        prices["volume"] = pd.to_numeric(source["volume"], errors="coerce").astype(
            "float64"
        )
        prices = prices.loc[
            prices["ticker"].isin(tickers) & prices["date"].isin(sessions)
        ].copy()
        if prices.duplicated(["date", "ticker"]).any():
            raise ValueError("Signal volume prices contain duplicate ticker dates")
        prices["volume"] = prices["volume"].where(
            np.isfinite(prices["volume"]) & prices["volume"].ge(0)
        )
        lookup = prices.set_index(["ticker", "date"])["volume"]
        for ticker in tickers:
            volumes = pd.Series(
                lookup.reindex(
                    pd.MultiIndex.from_product([[ticker], sessions])
                ).to_numpy(),
                index=pd.Index(sessions, name="date"),
            )
            averages = compute_volume_averages(volumes).iloc[-1]
            results.append(
                {
                    "date": signal_date,
                    "ticker": ticker,
                    "volume": float(volumes.iloc[-1]),
                    **averages.to_dict(),
                }
            )
    return pd.DataFrame(results, columns=columns)


def enrich_signal_volume(rows: pd.DataFrame, volume_rows: pd.DataFrame) -> pd.DataFrame:
    """Add canonical email volume values without changing signal rows or attrs."""

    keys = _signal_volume_keys(rows)
    lookup = _signal_volume_keys(volume_rows)
    columns = ["volume", "avg_volume_20", "avg_volume_50"]
    missing = sorted(set(columns).difference(volume_rows.columns))
    if missing:
        raise ValueError(f"Signal volume rows are missing columns: {missing}")
    if lookup.duplicated(["date", "ticker"]).any():
        raise ValueError("Signal volume rows contain duplicate date/ticker keys")
    for column in columns:
        values = pd.to_numeric(volume_rows[column], errors="coerce").astype("float64")
        lookup[column] = values.where(np.isfinite(values) & values.ge(0))
    values = lookup.set_index(["date", "ticker"])[columns].reindex(
        pd.MultiIndex.from_frame(keys)
    )
    result = rows.copy()
    for column in columns:
        result[column] = values[column].to_numpy()
    result.attrs = rows.attrs.copy()
    return result


def load_strategy_market_cap(
    sessions: Iterable[date],
    *,
    root: Path = DEFAULT_MARKET_CAP_ROOT,
    universe_path: Path = DEFAULT_UNIVERSE,
    allow_missing_snapshots: bool = False,
) -> pd.DataFrame:
    """Read exact observations, optionally exposing missing snapshots as NaN.

    No warmup snapshots are required. Only exact date/ticker observations are
    returned, with per-session coverage diagnostics for the current Universe.
    Provider-level missing observations are represented by absent rows and
    become NaN after a strategy's left join.
    """

    requested = tuple(sorted(set(sessions)))
    if not requested:
        raise StrategyDataError("MarketCap query requires target sessions")
    universe = load_universe(universe_path)
    if allow_missing_snapshots and not (root / "manifest.json").exists():
        if root.exists() and any(root.iterdir()):
            raise StrategyDataError(
                f"Non-empty MarketCap store has no manifest: {root}"
            )
        rows = pd.DataFrame(columns=["date", "ticker", "market_cap"])
        rows.attrs["session_counts"] = {
            day.isoformat(): {
                "market_cap_available_count": 0,
                "market_cap_missing_ticker_count": len(universe),
            }
            for day in requested
        }
        return rows
    try:
        manifest = validate_market_cap_dataset(root, universe_path=universe_path)
        missing = [
            day.isoformat()
            for day in requested
            if day.isoformat() not in manifest["snapshots"]
        ]
        if missing and not allow_missing_snapshots:
            raise StrategyDataError(
                f"MarketCap snapshots unavailable for {len(missing)} target session(s): "
                + ", ".join(missing[:10])
                + (" ..." if len(missing) > 10 else "")
            )
        rows = read_market_cap(
            start_date=requested[0], end_date=requested[-1], root=root
        )
    except (MarketCapStorageError, OSError, ValueError, pa.ArrowException) as exc:
        raise StrategyDataError(
            f"MarketCap data unavailable for target sessions {requested[0]}..{requested[-1]}: {exc}"
        ) from exc
    rows = rows.loc[rows["date"].isin(requested) & rows["ticker"].isin(universe)].copy()
    counts = rows.groupby("date")["ticker"].nunique()
    rows.attrs["session_counts"] = {
        day.isoformat(): {
            "market_cap_available_count": int(counts.get(day, 0)),
            "market_cap_missing_ticker_count": len(universe) - int(counts.get(day, 0)),
        }
        for day in requested
    }
    return rows


def normalize_date_values(values: pd.Series) -> pd.Series:
    """Normalize dates without filling unavailable rows."""

    normalized = pd.to_datetime(values, errors="coerce")
    if bool(normalized.isna().any()):
        raise ValueError("Strategy input contains invalid dates")
    if normalized.dt.tz is not None:
        normalized = normalized.dt.tz_localize(None)
    return normalized.dt.date


def coerce_session_date(
    value: date | str, *, lookbacks: Iterable[int] = RPS_LOOKBACKS
) -> date:
    """Use the existing RPS date/calendar validation without date fallback."""

    return resolve_rps_session_dates(value, lookbacks=lookbacks).as_of_date


def resolve_history_bounds(
    start_date: date | str | None,
    end_date: date | str | None,
    *,
    prices_root: Path = DEFAULT_OUTPUT_ROOT,
    lookbacks: Iterable[int] = RPS_LOOKBACKS,
) -> tuple[date, date]:
    """Resolve omitted bounds from the validated price manifest."""

    manifest = (
        load_manifest(prices_root / "manifest.json")
        if start_date is None or end_date is None
        else {}
    )
    start = coerce_session_date(
        start_date if start_date is not None else str(manifest["actual_min_date"]),
        lookbacks=lookbacks,
    )
    end = coerce_session_date(
        end_date if end_date is not None else str(manifest["latest_session"]),
        lookbacks=lookbacks,
    )
    if start > end:
        raise StrategyDataError("start_date cannot be after end_date")
    return start, end


def sessions_in_range(start_date: date, end_date: date) -> tuple[date, ...]:
    """Return inclusive XNYS sessions for a non-empty date range."""

    calendar = xcals.get_calendar(RPS_CALENDAR_NAME)
    sessions = calendar.sessions_in_range(
        pd.Timestamp(start_date), pd.Timestamp(end_date)
    )
    result = tuple(value.date() for value in sessions)
    if not result:
        raise InvalidRpsSessionError("Strategy range has no XNYS sessions")
    return result


def resolve_strategy_sessions(end_date: date, count: int) -> tuple[date, ...]:
    """Return up to count sessions ending on an exact XNYS session."""

    if isinstance(count, bool) or not isinstance(count, int) or count <= 0:
        raise ValueError("session count must be a positive integer")
    calendar = xcals.get_calendar(RPS_CALENDAR_NAME)
    session = calendar.date_to_session(pd.Timestamp(end_date), direction="none")
    end_index = int(calendar.sessions.get_loc(session))
    start_index = max(0, end_index - count + 1)
    return tuple(
        value.date() for value in calendar.sessions[start_index : end_index + 1]
    )


def load_strategy_price_history(
    *,
    end_date: date,
    start_date: date | None = None,
    required_sessions: int = 320,
    tickers: tuple[str, ...] | None = None,
    prices_root: Path = DEFAULT_OUTPUT_ROOT,
    universe_path: Path = DEFAULT_UNIVERSE,
    universe: tuple[str, ...] | None = None,
) -> tuple[pd.DataFrame, int]:
    """Load existing validated price partitions with a session warmup.

    Retain the full first year, as Monthly Reversal historically does: sparse
    ticker histories can use those extra rows. Return only requested tickers
    and dates through end_date, plus the loaded distinct-session count. The
    existing partition reader validates against the full Universe before
    projecting tickers; passing candidates as its allowlist would be invalid.
    """

    require_no_incomplete_activation(prices_root.parent.parent)
    load_start = resolve_strategy_sessions(start_date or end_date, required_sessions)[0]
    available_years = sorted(
        int(path.parent.name.removeprefix("year="))
        for path in (prices_root / "daily").glob("year=*/prices.parquet")
        if path.parent.name.removeprefix("year=").isdigit()
    )
    if not available_years or end_date.year not in available_years:
        raise PriceUpdateError(
            f"No complete price partition is available through {end_date.isoformat()}"
        )
    complete_universe = (
        universe if universe is not None else load_universe(universe_path)
    )
    first_year = max(load_start.year, available_years[0])
    rows = read_affected_partitions(
        prices_root,
        tuple(range(first_year, end_date.year + 1)),
        tickers=complete_universe,
    )
    mask = rows["date"].le(end_date)
    if tickers is not None:
        mask &= rows["ticker"].isin(tickers)
    rows = rows.loc[mask].copy()
    return rows, int(rows["date"].nunique())


def merge_prices_and_rps(
    prices: pd.DataFrame,
    rps_rows: pd.DataFrame,
    *,
    lookbacks: Iterable[int] = RPS_LOOKBACKS,
) -> pd.DataFrame:
    """Join exact date/ticker keys without forward filling or duplicate rows."""

    columns = [f"rps{value}" for value in _normalize_lookbacks(lookbacks)]
    left = prices.drop(columns=columns, errors="ignore").copy()
    return left.merge(
        rps_rows.loc[:, ["date", "ticker", *columns]],
        on=["date", "ticker"],
        how="left",
        validate="one_to_one",
    )


def _normalize_rps_rows(
    snapshots: pd.DataFrame,
    *,
    sessions: tuple[date, ...],
    tickers: tuple[str, ...],
) -> pd.DataFrame:
    source = snapshots.reset_index(drop=True).copy()
    if "as_of_date" in source:
        source = source.rename(columns={"as_of_date": "date"})
    missing = sorted({"date", "ticker"}.difference(source.columns))
    if missing:
        raise ValueError(f"RPS snapshots are missing columns: {missing}")
    source["date"] = normalize_date_values(source["date"])
    source["ticker"] = source["ticker"].astype(str)
    source = source.loc[source["date"].isin(sessions)]
    if bool(source.duplicated(["date", "ticker"]).any()):
        raise ValueError("RPS snapshots contain duplicate date/ticker rows")
    return source.set_index(["date", "ticker"])


def load_or_calculate_rps(
    sessions: Iterable[date],
    *,
    lookbacks: Iterable[int] = RPS_LOOKBACKS,
    prices_root: Path = DEFAULT_OUTPUT_ROOT,
    universe_path: Path = DEFAULT_UNIVERSE,
    price_rows: pd.DataFrame | None = None,
    universe: tuple[str, ...] | None = None,
    rps_root: Path | None = DEFAULT_RPS_ROOT,
    rps_snapshots: pd.DataFrame | None = None,
    result_tickers: tuple[str, ...] | None = None,
) -> pd.DataFrame:
    """Reuse only complete, identity-matched RPS cross sections.

    A horizon is reusable only if every target Universe ticker is present for
    that session. Partial rankings are discarded as a whole, never patched with
    newly calculated ranks. Explicit NaN and INVALID_RPS remain valid results in
    a complete injected cross section. Projection happens after full validation.
    """

    require_no_incomplete_activation(prices_root.parent.parent)
    horizons = _normalize_lookbacks(lookbacks)
    session_tuple = tuple(sorted(set(sessions)))
    if not session_tuple:
        raise InvalidRpsSessionError("sessions must contain at least one session")
    complete_universe = (
        universe if universe is not None else load_universe(universe_path)
    )
    tickers = result_tickers if result_tickers is not None else complete_universe
    unknown = sorted(set(tickers).difference(complete_universe))
    if unknown:
        raise RpsTickerNotFoundError(
            f"Requested result tickers are outside the Universe: {unknown}"
        )
    target_manifest = None
    path = prices_root / "manifest.json"
    if path.is_file():
        candidate = load_manifest(path)
        try:
            validate_universe_identity(candidate, complete_universe)
        except DatasetIdentityError:
            # Explicit standalone fixtures may supply their own complete price
            # frame. A rebuilt dataset can never be bypassed this way.
            if universe is None or candidate.get("rebuild_id") is not None:
                raise
        else:
            if universe is None or candidate.get("rebuild_id") is not None:
                require_runtime_identity(candidate, universe_path)
            target_manifest = candidate
    columns = [f"rps{value}" for value in horizons]
    expected = pd.MultiIndex.from_product(
        [session_tuple, complete_universe], names=["date", "ticker"]
    )
    stored = pd.DataFrame(index=expected, columns=columns, dtype="float64")
    covered: set[tuple[date, str]] = set()

    def fill_complete(rows: pd.DataFrame) -> None:
        normalized = _normalize_rps_rows(
            rows, sessions=session_tuple, tickers=complete_universe
        )
        for day, daily in normalized.groupby(level="date", sort=False):
            if set(daily.index.get_level_values("ticker")) != set(complete_universe):
                continue
            for column in columns:
                if column not in daily or (day, column) in covered:
                    continue
                related = [column]
                horizon = column.removeprefix("rps")
                related += [
                    name
                    for name in (f"return_{horizon}", f"rps{horizon}_base_date")
                    if name in daily
                ]
                for name in related:
                    if name not in stored:
                        stored[name] = pd.Series(
                            index=expected, dtype=daily[name].dtype
                        )
                    stored.loc[daily.index, name] = daily[name]
                covered.add((day, column))

    def injected_identity_matches(rows: pd.DataFrame) -> bool:
        context = rows.attrs
        if target_manifest is not None:
            if context.get("rebuild_id") != target_manifest.get("rebuild_id"):
                return False
            stamped = context.get("universe_sha256")
            if stamped is not None and stamped != target_manifest["universe_sha256"]:
                return False
        elif context.get("rebuild_id") is not None:
            return False
        members = context.get("universe_tickers")
        return members is None or set(members) == set(complete_universe)

    if rps_snapshots is not None and injected_identity_matches(rps_snapshots):
        fill_complete(rps_snapshots)
    if len(covered) < len(session_tuple) * len(columns) and rps_root is not None:
        if (rps_root / RPS_MANIFEST_NAME).is_file():
            from momentum_screener.rps_storage import load_rps_manifest

            cached_manifest = load_rps_manifest(rps_root)
            validate_universe_identity(cached_manifest, complete_universe)
            if target_manifest is None:
                if cached_manifest.get("rebuild_id") is not None:
                    raise DatasetIdentityError(
                        "Cannot verify RPS generation without Prices manifest"
                    )
            else:
                require_same_generation(target_manifest, cached_manifest)
            fill_complete(
                read_rps_history(
                    tickers=None,
                    start_date=session_tuple[0],
                    end_date=session_tuple[-1],
                    root=rps_root,
                )
            )
        elif rps_root.exists() and any(rps_root.iterdir()):
            raise RpsStorageError(
                f"Non-empty RPS root has no valid manifest: {rps_root}"
            )

    missing_sessions = tuple(
        day
        for day in session_tuple
        if any((day, column) not in covered for column in columns)
    )
    if missing_sessions:
        calculated = calculate_rps_snapshots(
            missing_sessions,
            lookbacks=horizons,
            prices_root=prices_root,
            universe_path=universe_path,
            price_rows=price_rows,
            universe=complete_universe,
            result_tickers=None,
        )
        fill_complete(calculated)
    if len(covered) != len(session_tuple) * len(columns):
        raise StrategyDataError(
            "RPS calculation did not return complete target cross sections"
        )
    result = stored.reset_index()
    result = result.loc[result["ticker"].isin(tickers)].sort_values(
        ["date", "ticker"], kind="mergesort", ignore_index=True
    )
    for column in columns:
        result[column] = pd.to_numeric(result[column], errors="coerce").astype(
            "float64"
        )
    result.attrs["universe_tickers"] = complete_universe
    if target_manifest is not None:
        result.attrs.update(
            {
                name: target_manifest.get(name)
                for name in ("rebuild_id", "universe_hash_version", "universe_sha256")
            }
        )
    return result
