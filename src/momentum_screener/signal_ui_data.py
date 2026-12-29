"""Local CSV normalization and bounded price reads for signal research.

No Signal Store queries, strategy computation, downloads, or persistence.
Keep this data adapter separate from Streamlit so another signal source can
later supply the same normalized frame.
"""

from __future__ import annotations

from collections.abc import Collection, Mapping, MutableMapping, Sequence
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from stat import S_ISDIR, S_ISREG

import exchange_calendars as xcals
import numpy as np
import pandas as pd

from momentum_screener.company_metadata import (
    METADATA_COLUMNS,
    enrich_company_metadata,
    format_metadata_value,
    load_company_metadata,
)
from momentum_screener.generation_context import validate_manifest_generations
from momentum_screener.local_price_data import (
    LocalFile,
    price_files_in_range,
    read_local_price_rows,
)
from momentum_screener.market_cap_storage import (
    DEFAULT_MARKET_CAP_ROOT,
    MARKET_CAP_MANIFEST_NAME,
    MARKET_CAP_SCHEMA,
    load_market_cap_manifest,
    read_market_cap,
)
from momentum_screener.prices import DEFAULT_OUTPUT_ROOT
from momentum_screener.rps import RPS_CALENDAR_NAME, RPS_LOOKBACKS
from momentum_screener.rps_storage import (
    DEFAULT_RPS_ROOT,
    RPS_MANIFEST_NAME,
    RpsStorageError,
    load_rps_manifest,
    read_rps_snapshot,
)
from momentum_screener.storage_manifest import resolve_local_asset_path
from momentum_screener.strategy_data import (
    calculate_turnover_columns,
    compute_volume_averages,
    resolve_strategy_sessions,
)
from momentum_screener.universe import normalize_ticker

SIGNAL_KEY = ["session", "strategy_id", "ticker"]
SELECTION_CLEAR_MARKER_COLUMN = "__selection_clear_marker__"
HiddenTickerContext = tuple[str, tuple[str, ...]]
TickerTableContext = tuple[int, str, tuple[str, ...]]


def discover_signal_csvs(paths: Sequence[str]) -> tuple[list[Path], list[str]]:
    """Discover local CSV files without reading contents or recursing into folders.

    Preserve input order; sort each directory's immediate entries by filename.
    Return resolved paths only once, plus warnings for unusable inputs. A bad
    path or directory entry does not block discovery from the remaining paths.
    """

    discovered: list[Path] = []
    warnings: list[str] = []
    seen: set[Path] = set()

    def add_csv(path: Path) -> bool:
        try:
            if not S_ISREG(path.stat().st_mode):
                return False
            resolved = path.resolve()
        except (OSError, ValueError, RuntimeError) as exc:
            warnings.append(f"Unable to inspect CSV: {path}: {exc}")
            return False
        if resolved not in seen:
            seen.add(resolved)
            discovered.append(resolved)
        return True

    for raw_path in paths:
        text = raw_path.strip()
        if not text:
            continue
        try:
            path = Path(text).expanduser()
            mode = path.stat().st_mode
            if S_ISDIR(mode):
                # Only immediate children; directories (including *.csv folders)
                # are never traversed, even when they contain more signal files.
                entries = sorted(path.iterdir())
                count = sum(
                    add_csv(entry)
                    for entry in entries
                    if entry.suffix.lower() == ".csv"
                )
                if not count:
                    warnings.append(f"No CSV files found in: {path}")
            elif S_ISREG(mode):
                if path.suffix.lower() == ".csv":
                    add_csv(path)
                else:
                    warnings.append(f"Unsupported file type: {path}")
            else:
                warnings.append(f"Not a regular file or directory: {path}")
        except FileNotFoundError:
            warnings.append(f"Path does not exist: {text}")
        except (OSError, ValueError, RuntimeError) as exc:
            warnings.append(f"Unable to inspect path: {text}: {exc}")
    return discovered, warnings


def read_signal_csv(source: LocalFile) -> tuple[pd.DataFrame, list[str]]:
    """Normalize one CSV; preserve diagnostics and report discarded rows."""

    if LocalFile.inspect(source.path) != source:
        raise ValueError("CSV changed while loading; click Load Signals again.")
    frame = pd.read_csv(
        source.path,
        encoding="utf-8-sig",
        dtype={
            "session": "string",
            "date": "string",
            "ticker": "string",
            "strategy_id": "string",
            "strategy_version": "string",
        },
        keep_default_na=False,  # A ticker such as NA is a symbol, not a null.
    )
    date_column = "session" if "session" in frame else "date"
    if date_column not in frame or "ticker" not in frame:
        raise ValueError("CSV requires 'session' (or 'date') and 'ticker' columns.")
    if frame.empty:
        raise ValueError("CSV contains no signal rows.")

    dates = pd.to_datetime(frame[date_column], format="mixed", errors="coerce")
    try:
        # Preserve the calendar date if all timestamps carry the same timezone.
        frame["session"] = dates.dt.tz_localize(None).dt.normalize()
    except (AttributeError, TypeError, ValueError) as exc:
        raise ValueError(
            "Dates must use consistent, parseable calendar dates."
        ) from exc
    frame["ticker"] = frame["ticker"].astype("string").str.strip().str.upper()
    invalid_dates = frame["session"].isna()
    invalid_tickers = frame["ticker"].isna() | frame["ticker"].eq("")
    warnings = []
    if invalid_dates.any():
        warnings.append(
            f"Ignored {int(invalid_dates.sum())} row(s) with invalid dates."
        )
    if invalid_tickers.any():
        warnings.append(
            f"Ignored {int(invalid_tickers.sum())} row(s) with empty tickers."
        )
    frame = frame.loc[~(invalid_dates | invalid_tickers)].copy()
    if frame.empty:
        raise ValueError(
            "CSV contains no valid signal rows (invalid dates or tickers)."
        )

    fallback = Path(source.path).stem
    if "strategy_id" not in frame:
        frame["strategy_id"] = fallback
    else:
        strategy = frame["strategy_id"].str.strip()
        missing = strategy.isna() | strategy.eq("")
        if missing.any():
            warnings.append(
                f"Used filename '{fallback}' for {int(missing.sum())} missing strategy id(s)."
            )
        frame["strategy_id"] = strategy.mask(missing, fallback)
    if "strategy_version" not in frame:
        frame["strategy_version"] = pd.NA
    # Normalize blank diagnostics to missing, including unioned CSV columns.
    frame = frame.replace("", pd.NA)
    if "signal_streak" not in frame:
        frame["signal_streak"] = pd.Series(pd.NA, index=frame.index, dtype="Int64")
    else:
        streak = pd.to_numeric(frame["signal_streak"], errors="coerce")
        invalid = streak.notna() & (~streak.ge(1) | ~streak.eq(streak.round()))
        if invalid.any():
            warnings.append(
                f"Displayed N/A for {int(invalid.sum())} invalid signal streak value(s)."
            )
        frame["signal_streak"] = streak.mask(invalid).astype("Int64")
    frame["source_file"] = source.path
    if LocalFile.inspect(source.path) != source:
        raise ValueError("CSV changed while loading; click Load Signals again.")
    return frame.reset_index(drop=True), warnings


def combine_signals(frames: list[pd.DataFrame]) -> tuple[pd.DataFrame, list[str]]:
    """Union diagnostics; keep the first logical row and warn about conflicts."""

    if not frames:
        return pd.DataFrame(
            columns=[
                *SIGNAL_KEY,
                "strategy_version",
                "signal_streak",
                "source_file",
            ]
        ), []
    combined = pd.concat(frames, ignore_index=True, sort=False)
    duplicated = combined.duplicated(SIGNAL_KEY, keep=False)
    warnings = []
    if duplicated.any():
        # Provenance and the original date alias do not constitute diagnostics.
        compared = [c for c in combined if c not in {"source_file", "date"}]
        distinct = combined.loc[duplicated, compared].drop_duplicates()
        conflicting = distinct.loc[distinct.duplicated(SIGNAL_KEY, keep=False)]
        count = len(conflicting[SIGNAL_KEY].drop_duplicates())
        if count:
            warnings.append(
                f"{count} duplicate signal key(s) have conflicting diagnostics or metadata. "
                "Kept the first row in CSV path/row order; no fields were merged."
            )
        removed = int(combined.duplicated(SIGNAL_KEY).sum())
        warnings.append(
            f"Removed {removed} duplicate signal row(s); kept the first row."
        )
    return combined.drop_duplicates(SIGNAL_KEY, keep="first").reset_index(
        drop=True
    ), warnings


def filter_tickers_by_strategies(
    signals: pd.DataFrame, session: date, selected_strategies: Sequence[str]
) -> list[str]:
    """Return sorted unique tickers present in EVERY selected strategy that day.

    An empty selection or a strategy with no rows that day yields no matches.
    Duplicate rows within one strategy cannot substitute for another strategy.
    """

    selected = set(selected_strategies)
    if not selected or signals.empty:
        return []
    rows = signals.loc[
        signals["session"].eq(pd.Timestamp(session))
        & signals["strategy_id"].isin(selected)
    ]
    counts = rows.groupby("ticker")["strategy_id"].nunique()
    return sorted(counts.index[counts.eq(len(selected))].tolist())


def hidden_ticker_context(
    session: date, selected_strategies: Sequence[str]
) -> HiddenTickerContext:
    """Identify one date/strategy-combination presentation context."""

    return session.isoformat(), tuple(sorted(set(selected_strategies)))


def filter_hidden_tickers(
    tickers: Sequence[str],
    hidden_by_context: Mapping[HiddenTickerContext, Collection[str]],
    session: date,
    selected_strategies: Sequence[str],
) -> list[str]:
    """Exclude session-only UI choices without changing signal semantics."""

    hidden = set(
        hidden_by_context.get(hidden_ticker_context(session, selected_strategies), ())
    )
    return [ticker for ticker in tickers if ticker not in hidden]


def ticker_table_context(
    load_revision: int, session: date, selected_strategies: Sequence[str]
) -> TickerTableContext:
    """Identify the dataset/date/strategy widget, independent of visible rows."""

    return (
        load_revision,
        session.isoformat(),
        tuple(sorted(set(selected_strategies))),
    )


def ticker_table_key(context: TickerTableContext) -> str:
    """Return the stable Streamlit key for one genuine table context."""

    revision, session, strategies = context
    return f"ticker_results:{revision}:{session}:{'|'.join(strategies)}"


def ticker_table_selection_clear_key(context: TickerTableContext) -> str:
    """Return the pending-clear key scoped to one stable table context."""

    return f"{ticker_table_key(context)}:selection_clear_pending"


def cleared_table_selection() -> dict[str, dict[str, list[object]]]:
    """Construct the Streamlit 1.63 dataframe selection state."""

    return {"selection": {"rows": [], "columns": [], "cells": []}}


def _selection_clear_state(
    use_marker: bool,
) -> dict[str, dict[str, list[object]]]:
    """Return a frontend-empty selection pulse distinct from the prior clear."""

    state = cleared_table_selection()
    if use_marker:
        # Streamlit 1.63 ignores repeated identical selection_state JSON. This
        # cell targets a hidden column, so the frontend resolves it to an empty
        # grid selection while still observing a different programmatic state.
        state["selection"]["cells"] = [[0, SELECTION_CLEAR_MARKER_COLUMN]]
    return state


def consume_selection_clear_pending(
    state: MutableMapping[str, object], pending_key: str
) -> dict[str, dict[str, list[object]]] | None:
    """Consume a pending flag and return state to apply before dataframe render."""

    if not state.pop(pending_key, False):
        return None
    pulse_key = f"{pending_key}:pulse"
    use_marker = bool(state.get(pulse_key, False))
    state[pulse_key] = not use_marker
    return _selection_clear_state(use_marker)


def apply_hide_selection(
    hidden_by_context: MutableMapping[HiddenTickerContext, set[str]],
    context: HiddenTickerContext,
    tickers_by_position: Sequence[str],
    selected_rows: Sequence[int],
) -> bool:
    """Resolve original row positions to ticker identities and record them."""

    selected = {
        tickers_by_position[position]
        for position in selected_rows
        if 0 <= position < len(tickers_by_position)
    }
    if selected:
        hidden_by_context.setdefault(context, set()).update(selected)
    return bool(selected)


def build_signal_streak_table(
    tickers: Sequence[str],
    signals: pd.DataFrame,
    session: date,
    selected_strategies: Sequence[str],
    display_names: dict[str, str],
) -> pd.DataFrame:
    """Build display-only streak columns for one strategy or an intersection."""

    table = pd.DataFrame({"Ticker": sorted(set(tickers))})
    strategy_ids = tuple(dict.fromkeys(selected_strategies))
    rows = signals.loc[
        signals["session"].eq(pd.Timestamp(session))
        & signals["strategy_id"].isin(strategy_ids)
    ]
    for strategy_id in strategy_ids:
        selected = rows.loc[rows["strategy_id"].eq(strategy_id)]
        if selected["ticker"].duplicated().any():
            raise ValueError(f"Duplicate signal streak rows for {strategy_id}.")
        lookup = selected.set_index("ticker")["signal_streak"]
        column = (
            "Streak"
            if len(strategy_ids) == 1
            else f"{display_names.get(strategy_id, strategy_id)} Streak"
        )
        table[column] = pd.array(table["Ticker"].map(lookup), dtype="Int64")
    return table


def local_rps_files(
    session: date, root: Path = DEFAULT_RPS_ROOT
) -> tuple[LocalFile, ...]:
    """Fingerprint the manifest and session's asset without duplicating its layout."""

    files = [LocalFile.inspect(root / RPS_MANIFEST_NAME)]
    if root == DEFAULT_RPS_ROOT:
        files.append(LocalFile.inspect(DEFAULT_OUTPUT_ROOT / "manifest.json"))
    manifest = load_rps_manifest(root)
    asset = manifest["assets"].get(str(session.year))
    if asset is not None:
        files.append(
            LocalFile.inspect(resolve_local_asset_path(root, asset["local_path"]))
        )
    return tuple(files)


def load_rps_for_session(
    session: date, files: tuple[LocalFile, ...], root: Path = DEFAULT_RPS_ROOT
) -> pd.DataFrame:
    """Read one complete local snapshot for caching, never calculate missing RPS.

    Include local_rps_files() in the cache key so edits and atomic replacements
    invalidate it. Storage errors propagate to the UI, which keeps tickers and
    displays missing RPS; an absent session already returns an empty snapshot.
    """

    if any(LocalFile.inspect(source.path) != source for source in files):
        raise RpsStorageError("Local RPS changed while loading; retry the selection.")
    if root == DEFAULT_RPS_ROOT:
        validate_manifest_generations(DEFAULT_OUTPUT_ROOT, root)
    snapshot = read_rps_snapshot(session, root=root)
    if any(LocalFile.inspect(source.path) != source for source in files):
        raise RpsStorageError("Local RPS changed while loading; retry the selection.")
    return snapshot


def build_ticker_rps_table(
    tickers: Sequence[str], snapshot: pd.DataFrame
) -> pd.DataFrame:
    """Join one session's RPS onto unique tickers, retaining every missing value.

    Read only snapshot values, never strategy CSV diagnostics. INVALID_RPS (-1),
    missing fields/rows, and nonfinite or out-of-range scores become NaN.
    """

    columns = [f"rps{lookback}" for lookback in RPS_LOOKBACKS]
    source = snapshot.reindex(columns=["ticker", *columns]).set_index("ticker")
    if source.index.has_duplicates:
        raise ValueError("RPS snapshot contains duplicate tickers.")
    table = source.reindex(pd.Index(sorted(set(tickers)), name="ticker"))
    for column in columns:
        values = pd.to_numeric(table[column], errors="coerce").astype("float64")
        table[column] = values.where(values.between(0, 100))
    return table.reset_index().rename(
        columns={"ticker": "Ticker", **{column: column.upper() for column in columns}}
    )


def local_company_metadata_file(
    path: Path,
) -> LocalFile | None:
    """Return a cache identity for the tracked metadata CSV, if it exists."""

    try:
        return LocalFile.inspect(path)
    except FileNotFoundError:
        return None


def load_company_metadata_for_ui(source: LocalFile | None) -> pd.DataFrame:
    """Load one fingerprinted metadata file for Streamlit caching."""

    if source is None:
        return pd.DataFrame(
            {column: pd.Series(dtype="string") for column in METADATA_COLUMNS}
        )
    if LocalFile.inspect(source.path) != source:
        raise ValueError("Company metadata changed while loading; retry the selection.")
    metadata = load_company_metadata(Path(source.path))
    if LocalFile.inspect(source.path) != source:
        raise ValueError("Company metadata changed while loading; retry the selection.")
    return metadata


def enrich_ticker_table_with_metadata(
    table: pd.DataFrame, metadata: pd.DataFrame
) -> pd.DataFrame:
    """Add display classifications with ticker rows as the left-hand side."""

    if "Ticker" not in table:
        raise ValueError("Ticker table is missing the 'Ticker' column")
    enriched = enrich_company_metadata(
        table.rename(columns={"Ticker": "ticker"}), metadata
    ).rename(columns={"ticker": "Ticker", "sector": "Sector", "industry": "Industry"})
    enriched["Sector"] = enriched["Sector"].map(format_metadata_value)
    enriched["Industry"] = enriched["Industry"].map(format_metadata_value)
    enriched = enriched.drop(columns="updated_at", errors="ignore")
    remaining = [
        column
        for column in enriched.columns
        if column not in {"Ticker", "Sector", "Industry"}
    ]
    return enriched.loc[:, ["Ticker", "Sector", "Industry", *remaining]]


def local_market_cap_files(
    session: date, root: Path = DEFAULT_MARKET_CAP_ROOT
) -> tuple[LocalFile, ...]:
    """Fingerprint the MarketCap manifest and the requested year's asset.

    A completely absent local MarketCap store is normal for older research
    environments and returns an empty cache identity. Once a Release is pulled,
    the new manifest and partition identities produce a different cache key.
    """

    if not root.exists():
        return ()
    manifest_path = root / MARKET_CAP_MANIFEST_NAME
    source = LocalFile.inspect(manifest_path)
    manifest = load_market_cap_manifest(root)
    files = [source]
    asset = manifest["assets"].get(str(session.year))
    if asset is not None:
        files.append(
            LocalFile.inspect(resolve_local_asset_path(root, asset["local_path"]))
        )
    if any(LocalFile.inspect(item.path) != item for item in files):
        raise ValueError("Local MarketCap changed while loading; retry the selection.")
    return tuple(files)


def load_turnover_for_session(
    session: date,
    tickers: Sequence[str],
    price_files: tuple[LocalFile, ...],
    market_cap_files: tuple[LocalFile, ...],
    market_cap_root: Path = DEFAULT_MARKET_CAP_ROOT,
) -> pd.DataFrame:
    """Calculate exact-session UI turnover while retaining every requested ticker.

    Turnover is the project's MarketCap proxy ``raw close * volume / market_cap``.
    It is dynamically enriched for display and never read from or written to a
    signal CSV. Missing MarketCap stores, sessions and ticker observations remain
    float NaN; malformed stores and changed cache inputs still raise to the UI.
    """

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
                "ticker": pd.Series(dtype="string"),
                "turnover": pd.Series(dtype="float64"),
            }
        )

    sources = (*price_files, *market_cap_files)
    if any(LocalFile.inspect(item.path) != item for item in sources):
        raise ValueError("Local turnover inputs changed; retry the selection.")
    price_partitions = tuple(
        item for item in price_files if Path(item.path).suffix == ".parquet"
    )
    prices = read_local_price_rows(
        normalized,
        session,
        session,
        price_partitions,
        columns=("close", "volume"),
    )
    caps = (
        read_market_cap(
            tickers=normalized,
            start_date=session,
            end_date=session,
            root=market_cap_root,
        )
        if market_cap_files
        else MARKET_CAP_SCHEMA.empty_table().to_pandas()
    )
    keys = pd.DataFrame(
        {
            "date": session,
            "ticker": pd.Series(normalized, dtype="string"),
        }
    )
    prepared = keys.merge(
        prices.loc[:, ["date", "ticker", "close", "volume"]],
        on=["date", "ticker"],
        how="left",
        validate="one_to_one",
    ).merge(
        caps.loc[:, ["date", "ticker", "market_cap"]],
        on=["date", "ticker"],
        how="left",
        validate="one_to_one",
    )
    result = calculate_turnover_columns(prepared).loc[:, ["ticker", "turnover"]]
    if any(LocalFile.inspect(item.path) != item for item in sources):
        raise ValueError("Local turnover inputs changed; retry the selection.")
    return result


def maximum_price_window(signal_date: date) -> tuple[date, date]:
    """Inclusive calendar bounds, including leap-day/month-end clipping."""

    signal = pd.Timestamp(signal_date)
    return (
        (signal - pd.DateOffset(years=2)).date(),
        (signal + pd.DateOffset(years=1)).date(),
    )


def _price_history_window(signal_date: date) -> tuple[date, date]:
    """Warm up price MAs and fifty prior XNYS volumes before display bounds."""

    start, end = maximum_price_window(signal_date)
    ma_start = (pd.Timestamp(start) - pd.Timedelta(weeks=16)).date()
    calendar = xcals.get_calendar(RPS_CALENDAR_NAME)
    # Preserve empty-file lookups beyond the installed calendar's date bounds.
    if not calendar.first_session <= pd.Timestamp(start) <= calendar.last_session:
        return ma_start, end
    first_session = calendar.date_to_session(pd.Timestamp(start), direction="next")
    volume_start = resolve_strategy_sessions(first_session.date(), 51)[0]
    return min(ma_start, volume_start), end


@dataclass(frozen=True)
class PriceWindow:
    start: date
    end: date
    viewport_start: date
    viewport_end: date
    viewport_fallback: bool = False


def clip_price_window(
    signal_date: date, available_start: date, available_end: date
) -> PriceWindow | None:
    """Clip the maximum range and default one-year pre-signal viewport.

    If the default viewport has no span of available data, show the available
    maximum window instead of returning an inverted or zero-width viewport.
    """

    if available_start > available_end:
        raise ValueError("available_start cannot be after available_end")
    earliest, latest = maximum_price_window(signal_date)
    start, end = max(earliest, available_start), min(latest, available_end)
    if start > end:
        return None
    signal = pd.Timestamp(signal_date)
    view_start = max(start, (signal - pd.DateOffset(years=1)).date())
    view_end = min(end, signal.date())
    fallback = view_start >= view_end
    if fallback:
        view_start, view_end = start, end
    return PriceWindow(start, end, view_start, view_end, fallback)


def local_price_files(
    signal_date: date, prices_root: Path = DEFAULT_OUTPUT_ROOT
) -> tuple[LocalFile, ...]:
    """Fingerprint display and MA warm-up assets through the manifest helpers."""

    start, end = _price_history_window(signal_date)
    return price_files_in_range(start, end, prices_root=prices_root)[1:]


def compute_moving_averages(prices: pd.DataFrame) -> pd.DataFrame:
    """Return sorted daily MAs and an as-of-date, forming ten-week average.

    Weekly history uses each completed week's last actual close. Every daily
    row supplies its own provisional close for the current Monday-Friday week;
    a later close in that week can therefore never leak into an earlier row.
    Missing calendar weeks invalidate the ten-week window instead of being
    skipped to obtain ten older samples.
    """

    result = prices.copy()
    if result.empty:
        for column in ("ma10", "ma20", "ma50", "ma10w"):
            result[column] = pd.Series(dtype="float64")
        return result
    result["date"] = pd.to_datetime(result["date"], errors="raise")
    values = pd.to_numeric(result["adjusted_close"], errors="raise").astype("float64")
    if result["date"].isna().any() or not (np.isfinite(values) & values.gt(0)).all():
        raise ValueError("Local prices contain invalid dates or adjusted close values.")
    if result["date"].duplicated().any():
        raise ValueError("Local prices contain conflicting/duplicate ticker dates.")
    result["adjusted_close"] = values
    result = result.sort_values("date", ignore_index=True)
    for days in (10, 20, 50):
        result[f"ma{days}"] = (
            result["adjusted_close"].rolling(window=days, min_periods=days).mean()
        )

    weeks = result["date"].dt.to_period("W-FRI")
    weekly_closes = result.groupby(weeks, sort=True)["adjusted_close"].last()
    weekly_closes = weekly_closes.reindex(
        pd.period_range(weeks.min(), weeks.max(), freq="W-FRI")
    )
    previous_nine = weekly_closes.shift(1).rolling(window=9, min_periods=9).sum()
    result["ma10w"] = (weeks.map(previous_nine) + result["adjusted_close"]) / 10
    return result


def read_local_prices(
    ticker: str,
    signal_date: date,
    files: tuple[LocalFile, ...],
    *,
    include_raw_close: bool = False,
) -> pd.DataFrame:
    """Read one ticker's MA history, then return only the original display range.

    The project's adjusted OHLC helper preserves this same adj_close field.
    Do not use raw close or apply the adjustment factor a second time.
    Unavailable or invalid volume stays missing without dropping valid prices.
    Snapshot consumers can request raw Close in the same projected read; the
    default Signal Research columns and calculations remain unchanged.
    """

    start, end = _price_history_window(signal_date)
    prices = (
        read_local_price_rows(
            (ticker,),
            start,
            end,
            files,
            columns=("adj_close", "volume", "close")
            if include_raw_close
            else ("adj_close", "volume"),
        )
        .drop(columns="ticker")
        .rename(columns={"adj_close": "adjusted_close"})
    )
    volume = pd.to_numeric(prices["volume"], errors="coerce").astype("float64")
    prices["volume"] = volume.where(np.isfinite(volume) & volume.ge(0))
    prices = compute_moving_averages(prices)
    volume_averages = compute_volume_averages(
        pd.Series(prices["volume"].to_numpy(), index=pd.DatetimeIndex(prices["date"])),
        windows=(50,),
    )
    prices["avg_volume_50"] = volume_averages["avg_volume_50"].to_numpy()
    display_start, display_end = maximum_price_window(signal_date)
    return prices.loc[
        prices["date"].between(pd.Timestamp(display_start), pd.Timestamp(display_end))
    ].reset_index(drop=True)
