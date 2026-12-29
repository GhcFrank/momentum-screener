"""顺向火车2: Strong Momentum + Healthy Pullback + Trend Re-acceleration."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Final

import numpy as np
import pandas as pd  # type: ignore[import-untyped]

from momentum_screener.prices import (
    DEFAULT_OUTPUT_ROOT,
    DEFAULT_UNIVERSE,
    load_universe,
)
from momentum_screener.rps import INVALID_RPS
from momentum_screener.rps_storage import DEFAULT_RPS_ROOT
from momentum_screener.strategy_conditions import (
    Value,
    boolean,
    compare,
    definitions,
    group,
    rps_available,
    set_condition_tree,
)
from momentum_screener.strategy_data import (
    StrategyDataError,
    coerce_session_date,
    load_or_calculate_rps,
    load_strategy_price_history,
    merge_prices_and_rps,
    normalize_date_values,
    resolve_history_bounds,
    sessions_in_range,
)
from momentum_screener.technical_features import (
    add_adjusted_ohlc,
    bars_since_highest,
    highest_value,
    lowest_since_anchor,
    moving_average,
    rolling_count,
    rolling_every,
    safe_ratio,
    value_at_offset,
)
from momentum_screener.universe import normalize_ticker

STRATEGY_ID: Final[str] = "trend_reacceleration"
STRATEGY_VERSION: Final[str] = "1.0"
STRATEGY_NAME: Final[str] = "顺向火车2"
STRATEGY_DESCRIPTION: Final[str] = (
    "Strong Momentum + Healthy Pullback + Trend Re-acceleration"
)
TREND_REACCELERATION_RPS_LOOKBACKS: Final[tuple[int, int]] = (120, 250)
TREND_REACCELERATION_LOAD_SESSIONS: Final[int] = 320


@dataclass(frozen=True, slots=True)
class TrendReaccelerationConfig:
    """Formula parameters; diagnostic names retain their default window labels."""

    rps_sum_threshold: float = 185.0
    ma_long_count_window: int = 30
    ma_long_min_days: int = 25
    short_count_window: int = 4
    short_min_days: int = 3
    recent_high_lookback: int = 20
    max_drawdown: float = 0.25
    year_high_lookback: int = 250
    year_high_ratio_min: float = 0.80
    ma_trend_confirm_days: int = 5

    def __post_init__(self) -> None:
        for name in (
            "ma_long_count_window",
            "ma_long_min_days",
            "short_count_window",
            "short_min_days",
            "recent_high_lookback",
            "year_high_lookback",
            "ma_trend_confirm_days",
        ):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
        if self.ma_long_min_days > self.ma_long_count_window:
            raise ValueError("ma_long_min_days cannot exceed ma_long_count_window")
        if self.short_min_days > self.short_count_window:
            raise ValueError("short_min_days cannot exceed short_count_window")
        for name, maximum in (
            ("rps_sum_threshold", 200),
            ("max_drawdown", 1),
            ("year_high_ratio_min", 1),
        ):
            value = getattr(self, name)
            if (
                isinstance(value, bool)
                or not np.isfinite(value)
                or not 0 <= value <= maximum
            ):
                raise ValueError(f"{name} must be finite and within 0..{maximum}")

    @property
    def required_price_rows(self) -> int:
        """MA250 then COUNT(30) needs 250 + 30 - 1 = 279 ticker rows."""

        return max(
            250 + self.ma_long_count_window - 1,
            20 + self.short_count_window - 1,
            20 + self.ma_trend_confirm_days,
            self.year_high_lookback,
            self.recent_high_lookback,
        )


DEFAULT_CONFIG = TrendReaccelerationConfig()

BOOLEAN_COLUMNS: Final[tuple[str, ...]] = (
    "momentum_ok",
    "close_above_ma20",
    "above_ma250_30",
    "above_ma200_30",
    "above_ma10_4",
    "above_ma20_4",
    "trend_ok",
    "drawdown_ok",
    "no_deep_drawdown_since_high",
    "near_250d_high",
    "pullback_ok",
    "ma20_non_decreasing_5",
    "ma10_above_ma20_5",
    "ma10_rising",
    "ma20_rising",
    "ma10_above_ma20",
    "reacceleration_ok",
    "setup",
    "signal",
    "rps120_available",
    "rps250_available",
    "price_available",
    "history_sufficient",
)
SCREEN_COLUMNS: Final[tuple[str, ...]] = (
    "date",
    "ticker",
    "adj_close",
    "adj_high",
    "adj_low",
    "rps120",
    "rps250",
    "rps_sum",
    "ma10",
    "ma20",
    "ma200",
    "ma250",
    "above_ma250_count",
    "above_ma200_count",
    "above_ma10_count",
    "above_ma20_count",
    "days_since_20d_high",
    "recent_high",
    "days_since_low",
    "recent_low",
    "drawdown",
    "annual_high_ratio",
    "history_session_count",
    *BOOLEAN_COLUMNS,
    "status",
)


class TrendReaccelerationError(StrategyDataError):
    """A Trend Re-acceleration query cannot run safely."""


class TrendReaccelerationTickerNotFoundError(TrendReaccelerationError):
    """The requested ticker is not in the selected Universe."""


def _empty_result() -> pd.DataFrame:
    result = pd.DataFrame(columns=SCREEN_COLUMNS)
    for column in BOOLEAN_COLUMNS:
        result[column] = result[column].astype("bool")
    return result


def trend_reacceleration_conditions(config: TrendReaccelerationConfig = DEFAULT_CONFIG):
    """Canonical setup predicate with reusable nested condition definitions."""
    return group(
        "setup",
        "AND",
        group(
            "momentum_ok",
            "AND",
            rps_available("rps120"),
            rps_available("rps250"),
            compare(
                "rps_sum_min",
                "rps_sum",
                ">",
                config.rps_sum_threshold,
                label="Combined RPS Strength",
                unit="RPS points",
                available=(Value("rps120"), Value("rps250")),
                description=(
                    "当前观测同日的 RPS120 与 RPS250 分数相加，必须严格超过配置阈值；"
                    "两项均须有本地有效分数，缺失或 -1 不按低分处理。"
                ),
            ),
            label="Required RPS Momentum",
            description="必须同时具备有效 RPS120、RPS250，并达到两项合计强度要求。",
        ),
        group(
            "trend_ok",
            "AND",
            compare(
                "close_above_ma20",
                "adj_close",
                ">",
                Value("ma20"),
                label="Adjusted Close Above MA20",
                unit="price",
                description=(
                    "当前复权收盘价必须严格高于以复权收盘价计算的 20 观测简单均线；"
                    "MA20 包含当前观测，须有完整有效窗口。"
                ),
            ),
            *(
                compare(
                    f"above_ma{window}_30",
                    f"above_ma{window}_count",
                    ">=",
                    config.ma_long_min_days,
                    label=f"MA{window} Support Over {config.ma_long_count_window} Observations",
                    unit="observations",
                    description=(
                        f"最近 {config.ma_long_count_window} 个该股票观测（含当前）中，"
                        f"至少 {config.ma_long_min_days} 次复权收盘价严格高于各自当日的 MA{window}；"
                        f"MA{window} 是 {window} 观测复权收盘价简单均线，"
                        "整个计数窗口的收盘价和均线均须有效。"
                    ),
                )
                for window in (250, 200)
            ),
            group(
                "short_ma_support",
                "OR",
                *(
                    compare(
                        f"above_ma{window}_4",
                        f"above_ma{window}_count",
                        ">=",
                        config.short_min_days,
                        label=f"MA{window} Support Over {config.short_count_window} Observations",
                        unit="observations",
                        description=(
                            f"最近 {config.short_count_window} 个该股票观测（含当前）中，"
                            f"至少 {config.short_min_days} 次复权收盘价严格高于各自当日的 MA{window}；"
                            f"MA{window} 是 {window} 观测复权收盘价简单均线，"
                            "整个计数窗口须有效。此项为短期支撑的可选分支之一。"
                        ),
                    )
                    for window in (10, 20)
                ),
                label="Short MA Support Alternatives",
                description=(
                    f"最近 {config.short_count_window} 个该股票观测内，"
                    "MA10 或 MA20 的收盘价支撑计数至少满足一项即可；无需两项都通过。"
                ),
            ),
            label="Required Price and MA Support",
            description=(
                "当前复权收盘价高于 MA20、MA250 与 MA200 的长期支撑计数必须全部通过，"
                "并至少满足一个短期均线支撑分支。所有均线均使用复权收盘价。"
            ),
        ),
        group(
            "pullback_ok",
            "AND",
            compare(
                "drawdown_ok",
                "drawdown",
                "<=",
                config.max_drawdown,
                label="Post-High Drawdown Limit",
                unit="ratio",
                description=(
                    f"以最近 {config.recent_high_lookback} 个该股票观测（含当前）的复权日内最高价"
                    "最近一次最大值为锚点，回撤 =（锚点高价 − 锚点之后至当前的最低复权低价）/"
                    "锚点高价；最低价路径不含锚点自身。若锚点就是当前观测，回撤固定为 0。"
                    "锚点窗口与后续低价路径须完整有效。"
                ),
            ),
            boolean(
                "no_deep_drawdown_since_high",
                label="Entire Post-High Path Within Drawdown Limit",
                available=(Value("drawdown"),),
                description=(
                    "复用同一完整路径回撤约束 drawdown_ok，而非只检查当日低价；"
                    f"最近 {config.recent_high_lookback} 个观测的最高复权日内高价为锚点，"
                    "锚点之后（不含锚点）至当前最低复权低价对应的回撤须未超过"
                    f"配置上限 {config.max_drawdown}（比率）。当前观测即锚点时回撤为 0；"
                    "缺失锚点或路径价格时无法确认。"
                ),
            ),
            compare(
                "near_250d_high",
                "annual_high_ratio",
                ">",
                config.year_high_ratio_min,
                label=f"Near {config.year_high_lookback}-Observation Closing High",
                unit="ratio",
                description=(
                    f"当前复权收盘价 / 最近 {config.year_high_lookback} 个该股票观测"
                    "（含当前）的最高复权收盘价，必须严格高于配置比例；"
                    "分母使用收盘价而非日内最高价，并要求完整有效回看窗口。"
                ),
            ),
            label="Required Pullback and High Proximity",
            description="完整高点后路径的回撤上限与当前收盘价接近历史收盘高位的比例要求必须全部满足。",
        ),
        group(
            "reacceleration_ok",
            "AND",
            boolean(
                "ma20_non_decreasing_5",
                label=f"MA20 Nondecreasing for {config.ma_trend_confirm_days} Observations",
                available=(
                    Value("ma20", count=config.ma_trend_confirm_days, valid_count=True),
                    Value(
                        "ma20",
                        shift=1,
                        count=config.ma_trend_confirm_days,
                        valid_count=True,
                    ),
                ),
                description=(
                    f"最近 {config.ma_trend_confirm_days} 个该股票观测（含当前），"
                    "每次 MA20 均须大于或等于其上一股票观测的 MA20："
                    f"COUNT(MA20 ≥ REF(MA20, 1), {config.ma_trend_confirm_days})"
                    f" = {config.ma_trend_confirm_days}。MA20 使用复权收盘价简单均线；"
                    "每次比较的当前及前一均线都须有效，不以日历日或缺失交易日补值。"
                ),
            ),
            boolean(
                "ma10_above_ma20_5",
                label=f"MA10 at or Above MA20 for {config.ma_trend_confirm_days} Observations",
                available=(
                    Value("ma20", count=config.ma_trend_confirm_days, valid_count=True),
                    Value("ma10", count=config.ma_trend_confirm_days, valid_count=True),
                ),
                description=(
                    f"最近 {config.ma_trend_confirm_days} 个该股票观测（含当前），"
                    "每次 MA10 均须大于或等于同一观测的 MA20："
                    f"COUNT(MA10 ≥ MA20, {config.ma_trend_confirm_days})"
                    f" = {config.ma_trend_confirm_days}；两项均为复权收盘价简单均线，"
                    "整个窗口内均须有效。"
                ),
            ),
            compare(
                "ma10_rising",
                "ma10",
                ">",
                Value("ma10", shift=1),
                label="MA10 Rising on Current Observation",
                unit="price",
                description=(
                    "当前复权收盘价 MA10 必须严格高于上一股票观测的 MA10；"
                    "按该股票日期排序后的相邻两行比较，不按上一日历日取值，两项均须有效。"
                ),
            ),
            compare(
                "ma20_rising",
                "ma20",
                ">",
                Value("ma20", shift=1),
                label="MA20 Rising on Current Observation",
                unit="price",
                description=(
                    "当前复权收盘价 MA20 必须严格高于上一股票观测的 MA20；"
                    "按该股票日期排序后的相邻两行比较，不按上一日历日取值，两项均须有效。"
                ),
            ),
            compare(
                "ma10_above_ma20",
                "ma10",
                ">=",
                Value("ma20"),
                label="Current MA10 at or Above MA20",
                unit="price",
                description="当前复权收盘价 MA10 必须大于或等于同一观测的 MA20，两项均须有完整有效窗口。",
            ),
            label="Required MA Reacceleration Confirmation",
            description=(
                f"最近 {config.ma_trend_confirm_days} 个股票观测的 MA20 非递减与 MA10 ≥ MA20 "
                "必须持续成立；同时当前 MA10、MA20 必须各自严格上升，且当前 MA10 ≥ MA20。"
            ),
        ),
        boolean(
            "history_sufficient",
            label="Sufficient Valid Adjusted Price History",
            availability=True,
            display=Value("history_session_count"),
            threshold=config.required_price_rows,
            description=(
                f"截至当前（含当前）须有连续 {config.required_price_rows} 个该股票有效复权 OHLC 观测，"
                "以覆盖当前配置的均线、计数和高点窗口。窗口按已有股票观测行计算，"
                "不补交易日或缺失价格；任一无效复权 OHLC 或窗口不足均视为历史不可用。"
            ),
        ),
        label="Trend Reacceleration Setup",
        description=(
            "RPS 动量、价格与均线支撑、受控回撤与高位比例、均线再加速以及有效价格历史"
            "均为必需条件；本基础策略在每个满足 setup 的观测都产生 signal，"
            "不会因上一观测已经满足而抑制持续 setup。"
        ),
    )


def calculate_trend_reacceleration_features(
    frame: pd.DataFrame, *, config: TrendReaccelerationConfig = DEFAULT_CONFIG
) -> pd.DataFrame:
    """Calculate full diagnostics from one ticker's persisted raw + adj OHLC.

    All OHLC formulae use add_adjusted_ohlc exactly once. Windows use trailing
    ticker rows without filling missing values. Incomplete formula histories
    cannot generate setup/signal. Signal equals setup on EVERY qualifying day;
    no prior-signal suppression is performed.
    """

    required = {"date", "ticker", "open", "high", "low", "close", "adj_close"}
    missing = sorted(required.difference(frame.columns))
    if missing:
        raise ValueError(f"Trend Re-acceleration input is missing columns: {missing}")
    if frame.empty:
        return _empty_result()
    result = frame.copy()
    _root = trend_reacceleration_conditions(config)
    _conditions = definitions(_root)
    result["date"] = normalize_date_values(result["date"])
    if result["ticker"].isna().any() or result["ticker"].astype(str).nunique() != 1:
        raise ValueError("Trend Re-acceleration features require exactly one ticker")
    result = result.sort_values("date", kind="mergesort", ignore_index=True)
    if bool(result["date"].duplicated().any()):
        raise ValueError("Trend Re-acceleration input contains duplicate ticker dates")
    for lookback in TREND_REACCELERATION_RPS_LOOKBACKS:
        column = f"rps{lookback}"
        if column not in result:
            result[column] = np.nan
        values = pd.to_numeric(result[column], errors="coerce").astype("float64")
        result[column] = values
        result[f"{column}_available"] = np.isfinite(values) & values.between(0, 100)
    result["rps_sum"] = result["rps120"] + result["rps250"]
    result["momentum_ok"] = _conditions["momentum_ok"].mask(result)

    result = add_adjusted_ohlc(result)
    close, high, low = result["adj_close"], result["adj_high"], result["adj_low"]
    for window in (10, 20, 200, 250):
        result[f"ma{window}"] = moving_average(close, window)
    for ma_window, count_window, minimum, label in (
        (250, config.ma_long_count_window, config.ma_long_min_days, "above_ma250_30"),
        (200, config.ma_long_count_window, config.ma_long_min_days, "above_ma200_30"),
        (10, config.short_count_window, config.short_min_days, "above_ma10_4"),
        (20, config.short_count_window, config.short_min_days, "above_ma20_4"),
    ):
        ma = result[f"ma{ma_window}"]
        count = rolling_count(close.gt(ma), count_window).where(
            rolling_every(close.notna() & ma.notna(), count_window)
        )
        result[f"above_ma{ma_window}_count"] = count
        result[label] = _conditions[label].mask(result)
    result["close_above_ma20"] = _conditions["close_above_ma20"].mask(result)
    result["trend_ok"] = _conditions["trend_ok"].mask(result)

    anchor = bars_since_highest(high, config.recent_high_lookback)
    result["days_since_20d_high"] = anchor
    result["recent_high"] = value_at_offset(high, anchor)
    low_path = lowest_since_anchor(low, anchor)
    result["recent_low"] = low_path["lowest_value"]
    result["days_since_low"] = low_path["bars_since_low"]
    result["drawdown"] = safe_ratio(
        result["recent_high"] - result["recent_low"], result["recent_high"]
    ).mask(anchor.eq(0), 0.0)
    result["drawdown_ok"] = _conditions["drawdown_ok"].mask(result)
    # recent_low already measures the entire path's maximum drawdown.
    result["no_deep_drawdown_since_high"] = result["drawdown_ok"]
    result["annual_high_ratio"] = safe_ratio(
        close, highest_value(close, config.year_high_lookback)
    )
    result["near_250d_high"] = _conditions["near_250d_high"].mask(result)
    result["pullback_ok"] = _conditions["pullback_ok"].mask(result)

    ma10, ma20 = result["ma10"], result["ma20"]
    result["ma20_non_decreasing_5"] = rolling_every(
        ma20.ge(ma20.shift(1)), config.ma_trend_confirm_days
    )
    result["ma10_above_ma20_5"] = rolling_every(
        ma10.ge(ma20), config.ma_trend_confirm_days
    )
    result["ma10_rising"] = _conditions["ma10_rising"].mask(result)
    result["ma20_rising"] = _conditions["ma20_rising"].mask(result)
    result["ma10_above_ma20"] = _conditions["ma10_above_ma20"].mask(result)
    result["reacceleration_ok"] = _conditions["reacceleration_ok"].mask(result)
    result["history_session_count"] = np.arange(1, len(result) + 1, dtype="int64")
    result["history_sufficient"] = rolling_every(
        result["adjusted_ohlc_valid"], config.required_price_rows
    )
    result["price_available"] = result["adjusted_ohlc_valid"]
    result["setup"] = _conditions["setup"].mask(result)
    result["signal"] = result["setup"]
    result["status"] = np.select(
        [
            ~result["price_available"],
            ~result["history_sufficient"],
            ~(result["rps120_available"] & result["rps250_available"]),
        ],
        ["invalid_adjusted_ohlc", "insufficient_history", "rps_unavailable"],
        default="evaluated",
    )
    for column in BOOLEAN_COLUMNS:
        result[column] = result[column].fillna(False).astype("bool")
    set_condition_tree(result, _root)
    return result


def calculate_trend_reacceleration_history(
    ticker: str,
    start_date: date | str | None = None,
    end_date: date | str | None = None,
    *,
    prices_root: Path = DEFAULT_OUTPUT_ROOT,
    universe_path: Path = DEFAULT_UNIVERSE,
    rps_root: Path | None = DEFAULT_RPS_ROOT,
    rps_snapshots: pd.DataFrame | None = None,
    config: TrendReaccelerationConfig = DEFAULT_CONFIG,
) -> pd.DataFrame:
    """Return a warmed, explainable ticker history over an inclusive date range."""

    universe = load_universe(universe_path)
    normalized = normalize_ticker(ticker)
    if normalized is None or normalized not in universe:
        raise TrendReaccelerationTickerNotFoundError(
            f"Ticker is not in the requested Universe: {ticker!r}"
        )
    try:
        start, end = resolve_history_bounds(
            start_date,
            end_date,
            prices_root=prices_root,
            lookbacks=TREND_REACCELERATION_RPS_LOOKBACKS,
        )
    except StrategyDataError as exc:
        raise TrendReaccelerationError(str(exc)) from exc
    sessions = sessions_in_range(start, end)
    rps_rows = load_or_calculate_rps(
        sessions,
        lookbacks=TREND_REACCELERATION_RPS_LOOKBACKS,
        prices_root=prices_root,
        universe_path=universe_path,
        universe=universe,
        rps_root=rps_root,
        rps_snapshots=rps_snapshots,
        result_tickers=(normalized,),
    )
    prices, loaded_count = load_strategy_price_history(
        start_date=start,
        end_date=end,
        required_sessions=max(
            TREND_REACCELERATION_LOAD_SESSIONS, config.required_price_rows
        ),
        tickers=(normalized,),
        prices_root=prices_root,
        universe=universe,
    )
    features = calculate_trend_reacceleration_features(
        merge_prices_and_rps(
            prices, rps_rows, lookbacks=TREND_REACCELERATION_RPS_LOOKBACKS
        ),
        config=config,
    )
    result = features.loc[
        features["date"].ge(start) & features["date"].le(end)
    ].reset_index(drop=True)
    result.attrs.update(
        {
            "requested_start": start,
            "requested_end": end,
            "loaded_price_session_count": loaded_count,
            "rps_snapshot_count": len(sessions),
            "strategy_id": STRATEGY_ID,
            "strategy_version": STRATEGY_VERSION,
        }
    )
    return result


def evaluate_trend_reacceleration(
    ticker: str,
    as_of_date: date | str,
    *,
    prices_root: Path = DEFAULT_OUTPUT_ROOT,
    universe_path: Path = DEFAULT_UNIVERSE,
    rps_root: Path | None = DEFAULT_RPS_ROOT,
    rps_snapshots: pd.DataFrame | None = None,
    config: TrendReaccelerationConfig = DEFAULT_CONFIG,
) -> pd.Series:
    """Evaluate one exact session, including unavailable/insufficient states."""

    requested = coerce_session_date(
        as_of_date, lookbacks=TREND_REACCELERATION_RPS_LOOKBACKS
    )
    history = calculate_trend_reacceleration_history(
        ticker,
        requested,
        requested,
        prices_root=prices_root,
        universe_path=universe_path,
        rps_root=rps_root,
        rps_snapshots=rps_snapshots,
        config=config,
    )
    if not history.empty:
        return history.iloc[0].copy()
    values: dict[str, object] = dict.fromkeys(SCREEN_COLUMNS, np.nan)
    values.update({column: False for column in BOOLEAN_COLUMNS})
    values.update(
        {
            "date": requested,
            "ticker": normalize_ticker(ticker) or ticker,
            "rps120": INVALID_RPS,
            "rps250": INVALID_RPS,
            "history_session_count": 0,
            "status": "price_unavailable",
        }
    )
    return pd.Series(values)


def screen_trend_reacceleration(
    as_of_date: date | str,
    *,
    signal_only: bool = True,
    prices_root: Path = DEFAULT_OUTPUT_ROOT,
    universe_path: Path = DEFAULT_UNIVERSE,
    rps_root: Path | None = DEFAULT_RPS_ROOT,
    rps_snapshots: pd.DataFrame | None = None,
    config: TrendReaccelerationConfig = DEFAULT_CONFIG,
) -> pd.DataFrame:
    """Screen the Universe with an exact momentum prefilter and full diagnostics.

    signal_only=False selects setup, which equals signal for this strategy.
    Insufficient histories and missing current price rows are skipped.
    """

    requested = coerce_session_date(
        as_of_date, lookbacks=TREND_REACCELERATION_RPS_LOOKBACKS
    )
    universe = load_universe(universe_path)
    rps_rows = load_or_calculate_rps(
        (requested,),
        lookbacks=TREND_REACCELERATION_RPS_LOOKBACKS,
        prices_root=prices_root,
        universe_path=universe_path,
        universe=universe,
        rps_root=rps_root,
        rps_snapshots=rps_snapshots,
    )
    momentum = (rps_rows["rps120"] + rps_rows["rps250"]).gt(config.rps_sum_threshold)
    momentum &= rps_rows["rps120"].between(0, 100) & rps_rows["rps250"].between(0, 100)
    candidates = tuple(rps_rows.loc[momentum, "ticker"])
    current_rows: list[pd.Series] = []
    loaded_count = 0
    if candidates:
        prices, loaded_count = load_strategy_price_history(
            end_date=requested,
            tickers=candidates,
            prices_root=prices_root,
            universe=universe,
            required_sessions=max(
                TREND_REACCELERATION_LOAD_SESSIONS, config.required_price_rows
            ),
        )
        merged = merge_prices_and_rps(
            prices, rps_rows, lookbacks=TREND_REACCELERATION_RPS_LOOKBACKS
        )
        for _, ticker_prices in merged.groupby("ticker", sort=False):
            features = calculate_trend_reacceleration_features(
                ticker_prices, config=config
            )
            current = features.loc[features["date"].eq(requested)]
            if not current.empty:
                current_rows.append(current.iloc[0])
    result = _empty_result()
    insufficient_count = 0
    if current_rows:
        current = pd.DataFrame(current_rows)
        insufficient_count = int(current["status"].eq("insufficient_history").sum())
        selected = current.loc[current["signal" if signal_only else "setup"]]
        result = selected.loc[:, SCREEN_COLUMNS].sort_values(
            "ticker", kind="mergesort", ignore_index=True
        )
    result.attrs.update(
        {
            "as_of_date": requested,
            "universe_count": len(universe),
            "momentum_candidate_count": len(candidates),
            "signal_count": len(result),
            "insufficient_history_count": insufficient_count,
            "loaded_price_session_count": loaded_count,
            "rps_snapshot_count": 1,
            "momentum_prefilter_used": True,
            "strategy_id": STRATEGY_ID,
            "strategy_version": STRATEGY_VERSION,
        }
    )
    return result
