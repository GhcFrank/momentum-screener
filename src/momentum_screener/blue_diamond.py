"""蓝色钻石: extreme momentum, controlled pullback and proximity to MA20."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Final

import numpy as np
import pandas as pd

from momentum_screener.market_cap_storage import DEFAULT_MARKET_CAP_ROOT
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
    calculate_turnover_columns,
    coerce_session_date,
    load_or_calculate_rps,
    load_strategy_market_cap,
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

STRATEGY_ID: Final[str] = "blue_diamond"
STRATEGY_VERSION: Final[str] = "1.0"
STRATEGY_NAME: Final[str] = "蓝色钻石"
STRATEGY_DESCRIPTION: Final[str] = (
    "Extreme Momentum + Strong Trend Structure + Controlled Pullback + Pullback to MA20"
)
BLUE_DIAMOND_RPS_LOOKBACKS: Final[tuple[int, int]] = (20, 50)
BLUE_DIAMOND_LOAD_SESSIONS: Final[int] = 280
_STRUCTURE_WINDOW = 20


@dataclass(frozen=True, slots=True)
class BlueDiamondConfig:
    rps20_threshold_strong: float = 98.0
    rps50_threshold_strong: float = 98.0
    rps50_threshold_combined: float = 97.0
    rps_sum_threshold: float = 190.0
    rps50_super_strong: float = 99.0
    pullback_max: float = 0.25
    price_position_250_min: float = 0.80
    ma20_distance_max: float = 1.005
    max_close_below_ma20_days: int = 2
    max_close_below_ma10_days: int = 8
    max_low_below_ma20_days: int = 4
    turnover_max: float = 0.10
    pullback_lookback: int = 20
    price_high_lookback: int = 250
    ma10: int = 10
    ma20: int = 20
    ma50: int = 50
    ma120: int = 120
    ma200: int = 200
    ma250: int = 250

    def __post_init__(self) -> None:
        for name in (
            "pullback_lookback",
            "price_high_lookback",
            "ma10",
            "ma20",
            "ma50",
            "ma120",
            "ma200",
            "ma250",
        ):
            value = getattr(self, name)
            if type(value) is not int or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
        for name in (
            "max_close_below_ma20_days",
            "max_close_below_ma10_days",
            "max_low_below_ma20_days",
        ):
            value = getattr(self, name)
            if type(value) is not int or not 0 <= value <= _STRUCTURE_WINDOW:
                raise ValueError(f"{name} must be within 0..20")
        for name, maximum in (
            ("rps20_threshold_strong", 100),
            ("rps50_threshold_strong", 100),
            ("rps50_threshold_combined", 100),
            ("rps_sum_threshold", 200),
            ("rps50_super_strong", 100),
            ("pullback_max", 1),
            ("price_position_250_min", 1),
            ("turnover_max", 1),
            ("ma20_distance_max", np.inf),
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
        """250 by default: MAs/HHV, own-day MA counts, and dynamic pullback path.

        A high up to N-1 bars ago needs up to N-1 post-anchor pullback values;
        the earliest of those in turn needs N highs (at most 2*N-2 rows).
        """
        return max(
            self.ma50,
            self.ma120,
            self.ma200,
            self.ma250,
            self.price_high_lookback,
            max(self.ma10, self.ma20) + _STRUCTURE_WINDOW - 1,
            self.pullback_lookback,
            2 * self.pullback_lookback - 2,
        )


DEFAULT_CONFIG = BlueDiamondConfig()
BOOLEAN_COLUMNS = (
    "controlled_pullback",
    "no_deep_pullback_since_high",
    "near_250_high",
    "extreme_rps",
    "near_ma20",
    "strong_ma_structure",
    "long_term_trend",
    "core_signal",
    "normal_turnover",
    "rps20_available",
    "rps50_available",
    "market_cap_available",
    "price_available",
    "history_sufficient",
    "setup",
    "signal",
)
SCREEN_COLUMNS = (
    "date",
    "ticker",
    "raw_close",
    "adj_close",
    "adj_high",
    "adj_low",
    "volume",
    "market_cap",
    "dollar_volume",
    "turnover",
    "rps20",
    "rps50",
    "rps_sum",
    "ma10",
    "ma20",
    "ma50",
    "ma120",
    "ma200",
    "ma250",
    "days_since_high_20",
    "days_since_low",
    "recent_high",
    "recent_low",
    "pullback",
    "high_250_close",
    "price_position_250",
    "ma20_distance",
    "close_below_ma20_count",
    "close_below_ma10_count",
    "low_below_ma20_count",
    "history_session_count",
    *BOOLEAN_COLUMNS,
    "status",
)


class BlueDiamondError(StrategyDataError):
    """Blue Diamond cannot be evaluated with the requested data."""


class BlueDiamondTickerNotFoundError(BlueDiamondError):
    """The ticker is outside the current Universe."""


def _empty_result() -> pd.DataFrame:
    rows = pd.DataFrame(columns=SCREEN_COLUMNS)
    for column in BOOLEAN_COLUMNS:
        rows[column] = rows[column].astype("bool")
    return rows


def extreme_rps_mask(
    rows: pd.DataFrame, *, config: BlueDiamondConfig = DEFAULT_CONFIG
) -> pd.Series:
    """The same exact cheap prefilter used by the full formula and both runners."""
    prepared = rows.assign(
        rps_sum=(
            pd.to_numeric(rows["rps20"], errors="coerce")
            + pd.to_numeric(rows["rps50"], errors="coerce")
        )
    )
    return definitions(blue_diamond_conditions(config))["extreme_rps"].mask(prepared)


def _no_deep_pullback_since_high(
    pullback: pd.Series, anchors: pd.Series, maximum: float
) -> pd.Series:
    """COUNT(pullback > maximum, current anchor offset) == 0, after the high.

    Each path row uses its own historical pullback and anchor. Missing path
    values fail closed; a high today has an empty count window and passes.
    """
    values = pullback.to_numpy(dtype="float64")
    result = np.zeros(len(values), dtype="bool")
    for position, offset in enumerate(anchors.to_numpy(dtype="float64")):
        if (
            not np.isfinite(offset)
            or offset < 0
            or offset > position
            or offset != int(offset)
        ):
            continue
        path = values[position - int(offset) + 1 : position + 1]
        result[position] = np.isfinite(path).all() and not (path > maximum).any()
    return pd.Series(result, index=pullback.index)


def blue_diamond_conditions(config: BlueDiamondConfig = DEFAULT_CONFIG):
    """The canonical screening predicate, including every alternative branch."""
    rps = group(
        "extreme_rps",
        "AND",
        rps_available("rps20"),
        rps_available("rps50"),
        group(
            "rps_qualification",
            "OR",
            compare(
                "rps50_strong",
                "rps50",
                ">=",
                config.rps50_threshold_strong,
                label="Strong RPS50 qualification",
                unit="RPS points",
                description="RPS 资格的可选分支：当前观测的 RPS50 达到强度下限即可；包含等于。",
            ),
            compare(
                "rps20_strong",
                "rps20",
                ">=",
                config.rps20_threshold_strong,
                label="Strong RPS20 qualification",
                unit="RPS points",
                description="RPS 资格的可选分支：当前观测的 RPS20 达到强度下限即可；包含等于。",
            ),
            group(
                "rps_combined",
                "AND",
                compare(
                    "rps50_combined",
                    "rps50",
                    ">=",
                    config.rps50_threshold_combined,
                    label="RPS50 floor for combined qualification",
                    unit="RPS points",
                    description="组合 RPS 分支的必要条件：当前 RPS50 达到组合下限；还必须同时满足 RPS20 与 RPS50 之和的下限。包含等于。",
                ),
                compare(
                    "rps_sum_min",
                    "rps_sum",
                    ">=",
                    config.rps_sum_threshold,
                    label="Combined RPS20 and RPS50 strength",
                    unit="RPS points",
                    available=(Value("rps20"), Value("rps50")),
                    description="组合 RPS 分支的必要条件：当前 RPS20 + RPS50 达到总和下限；两项当日 RPS 都必须可用，包含等于。",
                ),
                label="Combined RPS qualification",
                description="RPS 资格的第三个可选分支：同时要求 RPS50 下限和 RPS20 + RPS50 总和下限；本分支通过可替代任一单项强 RPS 分支。",
            ),
            label="Alternative RPS qualifications",
            description="当前 RPS 资格的三个替代分支：RPS50 强、RPS20 强或组合 RPS 强，任一个分支满足即可。",
        ),
        label="Available and qualified RPS",
        description="核心信号的必要条件：当前观测的 RPS20 和 RPS50 均可用，且至少一个 RPS 强度分支满足；不以其他日期补齐。",
    )
    core = group(
        "core_signal",
        "AND",
        group(
            "controlled_pullback",
            "AND",
            compare(
                "pullback_max",
                "pullback",
                "<=",
                config.pullback_max,
                label="Current adjusted-price pullback limit",
                unit="ratio",
                description=(
                    f"必要条件：以最近 {config.pullback_lookback} 条观测（含当前）中最近一次最高复权 High 为锚点，"
                    "以锚点之后至当前的最低复权 Low 计算 (recent_high - recent_low) / recent_high；"
                    "锚点为当前时使用当前 Low。回撤不得超过上限，包含等于；相同高点或低点选最近一次。"
                ),
            ),
            boolean(
                "no_deep_pullback_since_high",
                label="No excessive pullback after the high",
                available=(Value("pullback"), Value("history_sufficient")),
                description=(
                    f"必要条件：当前最近 {config.pullback_lookback} 条观测的最高复权 High 锚点之后至当前，"
                    f"每条观测各自计算的历史 pullback 均须有限且 <= {config.pullback_max:g}；"
                    "锚点当天不计入检查，今天即锚点时空窗口通过。任一路径值缺失则原策略返回 False，诊断需完整历史。"
                ),
            ),
            label="Controlled adjusted-price pullback",
            description="核心信号的必要条件：当前回撤不超上限，并且当前高点锚点之后的每次历史回撤都不超上限；两个条件必须同时满足。",
        ),
        compare(
            "near_250_high",
            "price_position_250",
            ">",
            config.price_position_250_min,
            label=f"Adjusted close near its {config.price_high_lookback}-observation high",
            unit="ratio",
            description=(
                f"必要条件：当前复权 Close / 最近 {config.price_high_lookback} 条观测（含当前）的最高复权 Close "
                "必须严格大于价格位置下限；分母要求完整有效窗口，等于下限不通过。"
            ),
        ),
        rps,
        compare(
            "near_ma20",
            "ma20_distance",
            "<",
            config.ma20_distance_max,
            label=f"Adjusted close distance to MA{config.ma20}",
            unit="ratio",
            description=(
                f"必要条件：当前复权 Close / 复权 Close 的 {config.ma20} 条观测简单均线（含当前）"
                "必须严格小于距离上限；等于不通过。本条件仅设距离上限，未单独要求收盘价高于均线。"
            ),
        ),
        group(
            "strong_ma_structure",
            "AND",
            compare(
                "close_below_ma20_limit",
                "close_below_ma20_count",
                "<=",
                config.max_close_below_ma20_days,
                label=f"Limited closes below MA{config.ma20}",
                unit="observations",
                description=(
                    f"必要条件：最近 {_STRUCTURE_WINDOW} 条观测（含当前）中，复权 Close 严格低于各自当日 "
                    f"MA{config.ma20} 的次数不得超过上限；MA 使用 {config.ma20} 条复权 Close 的简单均值。"
                    "计数上限包含等于，整个计数窗口的价格和均线均须可用。"
                ),
            ),
            compare(
                "close_below_ma10_limit",
                "close_below_ma10_count",
                "<=",
                config.max_close_below_ma10_days,
                label=f"Limited closes below MA{config.ma10}",
                unit="observations",
                description=(
                    f"必要条件：最近 {_STRUCTURE_WINDOW} 条观测（含当前）中，复权 Close 严格低于各自当日 "
                    f"MA{config.ma10} 的次数不得超过上限；MA 使用 {config.ma10} 条复权 Close 的简单均值。"
                    "计数上限包含等于，整个计数窗口的价格和均线均须可用。"
                ),
            ),
            group(
                "low_support_or_rps_exception",
                "OR",
                compare(
                    "low_below_ma20_limit",
                    "low_below_ma20_count",
                    "<=",
                    config.max_low_below_ma20_days,
                    label=f"Limited lows below MA{config.ma20}",
                    unit="observations",
                    description=(
                        f"均线支撑的可选分支：最近 {_STRUCTURE_WINDOW} 条观测（含当前）中，复权 Low "
                        f"严格低于各自当日 {config.ma20} 条复权 Close 简单均线的次数不得超过上限；"
                        "包含等于，整个计数窗口须可用。该分支失败时仍可由 RPS50 例外分支通过。"
                    ),
                ),
                compare(
                    "rps50_exception",
                    "rps50",
                    ">=",
                    config.rps50_super_strong,
                    label="RPS50 exception to the low-count limit",
                    unit="RPS points",
                    description="均线支撑的可选例外分支：当前 RPS50 达到更高强度下限，即可替代 Low 跌破均线次数限制；包含等于。其他核心条件仍必须满足。",
                ),
                label="Low-count support or RPS50 exception",
                description="均线结构的必要子组：Low 跌破均线次数合格，或当前 RPS50 达到例外下限，任一个满足即可。",
            ),
            label="Adjusted-price moving-average structure",
            description=(
                f"核心信号的必要条件：最近 {_STRUCTURE_WINDOW} 条观测中的两项 Close 跌破均线次数均受限，"
                "并且 Low 跌破均线次数合格或 RPS50 例外成立；每次比较使用该历史观测自己的均线。"
            ),
        ),
        group(
            "long_term_trend",
            "AND",
            *(
                compare(
                    f"ma50_above_ma{window}",
                    "ma50",
                    ">",
                    Value(f"ma{window}"),
                    label=f"MA{config.ma50} above MA{getattr(config, f'ma{window}')}",
                    unit="price",
                    description=(
                        f"必要条件：当前 {config.ma50} 条复权 Close 简单均线严格高于 "
                        f"{getattr(config, f'ma{window}')} 条复权 Close 简单均线；"
                        "两条均线各自包含当前观测且须有完整窗口，相等不通过。"
                    ),
                )
                for window in (120, 200, 250)
            ),
            label="Adjusted-price long-term trend",
            description=(
                f"核心信号的必要条件：MA{config.ma50} 同时严格高于 MA{config.ma120}、"
                f"MA{config.ma200} 和 MA{config.ma250}；所有均线均为包含当前观测的复权 Close 简单均线。"
            ),
        ),
        boolean(
            "history_sufficient",
            label="Sufficient valid adjusted-price history",
            availability=True,
            display=Value("history_session_count"),
            threshold=config.required_price_rows,
            description=(
                f"必要的数据条件：最近连续 {config.required_price_rows} 条该股票观测（含当前）都必须有有效复权 OHLC；"
                "原始 OHLC、保存的复权 Close 及复权因子必须有限且严格为正，缺失不回填。"
                "窗口按已有股票观测计算；Actual 显示载入观测总数，足够行数本身不保证窗口内每行有效。"
            ),
        ),
        label="Core technical signal",
        description="核心技术资格：回撤、长期价格位置、RPS、均线距离、均线结构、长期均线趋势及有效历史必须全部满足。Core 与换手过滤版复用本组，Core 不应用换手资格。",
    )
    turnover = group(
        "normal_turnover",
        "AND",
        boolean(
            "market_cap_available",
            label="Exact-date turnover inputs available",
            availability=True,
            description="换手过滤版的必要数据条件：当前观测同日 Market Cap 和未复权原始 Close 均须有限且 > 0，原始 Volume 须有限且 >= 0；不使用复权价格或其他日期市值替代。缺少任一项则换手不可用。",
        ),
        compare(
            "turnover_limit",
            "turnover",
            "<",
            config.turnover_max,
            label="Market-cap turnover proxy below limit",
            unit="ratio",
            description="换手过滤版的必要条件：当前未复权原始 Close × 原始 Volume / 同日 Market Cap 严格低于上限；等于不通过。这是市值换手代理值，并非流通股换手率，Core 不应用此条件。",
        ),
        label="Market-cap turnover eligibility",
        description="仅换手过滤版应用：同日市值、原始收盘价和成交量须可用，且原始成交金额 / 同日市值严格低于上限；Core 不应用本组。",
    )
    return group(
        "signal",
        "AND",
        core,
        turnover,
        label="Turnover-filtered Blue Diamond signal",
        description="最终 Blue Diamond 信号要求核心技术资格与市值换手资格同时满足；按每条当前观测独立判定，不添加冷却期或新入场转换要求。",
    )


def calculate_blue_diamond_features(
    frame: pd.DataFrame,
    *,
    config: BlueDiamondConfig = DEFAULT_CONFIG,
    apply_turnover_filter: bool = True,
) -> pd.DataFrame:
    """Full trailing diagnostics for one ticker; adjusted OHLC exactly once.

    MarketCap and RPS can be missing on warmup rows. Turnover uses raw close.
    Every qualifying day signals, without cooldown or cross-day suppression.
    """
    required = {"date", "ticker", "open", "high", "low", "close", "adj_close", "volume"}
    missing = sorted(required.difference(frame.columns))
    if missing:
        raise ValueError(f"Blue Diamond input is missing columns: {missing}")
    if frame.empty:
        return _empty_result()
    result = frame.copy()
    _root = blue_diamond_conditions(config)
    _conditions = definitions(_root)
    result["date"] = normalize_date_values(result["date"])
    if result["ticker"].isna().any() or result["ticker"].astype(str).nunique() != 1:
        raise ValueError("Blue Diamond features require exactly one ticker")
    result = result.sort_values("date", kind="mergesort", ignore_index=True)
    if result["date"].duplicated().any():
        raise ValueError("Blue Diamond input contains duplicate ticker dates")
    for column in ("rps20", "rps50", "market_cap"):
        if column not in result:
            result[column] = np.nan
        result[column] = pd.to_numeric(result[column], errors="coerce").astype(
            "float64"
        )
    for column in ("rps20", "rps50"):
        result[f"{column}_available"] = result[column].between(0, 100)
    result["rps_sum"] = result["rps20"] + result["rps50"]
    result["extreme_rps"] = _conditions["extreme_rps"].mask(result)

    result["raw_close"] = pd.to_numeric(result["close"], errors="coerce").astype(
        "float64"
    )
    result["volume"] = pd.to_numeric(result["volume"], errors="coerce").astype(
        "float64"
    )
    result = add_adjusted_ohlc(result)
    close, high, low = result["adj_close"], result["adj_high"], result["adj_low"]
    for label in (10, 20, 50, 120, 200, 250):
        result[f"ma{label}"] = moving_average(close, getattr(config, f"ma{label}"))

    anchor = bars_since_highest(high, config.pullback_lookback)
    result["days_since_high_20"] = anchor
    result["days_since_low"] = lowest_since_anchor(low, anchor)["bars_since_low"]
    result["recent_high"] = value_at_offset(high, anchor)
    result["recent_low"] = value_at_offset(low, result["days_since_low"])
    result["pullback"] = safe_ratio(
        result["recent_high"] - result["recent_low"], result["recent_high"]
    )
    result["no_deep_pullback_since_high"] = _no_deep_pullback_since_high(
        result["pullback"], anchor, config.pullback_max
    )
    result["controlled_pullback"] = _conditions["controlled_pullback"].mask(result)
    result["high_250_close"] = highest_value(close, config.price_high_lookback)
    result["price_position_250"] = safe_ratio(close, result["high_250_close"])
    result["near_250_high"] = _conditions["near_250_high"].mask(result)
    result["ma20_distance"] = safe_ratio(close, result["ma20"])
    result["near_ma20"] = _conditions["near_ma20"].mask(result)

    for label, values, ma in (
        ("close_below_ma20_count", close, result["ma20"]),
        ("close_below_ma10_count", close, result["ma10"]),
        ("low_below_ma20_count", low, result["ma20"]),
    ):
        result[label] = rolling_count(values.lt(ma), _STRUCTURE_WINDOW).where(
            rolling_every(values.notna() & ma.notna(), _STRUCTURE_WINDOW)
        )
    result["strong_ma_structure"] = _conditions["strong_ma_structure"].mask(result)
    result["long_term_trend"] = _conditions["long_term_trend"].mask(result)
    turnover = calculate_turnover_columns(result)
    result["market_cap_available"] = turnover["turnover_available"]
    result["dollar_volume"] = turnover["dollar_volume"]
    result["turnover"] = turnover["turnover"]
    result["normal_turnover"] = _conditions["normal_turnover"].mask(result)
    result["price_available"] = result["adjusted_ohlc_valid"]
    result["history_session_count"] = np.arange(1, len(result) + 1)
    result["history_sufficient"] = rolling_every(
        result["adjusted_ohlc_valid"], config.required_price_rows
    )
    result["core_signal"] = _conditions["core_signal"].mask(result)
    result["signal"] = (_root if apply_turnover_filter else _root.children[0]).mask(
        result
    )
    result["setup"] = result["signal"]
    result["status"] = np.select(
        [
            ~result["price_available"],
            ~result["history_sufficient"],
            ~(result["rps20_available"] & result["rps50_available"]),
            ~result["market_cap_available"],
        ],
        [
            "price_unavailable",
            "insufficient_history",
            "rps_unavailable",
            "market_cap_unavailable",
        ],
        default="ok",
    )
    for column in BOOLEAN_COLUMNS:
        result[column] = result[column].fillna(False).astype("bool")
    set_condition_tree(result, _root if apply_turnover_filter else _root.children[0])
    return result


def calculate_blue_diamond_history(
    ticker: str,
    start_date: date | str | None = None,
    end_date: date | str | None = None,
    *,
    prices_root: Path = DEFAULT_OUTPUT_ROOT,
    universe_path: Path = DEFAULT_UNIVERSE,
    rps_root: Path | None = DEFAULT_RPS_ROOT,
    market_cap_root: Path = DEFAULT_MARKET_CAP_ROOT,
    rps_snapshots: pd.DataFrame | None = None,
    config: BlueDiamondConfig = DEFAULT_CONFIG,
    apply_turnover_filter: bool = True,
) -> pd.DataFrame:
    """Read exact target observations and warmed price history for one ticker."""
    universe = load_universe(universe_path)
    normalized = normalize_ticker(ticker)
    if normalized is None or normalized not in universe:
        raise BlueDiamondTickerNotFoundError(
            f"Ticker is not in the requested Universe: {ticker!r}"
        )
    start, end = resolve_history_bounds(
        start_date,
        end_date,
        prices_root=prices_root,
        lookbacks=BLUE_DIAMOND_RPS_LOOKBACKS,
    )
    sessions = sessions_in_range(start, end)
    caps = load_strategy_market_cap(
        sessions,
        root=market_cap_root,
        universe_path=universe_path,
        allow_missing_snapshots=not apply_turnover_filter,
    )
    rps_rows = load_or_calculate_rps(
        sessions,
        lookbacks=BLUE_DIAMOND_RPS_LOOKBACKS,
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
        tickers=(normalized,),
        prices_root=prices_root,
        universe=universe,
        required_sessions=max(BLUE_DIAMOND_LOAD_SESSIONS, config.required_price_rows),
    )
    prepared = merge_prices_and_rps(
        prices, rps_rows, lookbacks=BLUE_DIAMOND_RPS_LOOKBACKS
    )
    features = calculate_blue_diamond_features(
        prepared.merge(caps, on=["date", "ticker"], how="left", validate="one_to_one"),
        config=config,
        apply_turnover_filter=apply_turnover_filter,
    )
    result = features.loc[features["date"].between(start, end)].reset_index(drop=True)
    result.attrs.update(
        requested_start=start,
        requested_end=end,
        loaded_price_session_count=loaded_count,
        rps_snapshot_count=len(sessions),
        strategy_id=STRATEGY_ID,
        strategy_version=STRATEGY_VERSION,
        market_cap_session_counts=caps.attrs["session_counts"],
    )
    return result


def evaluate_blue_diamond(
    ticker: str,
    as_of_date: date | str,
    *,
    prices_root: Path = DEFAULT_OUTPUT_ROOT,
    universe_path: Path = DEFAULT_UNIVERSE,
    rps_root: Path | None = DEFAULT_RPS_ROOT,
    market_cap_root: Path = DEFAULT_MARKET_CAP_ROOT,
    rps_snapshots: pd.DataFrame | None = None,
    config: BlueDiamondConfig = DEFAULT_CONFIG,
    apply_turnover_filter: bool = True,
) -> pd.Series:
    """Return exact-session diagnostics, or an explicit missing-price result."""
    requested = coerce_session_date(as_of_date, lookbacks=BLUE_DIAMOND_RPS_LOOKBACKS)
    history = calculate_blue_diamond_history(
        ticker,
        requested,
        requested,
        prices_root=prices_root,
        universe_path=universe_path,
        rps_root=rps_root,
        market_cap_root=market_cap_root,
        rps_snapshots=rps_snapshots,
        config=config,
        apply_turnover_filter=apply_turnover_filter,
    )
    if not history.empty:
        return history.iloc[0].copy()
    values = dict.fromkeys(SCREEN_COLUMNS, np.nan)
    values.update({column: False for column in BOOLEAN_COLUMNS})
    values.update(
        date=requested,
        ticker=normalize_ticker(ticker),
        rps20=INVALID_RPS,
        rps50=INVALID_RPS,
        history_session_count=0,
        status="price_unavailable",
    )
    return pd.Series(values)


def screen_blue_diamond(
    as_of_date: date | str,
    *,
    signal_only: bool = True,
    prices_root: Path = DEFAULT_OUTPUT_ROOT,
    universe_path: Path = DEFAULT_UNIVERSE,
    rps_root: Path | None = DEFAULT_RPS_ROOT,
    market_cap_root: Path = DEFAULT_MARKET_CAP_ROOT,
    rps_snapshots: pd.DataFrame | None = None,
    market_cap_rows: pd.DataFrame | None = None,
    config: BlueDiamondConfig = DEFAULT_CONFIG,
    apply_turnover_filter: bool = True,
) -> pd.DataFrame:
    """Prefilter exact RPS, then calculate price histories only for candidates.

    signal_only=False selects setup, identical to signal for this strategy.
    Turnover remains calculated when apply_turnover_filter=False, but it does
    not decide eligibility. The default preserves the research strategy.
    """
    requested = coerce_session_date(as_of_date, lookbacks=BLUE_DIAMOND_RPS_LOOKBACKS)
    if market_cap_rows is None:
        caps = load_strategy_market_cap(
            (requested,),
            root=market_cap_root,
            universe_path=universe_path,
            allow_missing_snapshots=not apply_turnover_filter,
        )
        universe = load_universe(universe_path)
    else:
        universe = load_universe(universe_path)
        required_caps = {"date", "ticker", "market_cap"}
        missing_caps = sorted(required_caps.difference(market_cap_rows.columns))
        if missing_caps:
            raise ValueError(f"MarketCap rows are missing columns: {missing_caps}")
        caps = market_cap_rows.loc[:, ["date", "ticker", "market_cap"]].copy()
        caps["date"] = normalize_date_values(caps["date"])
        if not caps.empty and not bool(caps["date"].eq(requested).all()):
            raise ValueError("MarketCap rows must match the requested session exactly")
        if caps["ticker"].isna().any():
            raise ValueError("MarketCap rows contain an invalid ticker")
        caps["ticker"] = caps["ticker"].map(normalize_ticker).astype("string")
        if caps["ticker"].isna().any():
            raise ValueError("MarketCap rows contain an invalid ticker")
        if bool(caps.duplicated(["date", "ticker"]).any()):
            raise ValueError("MarketCap rows contain duplicate date/ticker keys")
        unknown = sorted(set(caps["ticker"]).difference(universe))
        if unknown:
            raise ValueError(
                f"MarketCap rows contain tickers outside the Universe: {unknown}"
            )
        cap_values = pd.to_numeric(caps["market_cap"], errors="coerce")
        if not bool((np.isfinite(cap_values) & cap_values.gt(0)).all()):
            raise ValueError("MarketCap rows contain invalid market_cap values")
        caps["market_cap"] = cap_values.astype("float64")
        session_key = requested.isoformat()
        session_counts = market_cap_rows.attrs.get("session_counts", {})
        counts = (
            session_counts.get(session_key)
            if isinstance(session_counts, dict)
            else None
        )
        if not isinstance(counts, dict):
            counts = {
                "market_cap_available_count": len(caps),
                "market_cap_missing_ticker_count": max(len(universe) - len(caps), 0),
            }
        caps.attrs["session_counts"] = {session_key: counts}
    rps_rows = load_or_calculate_rps(
        (requested,),
        lookbacks=BLUE_DIAMOND_RPS_LOOKBACKS,
        prices_root=prices_root,
        universe_path=universe_path,
        universe=universe,
        rps_root=rps_root,
        rps_snapshots=rps_snapshots,
    )
    candidates = tuple(
        rps_rows.loc[extreme_rps_mask(rps_rows, config=config), "ticker"]
    )
    current_rows = []
    loaded_count = 0
    if candidates:
        prices, loaded_count = load_strategy_price_history(
            end_date=requested,
            tickers=candidates,
            prices_root=prices_root,
            universe=universe,
            required_sessions=max(
                BLUE_DIAMOND_LOAD_SESSIONS, config.required_price_rows
            ),
        )
        prepared = merge_prices_and_rps(
            prices, rps_rows, lookbacks=BLUE_DIAMOND_RPS_LOOKBACKS
        )
        prepared = prepared.merge(
            caps, on=["date", "ticker"], how="left", validate="one_to_one"
        )
        for _, ticker_rows in prepared.groupby("ticker", sort=False):
            features = calculate_blue_diamond_features(
                ticker_rows,
                config=config,
                apply_turnover_filter=apply_turnover_filter,
            )
            current_rows.append(features.loc[features["date"].eq(requested)])
    result = _empty_result()
    insufficient_count = 0
    if current_rows:
        current = pd.concat(current_rows, ignore_index=True)
        insufficient_count = int(current["status"].eq("insufficient_history").sum())
        result = current.loc[
            current["signal" if signal_only else "setup"], SCREEN_COLUMNS
        ].sort_values("ticker", ignore_index=True)
    result.attrs.update(
        as_of_date=requested,
        universe_count=len(universe),
        momentum_candidate_count=len(candidates),
        signal_count=len(result),
        insufficient_history_count=insufficient_count,
        loaded_price_session_count=loaded_count,
        rps_snapshot_count=1,
        momentum_prefilter_used=True,
        strategy_id=STRATEGY_ID,
        strategy_version=STRATEGY_VERSION,
        **caps.attrs["session_counts"][requested.isoformat()],
    )
    return result
