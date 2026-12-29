"""Daily Watch 3: strong RPS near long-term adjusted price highs."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Final

import numpy as np
import pandas as pd  # type: ignore[import-untyped]

from momentum_screener.market_cap_storage import DEFAULT_MARKET_CAP_ROOT
from momentum_screener.prices import (
    DEFAULT_OUTPUT_ROOT,
    DEFAULT_UNIVERSE,
    load_universe,
)
from momentum_screener.rps_storage import DEFAULT_RPS_ROOT
from momentum_screener.strategy_conditions import (
    Value,
    boolean,
    compare,
    definitions,
    get_condition_tree,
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
)
from momentum_screener.technical_features import (
    add_adjusted_ohlc,
    highest_value,
    rolling_count,
    rolling_every,
    safe_ratio,
)
from momentum_screener.universe import normalize_ticker

CORE_STRATEGY_ID: Final[str] = "daily_watch_3_core"
CORE_STRATEGY_VERSION: Final[str] = "1.0"
CORE_STRATEGY_NAME: Final[str] = "每日观察选股3 Core"

STRATEGY_ID: Final[str] = "daily_watch_3"
STRATEGY_VERSION: Final[str] = "1.0"
STRATEGY_NAME: Final[str] = "每日观察选股3"
STRATEGY_DESCRIPTION: Final[str] = (
    "Strong RPS + Long-term High Price Position + MarketCap Turnover Proxy < 20%"
)
RPS_LOOKBACKS: Final[tuple[int, int, int]] = (50, 120, 250)
LOAD_SESSIONS: Final[int] = 270


@dataclass(frozen=True, slots=True)
class DailyWatch3Config:
    recent_high_days: int = 5
    long_high_lookback: int = 250
    breakout_rps_threshold: float = 95.99
    breakout_rps120_rps50_threshold: float = 94.99
    near_high_ratio_1: float = 0.85
    near_high_rps_threshold_1: float = 96.99
    near_high_ratio_2: float = 0.70
    near_high_rps_threshold_2: float = 97.99
    max_turnover_proxy: float = 0.20

    def __post_init__(self) -> None:
        for name in ("recent_high_days", "long_high_lookback"):
            value = getattr(self, name)
            if type(value) is not int or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
        for name in (
            "breakout_rps_threshold",
            "breakout_rps120_rps50_threshold",
            "near_high_rps_threshold_1",
            "near_high_rps_threshold_2",
        ):
            value = getattr(self, name)
            if not np.isfinite(value) or not 0 <= value <= 100:
                raise ValueError(f"{name} must be finite and within 0..100")
        for name in ("near_high_ratio_1", "near_high_ratio_2", "max_turnover_proxy"):
            value = getattr(self, name)
            if not np.isfinite(value) or not 0 <= value <= 1:
                raise ValueError(f"{name} must be finite and within 0..1")

    @property
    def required_price_rows(self) -> int:
        """Rows needed for five independently complete 250-row rolling highs."""

        return self.long_high_lookback + self.recent_high_days - 1


DEFAULT_CONFIG = DailyWatch3Config()
BOOLEAN_COLUMNS = (
    "rps_available",
    "price_available",
    "history_sufficient",
    "is_250d_close_high",
    "recent_250d_close_high",
    "rps_condition_1a",
    "rps_condition_1b",
    "high_breakout_ok",
    "near_high_85_ok",
    "near_high_70_ok",
    "core_signal",
    "market_cap_available",
    "turnover_market_cap_proxy_available",
    "normal_turnover",
    "setup",
    "signal",
)
SCREEN_COLUMNS = (
    "date",
    "ticker",
    "raw_close",
    "adj_close",
    "adj_high",
    "volume",
    "rps50",
    "rps120",
    "rps250",
    "high_close_250",
    "high_250_intraday",
    "price_position_250_high",
    "is_250d_close_high",
    "recent_250d_close_high",
    "rps_condition_1a",
    "rps_condition_1b",
    "high_breakout_ok",
    "near_high_85_ok",
    "near_high_70_ok",
    "core_signal",
    "market_cap",
    "market_cap_available",
    "dollar_volume",
    "turnover_market_cap_proxy",
    "turnover_market_cap_proxy_available",
    "normal_turnover",
    "rps_available",
    "price_available",
    "history_session_count",
    "history_sufficient",
    "setup",
    "signal",
    "status",
)


class DailyWatch3Error(StrategyDataError):
    """Daily Watch 3 cannot be evaluated with the requested data."""


def _empty_result() -> pd.DataFrame:
    rows = pd.DataFrame(columns=SCREEN_COLUMNS)
    for column in BOOLEAN_COLUMNS:
        rows[column] = rows[column].astype("bool")
    return rows


def daily_watch_3_rps_mask(
    rows: pd.DataFrame, *, config: DailyWatch3Config = DEFAULT_CONFIG
) -> pd.Series:
    """Return the exact union of RPS branches used by all three modules."""

    required = {"rps50", "rps120", "rps250"}
    missing = sorted(required.difference(rows.columns))
    if missing:
        raise ValueError(f"Daily Watch 3 RPS input is missing columns: {missing}")
    conditions = definitions(daily_watch_3_conditions(config))
    return group(
        "rps_prefilter",
        "OR",
        conditions["rps_condition_1a"],
        conditions["rps_condition_1b"],
        label="Alternative breakout RPS qualifications",
        description="当前观测的 RPS 预筛选：三个所需 RPS 都可用后，单项中长期 RPS 分支或 RPS120 与 RPS50 组合分支满足任意一个即可；与正式策略使用同一资格定义。",
    ).mask(rows)


def daily_watch_3_conditions(config: DailyWatch3Config = DEFAULT_CONFIG):
    """Canonical alternative qualifications used by formal and Core screening."""
    available = group(
        "rps_available",
        "AND",
        *(rps_available(f"rps{n}") for n in RPS_LOOKBACKS),
        label="All required RPS values available",
        description="必要数据条件：当前观测的 RPS50、RPS120 和 RPS250 都须有同日有效值；即使某个可选分支不直接比较其中一项，该数据要求仍应用，不以其他日期补齐。",
    )
    one_a = group(
        "rps_condition_1a",
        "AND",
        available,
        group(
            "breakout_rps_or",
            "OR",
            *(
                compare(
                    f"breakout_rps{n}",
                    f"rps{n}",
                    ">",
                    config.breakout_rps_threshold,
                    label=f"Breakout RPS{n} strength",
                    unit="RPS points",
                    description=f"近期创新高资格的单项 RPS 可选分支：当前 RPS{n} 必须严格高于突破强度下限；相等不通过，同组任一 RPS 分支通过即可。",
                )
                for n in (120, 250)
            ),
            label="RPS120 or RPS250 breakout strength",
            description="近期创新高资格的第一种 RPS 分支：当前 RPS120 或 RPS250 严格超过各自相同的突破下限，任意一个通过即可。",
        ),
        label="Single-period breakout RPS qualification",
        description="近期创新高资格的第一个可选分支：全部所需 RPS 可用，且 RPS120 或 RPS250 至少一个达到严格的突破强度要求；可替代组合 RPS 分支。",
    )
    one_b = group(
        "rps_condition_1b",
        "AND",
        available,
        *(
            compare(
                f"combined_rps{n}",
                f"rps{n}",
                ">",
                config.breakout_rps120_rps50_threshold,
                label=f"Combined breakout RPS{n} strength",
                unit="RPS points",
                description=f"近期创新高资格的组合 RPS 分支：当前 RPS{n} 必须严格高于组合下限；RPS120 与 RPS50 两项必须同时通过，等于不通过。",
            )
            for n in (120, 50)
        ),
        label="Combined RPS120 and RPS50 breakout qualification",
        description="近期创新高资格的第二个可选分支：全部所需 RPS 可用，且当前 RPS120 和 RPS50 都严格高于组合下限；不比较二者总和，可替代单项 RPS 分支。",
    )
    breakout = group(
        "high_breakout_ok",
        "AND",
        boolean(
            "recent_250d_close_high",
            label=f"Recent {config.long_high_lookback}-observation adjusted-close high",
            available=(Value("history_sufficient"),),
            display=Value("is_250d_close_high", count=config.recent_high_days),
            threshold=1,
            description=(
                f"近期创新高分支的必要条件：最近 {config.recent_high_days} 条股票观测（含当前）中，"
                f"至少有一次复权 Close 等于该观测自身最近 {config.long_high_lookback} 条观测（含该日）的最高复权 Close；"
                "并列最高也计入。每个被检查观测的完整滚动最高价窗口都须可用，缺失不回填；Actual 显示满足创新高的观测次数。"
            ),
        ),
        group(
            "breakout_alternatives",
            "OR",
            one_a,
            one_b,
            label="Alternative RPS qualifications for a recent high",
            description="近期创新高分支所需 RPS 资格：单项 RPS120/RPS250 突破强度，或 RPS120 与 RPS50 组合强度，任一个完整分支通过即可。",
        ),
        label="Recent adjusted-close high qualification",
        description="核心资格的第一个可选分支：近期出现完整窗口的复权收盘新高，并满足至少一个 RPS 突破资格；不要求当前当天创新高。",
    )
    near = tuple(
        group(
            f"near_high_{label}_ok",
            "AND",
            available,
            compare(
                f"price_position_{label}",
                "price_position_250_high",
                ">=",
                ratio,
                label=f"Adjusted-price position for near-high branch {1 if label == 85 else 2}",
                unit="ratio",
                description=(
                    f"价格位置分支 {1 if label == 85 else 2} 的必要条件：当前复权 Close / 最近 "
                    f"{config.long_high_lookback} 条观测（含当前）的最高复权 High 达到本分支下限；"
                    "包含等于，最高价窗口必须完整有效。这里分母使用盘中 High，不是收盘 Close。"
                ),
            ),
            group(
                f"near_high_{label}_rps",
                "OR",
                *(
                    compare(
                        f"near_high_{label}_rps{n}",
                        f"rps{n}",
                        ">",
                        threshold,
                        label=f"RPS{n} strength for near-high branch {1 if label == 85 else 2}",
                        unit="RPS points",
                        description=(
                            f"价格位置分支 {1 if label == 85 else 2} 的 RPS 可选条件：当前 RPS{n} "
                            "严格超过该分支的强度下限；等于不通过。同组 RPS120 与 RPS250 任一通过即可。"
                        ),
                    )
                    for n in (120, 250)
                ),
                label=f"Alternative RPS strength for near-high branch {1 if label == 85 else 2}",
                description=f"价格位置分支 {1 if label == 85 else 2} 的必要子组：当前 RPS120 或 RPS250 严格超过本分支下限，任一通过即可。",
            ),
            label=f"Near-high price and RPS qualification {1 if label == 85 else 2}",
            description=(
                f"核心资格的价格位置可选分支 {1 if label == 85 else 2}：全部所需 RPS 可用，"
                "当前复权收盘价相对长期最高复权 High 的比例达到本分支下限，且 RPS120 或 RPS250 达到本分支强度要求；"
                "通过本分支即可替代近期收盘创新高或另一价格位置分支，无需另行近期创新高。"
            ),
        )
        for label, ratio, threshold in (
            (85, config.near_high_ratio_1, config.near_high_rps_threshold_1),
            (70, config.near_high_ratio_2, config.near_high_rps_threshold_2),
        )
    )
    core = group(
        "core_signal",
        "AND",
        boolean(
            "history_sufficient",
            label="Sufficient valid adjusted-price history",
            availability=True,
            display=Value("history_session_count"),
            threshold=config.required_price_rows,
            description=(
                f"必要的数据条件：最近连续 {config.required_price_rows} 条该股票观测（含当前）都必须有有效复权 OHLC；"
                f"窗口由 {config.long_high_lookback} 条长期最高价及 {config.recent_high_days} 条近期检查所需历史确定。"
                "原始 OHLC、保存的复权 Close 及复权因子必须有限且严格为正，缺失不回填。"
                "Actual 显示载入观测总数，足够行数本身不保证每行有效。"
            ),
        ),
        available,
        group(
            "qualification_alternatives",
            "OR",
            breakout,
            *near,
            label="Alternative price and RPS qualifications",
            description="核心资格的三个可选分支：近期复权收盘创新高配合 RPS，或两个分别配置的价格位置与 RPS 分支；任一个完整分支通过即可，仍需外围历史和 RPS 数据条件通过。",
        ),
        label="Core technical signal",
        description="核心技术资格：有效复权价格历史充足、当前三项所需 RPS 均可用，并至少通过一个价格与 RPS 可选分支。Core 与换手过滤版复用本组，Core 不应用换手资格。",
    )
    turnover = group(
        "normal_turnover",
        "AND",
        boolean(
            "turnover_market_cap_proxy_available",
            label="Exact-date turnover proxy inputs available",
            availability=True,
            description="换手过滤版的必要数据条件：当前观测同日 Market Cap 和未复权原始 Close 均须有限且 > 0，原始 Volume 须有限且 >= 0；不使用复权价格或其他日期市值替代。缺少任一项则换手代理值不可用。",
        ),
        compare(
            "turnover_limit",
            "turnover_market_cap_proxy",
            "<",
            config.max_turnover_proxy,
            label="Market-cap turnover proxy below limit",
            unit="ratio",
            description="换手过滤版的必要条件：当前未复权原始 Close × 原始 Volume / 同日 Market Cap 严格低于上限；等于不通过。这是市值换手代理值，并非流通股换手率，Core 不应用此条件。",
        ),
        label="Market-cap turnover proxy eligibility",
        description="仅换手过滤版应用：同日市值、原始收盘价和成交量须可用，且原始成交金额 / 同日市值严格低于上限；Core 不应用本组。",
    )
    return group(
        "signal",
        "AND",
        core,
        turnover,
        label="Turnover-filtered Daily Watch 3 signal",
        description="最终 Daily Watch 3 信号要求核心技术资格与市值换手代理值资格同时满足；逐条观测判定，不要求由前一观测的不满足状态新转入。",
    )


def calculate_daily_watch_3_features(
    frame: pd.DataFrame,
    *,
    config: DailyWatch3Config = DEFAULT_CONFIG,
    apply_turnover_filter: bool = True,
) -> pd.DataFrame:
    """Calculate the shared Core and formal signal diagnostics once per ticker.

    Technical conditions use adjusted OHLC. ``turnover_market_cap_proxy`` is
    explicitly a MarketCap approximation, calculated from raw Close and raw
    Volume. It is not float-share turnover.
    """

    required = {"date", "ticker", "open", "high", "low", "close", "adj_close", "volume"}
    missing = sorted(required.difference(frame.columns))
    if missing:
        raise ValueError(f"Daily Watch 3 input is missing columns: {missing}")
    if frame.empty:
        return _empty_result()

    result = frame.copy()
    _root = daily_watch_3_conditions(config)
    _conditions = definitions(_root)
    result["date"] = normalize_date_values(result["date"])
    if result["ticker"].isna().any() or result["ticker"].astype(str).nunique() != 1:
        raise ValueError("Daily Watch 3 features require exactly one ticker")
    result = result.sort_values("date", kind="mergesort", ignore_index=True)
    if result["date"].duplicated().any():
        raise ValueError("Daily Watch 3 input contains duplicate ticker dates")

    for column in ("rps50", "rps120", "rps250", "market_cap"):
        if column not in result:
            result[column] = np.nan
        result[column] = pd.to_numeric(result[column], errors="coerce").astype(
            "float64"
        )
    result["rps_available"] = (
        result["rps50"].between(0, 100)
        & result["rps120"].between(0, 100)
        & result["rps250"].between(0, 100)
    )

    result["raw_close"] = pd.to_numeric(result["close"], errors="coerce").astype(
        "float64"
    )
    result["volume"] = pd.to_numeric(result["volume"], errors="coerce").astype(
        "float64"
    )
    result = add_adjusted_ohlc(result)
    close = result["adj_close"]
    high = result["adj_high"]

    result["high_close_250"] = highest_value(close, config.long_high_lookback)
    result["is_250d_close_high"] = result["high_close_250"].notna() & close.eq(
        result["high_close_250"]
    )
    complete_recent_highs = rolling_every(
        result["high_close_250"].notna(), config.recent_high_days
    )
    result["recent_250d_close_high"] = (
        rolling_count(result["is_250d_close_high"], config.recent_high_days).ge(1)
        & complete_recent_highs
    )

    result["rps_condition_1a"] = _conditions["rps_condition_1a"].mask(result)
    result["rps_condition_1b"] = _conditions["rps_condition_1b"].mask(result)
    result["high_breakout_ok"] = _conditions["high_breakout_ok"].mask(result)

    result["high_250_intraday"] = highest_value(high, config.long_high_lookback)
    result["price_position_250_high"] = safe_ratio(close, result["high_250_intraday"])
    result["near_high_85_ok"] = _conditions["near_high_85_ok"].mask(result)
    result["near_high_70_ok"] = _conditions["near_high_70_ok"].mask(result)

    result["price_available"] = result["adjusted_ohlc_valid"]
    result["history_session_count"] = np.arange(1, len(result) + 1)
    result["history_sufficient"] = rolling_every(
        result["adjusted_ohlc_valid"], config.required_price_rows
    )
    result["core_signal"] = _conditions["core_signal"].mask(result)

    turnover = calculate_turnover_columns(result)
    result["market_cap_available"] = np.isfinite(result["market_cap"]) & result[
        "market_cap"
    ].gt(0)
    result["dollar_volume"] = turnover["dollar_volume"]
    result["turnover_market_cap_proxy"] = turnover["turnover"]
    result["turnover_market_cap_proxy_available"] = turnover["turnover_available"]
    result["normal_turnover"] = _conditions["normal_turnover"].mask(result)
    result["signal"] = (_root if apply_turnover_filter else _root.children[0]).mask(
        result
    )
    result["setup"] = result["signal"]
    result["status"] = np.select(
        [
            ~result["price_available"],
            ~result["history_sufficient"],
            ~result["rps_available"],
            ~result["market_cap_available"],
            ~result["turnover_market_cap_proxy_available"],
        ],
        [
            "price_unavailable",
            "insufficient_history",
            "rps_unavailable",
            "market_cap_unavailable",
            "turnover_market_cap_proxy_unavailable",
        ],
        default="ok",
    )
    for column in BOOLEAN_COLUMNS:
        result[column] = result[column].fillna(False).astype("bool")
    set_condition_tree(result, _root if apply_turnover_filter else _root.children[0])
    return result


def calculate_daily_watch_3_core_features(
    frame: pd.DataFrame, *, config: DailyWatch3Config = DEFAULT_CONFIG
) -> pd.DataFrame:
    """Select the turnover-free research signal from the shared diagnostics."""

    result = calculate_daily_watch_3_features(frame, config=config)
    if result.empty:
        return result
    set_condition_tree(result, get_condition_tree(result).children[0])
    result["signal"] = result["core_signal"]
    result["setup"] = result["core_signal"]
    result.loc[
        result["status"].isin(
            ["market_cap_unavailable", "turnover_market_cap_proxy_unavailable"]
        ),
        "status",
    ] = "ok"
    return result


def _injected_market_cap_rows(
    rows: pd.DataFrame, *, session: date, universe: tuple[str, ...]
) -> pd.DataFrame:
    required = {"date", "ticker", "market_cap"}
    missing = sorted(required.difference(rows.columns))
    if missing:
        raise ValueError(f"MarketCap rows are missing columns: {missing}")
    caps = rows.loc[:, ["date", "ticker", "market_cap"]].copy()
    caps["date"] = normalize_date_values(caps["date"])
    if not caps.empty and not bool(caps["date"].eq(session).all()):
        raise ValueError("MarketCap rows must match the requested session exactly")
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
    values = pd.to_numeric(caps["market_cap"], errors="coerce")
    if not bool((np.isfinite(values) & values.gt(0)).all()):
        raise ValueError("MarketCap rows contain invalid market_cap values")
    caps["market_cap"] = values.astype("float64")
    session_key = session.isoformat()
    source_counts = rows.attrs.get("session_counts", {})
    counts = source_counts.get(session_key) if isinstance(source_counts, dict) else None
    if not isinstance(counts, dict):
        counts = {
            "market_cap_available_count": len(caps),
            "market_cap_missing_ticker_count": max(len(universe) - len(caps), 0),
        }
    caps.attrs["session_counts"] = {session_key: counts}
    return caps


def screen_daily_watch_3(
    as_of_date: date | str,
    *,
    signal_only: bool = True,
    prices_root: Path = DEFAULT_OUTPUT_ROOT,
    universe_path: Path = DEFAULT_UNIVERSE,
    rps_root: Path | None = DEFAULT_RPS_ROOT,
    market_cap_root: Path = DEFAULT_MARKET_CAP_ROOT,
    rps_snapshots: pd.DataFrame | None = None,
    market_cap_rows: pd.DataFrame | None = None,
    config: DailyWatch3Config = DEFAULT_CONFIG,
    apply_turnover_filter: bool = True,
) -> pd.DataFrame:
    """Screen with optional turnover eligibility and exact-session diagnostics.

    The default preserves the formal research strategy. Disabling the filter
    still calculates and returns turnover whenever MarketCap is available.
    """

    requested = coerce_session_date(as_of_date, lookbacks=RPS_LOOKBACKS)
    universe = load_universe(universe_path)
    caps = (
        load_strategy_market_cap(
            (requested,),
            root=market_cap_root,
            universe_path=universe_path,
            allow_missing_snapshots=not apply_turnover_filter,
        )
        if market_cap_rows is None
        else _injected_market_cap_rows(
            market_cap_rows, session=requested, universe=universe
        )
    )
    rps_rows = load_or_calculate_rps(
        (requested,),
        lookbacks=RPS_LOOKBACKS,
        prices_root=prices_root,
        universe_path=universe_path,
        universe=universe,
        rps_root=rps_root,
        rps_snapshots=rps_snapshots,
    )
    candidates = tuple(rps_rows.loc[daily_watch_3_rps_mask(rps_rows), "ticker"])
    current_rows: list[pd.DataFrame] = []
    loaded_count = 0
    if candidates:
        prices, loaded_count = load_strategy_price_history(
            end_date=requested,
            tickers=candidates,
            prices_root=prices_root,
            universe=universe,
            required_sessions=max(LOAD_SESSIONS, config.required_price_rows),
        )
        prepared = merge_prices_and_rps(prices, rps_rows, lookbacks=RPS_LOOKBACKS)
        prepared = prepared.merge(
            caps, on=["date", "ticker"], how="left", validate="one_to_one"
        )
        for _, ticker_rows in prepared.groupby("ticker", sort=False):
            features = calculate_daily_watch_3_features(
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
        rps_candidate_count=len(candidates),
        signal_count=len(result),
        insufficient_history_count=insufficient_count,
        loaded_price_session_count=loaded_count,
        rps_snapshot_count=1,
        rps_prefilter_used=True,
        turnover_definition="raw_close * volume / point_in_time_market_cap",
        turnover_is_market_cap_proxy=True,
        turnover_is_float_share_turnover=False,
        strategy_id=STRATEGY_ID,
        strategy_version=STRATEGY_VERSION,
        **caps.attrs["session_counts"][requested.isoformat()],
    )
    return result
