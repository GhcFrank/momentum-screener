"""Experimental first-setup-row variant of 顺向火车2."""

from __future__ import annotations

from typing import Final

import pandas as pd  # type: ignore[import-untyped]

from momentum_screener.strategy_conditions import (
    Value,
    boolean,
    compare,
    get_condition_tree,
    group,
    set_condition_tree,
)
from momentum_screener.trend_reacceleration import (
    DEFAULT_CONFIG,
    TrendReaccelerationConfig,
    calculate_trend_reacceleration_features,
)

STRATEGY_ID: Final[str] = "trend_reacceleration_entry"
STRATEGY_VERSION: Final[str] = "1.0"
STRATEGY_NAME: Final[str] = "顺向火车2 · 首次触发（实验）"


def calculate_trend_reacceleration_entry_features(
    frame: pd.DataFrame, *, config: TrendReaccelerationConfig = DEFAULT_CONFIG
) -> pd.DataFrame:
    """Keep base diagnostics; signal only on entry into each setup episode.

    Evaluate the full warmed single-ticker history before any requested-date
    clipping, including the previous ticker row's RPS inputs.
    """
    result = calculate_trend_reacceleration_features(frame, config=config)
    if result.empty:
        return result
    return select_trend_reacceleration_entry(result)


def select_trend_reacceleration_entry(result: pd.DataFrame) -> pd.DataFrame:
    """Apply the canonical transition to an already calculated setup history."""
    result = result.copy()
    root = group(
        "signal",
        "AND",
        get_condition_tree(result)
        if "signal_condition" in result.attrs
        else boolean(
            "setup",
            label="Current Trend Reacceleration Setup",
            description=(
                "当前股票观测必须满足完整 Trend Reacceleration 基础 setup；"
                "setup 的动量、价格、均线、回撤及历史要求保持不变。"
            ),
        ),
        compare(
            "previous_setup_not_satisfied",
            Value("setup", shift=1, fill_value=False),
            "==",
            False,
            label="Previous Observation Was Outside Setup",
            available=(Value("date", shift=1),),
            description=(
                "完整预热历史先计算基础 setup，再按该股票日期排序后执行 SHIFT(setup, 1)："
                "上一股票观测的 setup 必须为 false，当前 setup 为 true 才是新一段首次触发；"
                "若前后观测都满足 setup，属于持续 setup，不产生 Entry signal。"
                "上一观测指该 ticker 的前一行，可跨过缺失交易日，并非上一交易所交易日；"
                "不得先裁剪到查询日期再 shift。无上一行时生产谓词以 false 补初值，"
                "诊断因无上一观测日期将该项标为不可用。"
            ),
        ),
        label="New Trend Setup Entry",
        description=(
            "当前基础 setup 必须通过，且上一股票观测不满足 setup；"
            "两项均为必需条件，只对每段 setup 的首次观测触发，而非持续 setup 的每一行。"
        ),
    )
    result["signal"] = root.mask(result)
    set_condition_tree(result, root)
    return result
