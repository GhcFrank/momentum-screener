"""Point-in-time implementation of the Monthly Reversal 6.2 strategy."""

from __future__ import annotations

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
    resolve_strategy_sessions,
    sessions_in_range,
)
from momentum_screener.technical_features import (
    add_adjusted_ohlc,
    highest_value,
    lowest_value,
    moving_average,
    rolling_count,
)
from momentum_screener.universe import normalize_ticker

MONTHLY_REVERSAL_RPS_LOOKBACKS: Final[tuple[int, int]] = (50, 120)
MONTHLY_REVERSAL_SIGNAL_WINDOW: Final[int] = 15
MONTHLY_REVERSAL_REQUIRED_PRICE_ROWS: Final[int] = 250
MONTHLY_REVERSAL_REQUIRED_SIGNAL_ROWS: Final[int] = 264
# Load extra XNYS sessions so occasional missing ticker rows do not turn a
# sufficient history into an artificial partial window.  Indicators themselves
# still use their exact formula windows.
MONTHLY_REVERSAL_LOAD_SESSIONS: Final[int] = 320
_MA200_COUNT_WINDOW: Final[int] = 45

_PRICE_INPUT_COLUMNS: Final[tuple[str, ...]] = (
    "date",
    "ticker",
    "open",
    "high",
    "low",
    "close",
    "adj_close",
)
FYX_BOOLEAN_COLUMNS: Final[tuple[str, ...]] = (
    "fyx11",
    "fyx12",
    "fyx1",
    "fyx130",
    "fyx131",
    "fyx13",
    "fyx21",
    "fyx22",
    "fyx23",
    "fyx2",
    "nh80",
    "fyx31",
    "fyx32",
    "fyx3",
    "fyx4",
    "nn200",
    "lnn200",
    "fyx51",
    "fyx52",
    "fyx5",
    "fyx601",
    "fyx602",
    "fyx603",
    "fyx61",
    "fyx62",
    "fyx63",
    "fyx6",
    "fyx71",
    "fyx72",
    "fyx73",
    "fyx7",
    "yxfz",
    "signal",
)
SCREEN_COLUMNS: Final[tuple[str, ...]] = (
    "date",
    "ticker",
    "rps50",
    "rps120",
    "adj_close",
    "fyx1",
    "fyx2",
    "fyx3",
    "fyx4",
    "fyx5",
    "fyx6",
    "fyx7",
    "yxfz",
    "signal",
    "status",
)


class MonthlyReversalError(StrategyDataError):
    """Base error for a Monthly Reversal query that cannot run safely."""


class MonthlyReversalTickerNotFoundError(MonthlyReversalError):
    """Raised when a requested ticker is not in the selected Universe."""


def monthly_reversal_conditions():
    """Complete canonical FYX hierarchy; temporal suppression is preserved."""

    def reference_descriptions(reference):
        reference = Value(reference) if isinstance(reference, str) else reference
        descriptions = []
        for column in (reference.column, reference.denominator):
            if column is None:
                continue
            if column.startswith("ma") and column[2:].isdigit():
                descriptions.append(
                    f"{column} 为最近 {column[2:]} 个本股观测（含当日）的复权收盘价简单均线，要求完整窗口。"
                )
            elif column.startswith(("hhv_h_", "hhv_c_", "llv_l_")):
                operation, field, window = column.split("_")
                price = {"h": "复权最高价", "c": "复权收盘价", "l": "复权最低价"}[field]
                extreme = "最大值" if operation == "hhv" else "最小值"
                descriptions.append(
                    f"{column} 为最近 {window} 个本股观测（含当日）的{price}{extreme}，要求完整窗口。"
                )
        if reference.denominator:
            descriptions.append(
                f"本比率以 {reference.column} 为分子、{reference.denominator} 为分母；"
                "两者须有限且分母严格为正。"
            )
        if reference.shift:
            descriptions.append(
                f"REF 位移取前 {reference.shift} 个本股观测的引用值；不按日历日计，缺失交易日不补行。"
            )
        return descriptions

    def c(key, column, op, threshold, unit="price", *, label, description):
        source_descriptions = reference_descriptions(column)
        if isinstance(threshold, Value):
            source_descriptions += reference_descriptions(threshold)
        explanation = "".join(dict.fromkeys(source_descriptions))
        return compare(
            key,
            column,
            op,
            threshold,
            unit=unit,
            label=label,
            description=description + explanation,
        )

    def g(key, op, *children, label, description):
        return group(key, op, *children, label=label, description=description)

    fyx11 = c(
        "fyx11",
        "rps50",
        ">",
        87,
        "RPS points",
        label="RPS50 Strength (FYX11)",
        description="当日持久化 RPS50 必须严格超过门槛；缺失值或无效哨兵值不可用。",
    )
    fyx12 = c(
        "fyx12",
        "rps120",
        ">",
        90,
        "RPS points",
        label="RPS120 Strength (FYX12)",
        description="当日持久化 RPS120 必须严格超过门槛；缺失值或无效哨兵值不可用。",
    )
    fyx1 = g(
        "fyx1",
        "OR",
        fyx11,
        fyx12,
        label="Relative Strength Qualification (FYX1)",
        description="当日相对强度资格：RPS50 或 RPS120 的严格门槛至少满足一项。",
    )
    fyx130 = g(
        "fyx130",
        "OR",
        c(
            "rps50_90",
            "rps50",
            ">=",
            90,
            "RPS points",
            label="RPS50 Inclusive Strength",
            description="当日持久化 RPS50 达到门槛即可；这是 FYX130 的一个可选分支。",
        ),
        c(
            "rps120_90",
            "rps120",
            ">=",
            90,
            "RPS points",
            label="RPS120 Inclusive Strength",
            description="当日持久化 RPS120 达到门槛即可；这是 FYX130 的一个可选分支。",
        ),
        label="High-Strength Alternative (FYX130)",
        description="RPS50 或 RPS120 至少一项达到含等号门槛；供新高组合分支复用。",
    )
    fyx131 = c(
        "fyx131",
        "adj_close",
        ">=",
        Value("hhv_c_70"),
        label="Adjusted Close at Rolling High (FYX131)",
        description="当日复权收盘价达到含当日在内的完整滚动收盘价最高值；窗口由公式右值给出。",
    )
    fyx13 = g(
        "fyx13",
        "AND",
        fyx130,
        fyx131,
        label="High Strength with Closing High (FYX13)",
        description="同时要求 FYX130 的相对强度资格及 FYX131 的复权收盘新高；供多个替代路径复用。",
    )
    fyx2 = g(
        "fyx2",
        "OR",
        g(
            "fyx21",
            "AND",
            c(
                "low50_above_low200",
                "llv_l_50",
                ">",
                Value("llv_l_200"),
                label="Recent Low Above Longer-Window Low",
                description="较短窗口的复权最低价必须严格高于较长窗口最低价；两个完整窗口均含当日。",
            ),
            fyx13,
            label="Longer-Window Rising Low with Closing High (FYX21)",
            description="较短窗口低点抬高，并同时满足 FYX13 的相对强度与收盘新高；是 FYX2 的替代路径。",
        ),
        g(
            "fyx22",
            "AND",
            c(
                "low30_above_low120",
                "llv_l_30",
                ">",
                Value("llv_l_120"),
                label="Intermediate Low Above Longer-Window Low",
                description="较短窗口的复权最低价必须严格高于较长窗口最低价；两个完整窗口均含当日。",
            ),
            fyx13,
            label="Intermediate Rising Low with Closing High (FYX22)",
            description="另一组窗口的低点抬高，并同时满足 FYX13；是 FYX2 的替代路径，窗口见子条件。",
        ),
        g(
            "fyx23",
            "AND",
            c(
                "low20_above_low50",
                "llv_l_20",
                ">",
                Value("llv_l_50"),
                label="Short-Window Low Above Intermediate Low",
                description="短窗口的复权最低价必须严格高于中窗口最低价；完整窗口含当日。",
            ),
            c(
                "low10_above_low20",
                "llv_l_10",
                ">",
                Value("llv_l_20"),
                label="Shortest-Window Low Above Short-Window Low",
                description="更短窗口的复权最低价必须严格高于短窗口最低价；与前项同时成立。",
            ),
            label="Nested Rising Lows (FYX23)",
            description="两级嵌套窗口的复权最低价依次严格抬高；此 FYX2 替代路径不额外要求 FYX13。",
        ),
        label="Rising-Low Structure Alternatives (FYX2)",
        description="FYX21、FYX22、FYX23 三种低点结构至少满足一项；前两项还要求 FYX13。",
    )
    recent_high_count = Value("nh80", count=10)
    fyx3 = g(
        "fyx3",
        "OR",
        boolean(
            "fyx31",
            label="Recent Rolling High Event (FYX31)",
            display=recent_high_count,
            threshold=1,
            available=(
                Value("hhv_h_80", count=10, valid_count=True),
                Value("adj_high", count=10, valid_count=True),
            ),
            description=(
                f"最近 {recent_high_count.count} 个本股观测（含当日）至少一次满足 "
                "NH80 = 当日复权最高价 >= 该日自己的完整 80 观测最高价；"
                f"这 {recent_high_count.count} 次历史比较必须全部可用，缺失不可跳过或补值。"
            ),
        ),
        g(
            "fyx32",
            "AND",
            g(
                "new_50_high",
                "OR",
                c(
                    "close_50_high",
                    "adj_close",
                    ">=",
                    Value("hhv_c_50"),
                    label="Adjusted Closing High",
                    description="当日复权收盘价达到自身完整滚动窗口的最高收盘价；窗口含当日。",
                ),
                c(
                    "high_50_high",
                    "adj_high",
                    ">=",
                    Value("hhv_h_50"),
                    label="Adjusted Intraday High",
                    description="当日复权最高价达到自身完整滚动窗口的最高价；窗口含当日。",
                ),
                label="Current Closing or Intraday High",
                description="当日复权收盘价或复权最高价至少一项达到各自滚动新高；两条路径任选其一。",
            ),
            fyx130,
            label="Current High with RPS Qualification (FYX32)",
            description="当日收盘或盘中新高与 FYX130 的相对强度资格必须同时成立；是 FYX3 的替代路径。",
        ),
        label="Recent or Current High Alternatives (FYX3)",
        description="最近出现过自身滚动高点（FYX31），或当日新高并满足 RPS 条件（FYX32），任一即可。",
    )
    fyx4 = g(
        "fyx4",
        "AND",
        c(
            "close_above_ma20",
            "adj_close",
            ">",
            Value("ma20"),
            label="Adjusted Close Above Short Moving Average",
            description="当日复权收盘价必须严格高于复权收盘价简单移动平均线；均线窗口见公式。",
        ),
        c(
            "close_above_ma200",
            "adj_close",
            ">",
            Value("ma200"),
            label="Adjusted Close Above Long Moving Average",
            description="当日复权收盘价必须严格高于复权收盘价长期简单移动平均线。",
        ),
        c(
            "ma120_ma200_ratio",
            Value("ma120", denominator="ma200"),
            ">",
            0.9,
            "ratio",
            label="Intermediate to Long Moving-Average Ratio",
            description="复权收盘均线之比必须严格超过门槛；分母均线必须有限且为正，完整窗口含当日。",
        ),
        label="Price and Moving-Average Position (FYX4)",
        description="复权收盘价同时严格高于两条均线，且中长期均线比率满足要求；三项均为必需。",
    )
    above200_context = (
        f"最近 {_MA200_COUNT_WINDOW} 个本股观测（含当日）中，"
        "复权收盘价严格高于该日自身 MA200 的次数；全部历史比较必须可用。"
    )
    above200_minimum = c(
        "above200_more_than2",
        "aa200",
        ">",
        2,
        "observations",
        label="Minimum Historical Closes Above MA200",
        description=above200_context,
    )
    fyx5 = g(
        "fyx5",
        "OR",
        g(
            "fyx51",
            "AND",
            above200_minimum,
            c(
                "above200_less_than45",
                "aa200",
                "<",
                _MA200_COUNT_WINDOW,
                "observations",
                label="Not All Historical Closes Above MA200",
                description=above200_context + "同时要求不是每个观测都在均线上方。",
            ),
            label="Partial Above-MA200 History (FYX51)",
            description="历史收盘站上各自 MA200 的次数必须处于两个严格边界之间；是 FYX5 的替代路径。",
        ),
        g(
            "fyx52",
            "AND",
            c(
                "low_below200_count",
                "laa200",
                ">",
                0,
                "observations",
                label="Historical Low Below MA200",
                description=(
                    f"最近 {_MA200_COUNT_WINDOW} 个本股观测（含当日）中，"
                    "复权最低价严格低于该日自身 MA200 的次数；全部历史比较必须可用。"
                ),
            ),
            above200_minimum,
            label="MA200 Low Contact with Above-Average Closes (FYX52)",
            description="历史窗口至少出现过复权最低价低于自身 MA200，且收盘在自身 MA200 上方的次数达到要求。",
        ),
        label="Historical MA200 Position Alternatives (FYX5)",
        description="FYX51 的收盘站上均线次数区间，或 FYX52 的低点下穿与收盘次数组合，至少满足一项。",
    )
    ma120_rising = c(
        "ma120_ref15",
        "ma120",
        ">=",
        Value("ma120", shift=15),
        label="Intermediate Moving Average Not Lower Than Earlier Observation",
        description="当前复权收盘均线不低于先前本股观测的同一均线；回看位移见公式，按观测而非日历日计。",
    )
    ma200_rising = c(
        "ma200_ref15",
        "ma200",
        ">=",
        Value("ma200", shift=15),
        label="Long Moving Average Not Lower Than Earlier Observation",
        description="当前复权收盘均线不低于先前本股观测的同一均线；两端均线均需完整历史。",
    )
    fyx601 = g(
        "fyx601",
        "OR",
        ma120_rising,
        ma200_rising,
        label="At Least One Nondecreasing Moving Average (FYX601)",
        description="中期或长期复权收盘均线至少一条不低于其先前观测值；供较窄平台分支使用。",
    )
    fyx602 = g(
        "fyx602",
        "AND",
        ma120_rising,
        ma200_rising,
        label="Both Moving Averages Nondecreasing (FYX602)",
        description="中期与长期复权收盘均线都不能低于各自先前观测值；比 FYX601 多要求另一条均线。",
    )
    fyx603 = g(
        "fyx603",
        "AND",
        c(
            "ma120_above200",
            "ma120",
            ">",
            Value("ma200"),
            label="Intermediate Moving Average Above Long Moving Average",
            description="当前较短期复权收盘均线必须严格高于较长期均线；每条均线使用自己的完整窗口。",
        ),
        c(
            "ma200_above250",
            "ma200",
            ">",
            Value("ma250"),
            label="Long Moving Average Above Longest Moving Average",
            description="当前长期复权收盘均线必须严格高于更长期均线；与前项共同形成严格均线排序。",
        ),
        label="Strict Long-Term Moving-Average Ordering (FYX603)",
        description="两组相邻复权收盘均线比较均严格成立，即 MA120 > MA200 > MA250。",
    )
    platform = Value("hhv_h_30", denominator="llv_l_120")
    fyx6 = g(
        "fyx6",
        "OR",
        g(
            "fyx61",
            "AND",
            c(
                "platform_150",
                platform,
                "<",
                1.50,
                "ratio",
                label="Narrower High-to-Low Range Ratio",
                description="较短窗口复权最高价除以较长窗口复权最低价，必须严格低于本分支门槛；窗口含当日。",
            ),
            fyx601,
            label="Narrower Range with One Nondecreasing Average (FYX61)",
            description="高低价窗口比率满足较窄门槛，且 FYX601 至少一条均线不下降；是 FYX6 的替代路径。",
        ),
        g(
            "fyx62",
            "AND",
            c(
                "platform_160",
                platform,
                "<",
                1.60,
                "ratio",
                label="Intermediate High-to-Low Range Ratio",
                description="同一复权高低价窗口比率必须严格低于本分支门槛；分母须有限且为正。",
            ),
            fyx602,
            label="Intermediate Range with Both Averages Nondecreasing (FYX62)",
            description="高低价窗口比率满足本分支门槛，且 FYX602 的两条均线都不下降；是 FYX6 的替代路径。",
        ),
        g(
            "fyx63",
            "AND",
            c(
                "platform_175",
                platform,
                "<",
                1.75,
                "ratio",
                label="Wider High-to-Low Range Ratio",
                description="同一复权高低价窗口比率必须严格低于本分支门槛；需配合均线排序和强度新高条件。",
            ),
            fyx603,
            fyx13,
            label="Wider Range with Ordered Averages and Closing High (FYX63)",
            description="高低价窗口比率、FYX603 严格均线排序和 FYX13 强度新高必须同时成立；是 FYX6 的替代路径。",
        ),
        label="Range and Long-Term Trend Alternatives (FYX6)",
        description="FYX61、FYX62、FYX63 三种高低价窗口比率与均线组合至少满足一项；较宽比率分支附加更多要求。",
    )
    near = Value("hhv_h_5", denominator="hhv_h_120")
    fyx7 = g(
        "fyx7",
        "AND",
        g(
            "near_prior_high",
            "OR",
            c(
                "fyx71",
                near,
                ">",
                0.85,
                "ratio",
                label="Recent High Near Longer-Window High (FYX71)",
                description="短窗口复权最高价与长窗口复权最高价之比必须严格超过本分支门槛；两窗口均含当日。",
            ),
            g(
                "fyx72",
                "AND",
                c(
                    "near_high_80",
                    near,
                    ">",
                    0.80,
                    "ratio",
                    label="Recent-to-Longer High Ratio with Additional Qualification",
                    description="相同短长窗口复权最高价比率必须严格超过本分支门槛；另需 FYX13。",
                ),
                fyx13,
                label="Recent High Ratio with High Strength and Closing High (FYX72)",
                description="较低的近期高点比率门槛须与 FYX13 强度新高同时成立；是 FYX71 的替代路径。",
            ),
            label="Alternative Recent-to-Longer High Qualification",
            description="FYX71 的直接高点比率，或 FYX72 的比率加 FYX13 组合，至少满足一项。",
        ),
        c(
            "fyx73",
            Value("adj_close", denominator="hhv_h_10"),
            ">",
            0.90,
            "ratio",
            label="Adjusted Close Near Recent Intraday High (FYX73)",
            description="当日复权收盘价除以含当日的完整近期复权最高价，必须严格超过门槛；不是收盘价最高值。",
        ),
        label="Recent High and Closing Position (FYX7)",
        description="近期高点相对长期高点的替代资格必须通过，并且 FYX73 的当前收盘位置也须通过。",
    )
    trigger = g(
        "yxfz",
        "AND",
        fyx1,
        fyx2,
        fyx3,
        fyx4,
        fyx5,
        fyx6,
        fyx7,
        label="Combined Reversal Trigger (YXFZ)",
        description=(
            "当日 FYX1 至 FYX7 必须全部成立，合成 YXFZ 触发事件；这本身尚不是最终 Signal。"
            "所有价格均为复权价格；除明确位移外，完整滚动窗口包含当前本股观测，"
            "缺失交易日不补行，窗口内缺失数值不可用。"
        ),
    )
    return monthly_reversal_signal_conditions(trigger)


def monthly_reversal_signal_conditions(trigger=None, *, require_history=True):
    """One source for the existing first-YXFZ-in-15-observations predicate."""
    children = [
        trigger
        if trigger is not None
        else boolean(
            "yxfz",
            label="Combined Reversal Trigger (YXFZ)",
            description="当日 FYX1 至 FYX7 全部成立的复合触发事件；仅历史触发不产生当日最终信号。",
        ),
        compare(
            "prior_yxfz_count",
            Value("yxfz", shift=1, sum_window=MONTHLY_REVERSAL_SIGNAL_WINDOW - 1),
            "==",
            0,
            unit="observations",
            label="No Earlier Trigger in Suppression Window",
            description=(
                f"当前观测不计入历史计数：前 {MONTHLY_REVERSAL_SIGNAL_WINDOW - 1} 个本股观测"
                "必须没有 YXFZ。等价于含当日窗口内首个 YXFZ 才能发信号，"
                "并非历史触发后持续有效的信号；按本股行位移，不按日历日或交易所缺失日补行。"
                "必须有完整计数窗口，计算时历史缺失 YXFZ 布尔值按 False 处理。"
            ),
        ),
    ]
    if require_history:
        children.append(
            boolean(
                "signal_history_sufficient",
                label="Complete Price and Trigger History",
                availability=True,
                display=Value("history_session_count"),
                threshold=MONTHLY_REVERSAL_REQUIRED_SIGNAL_ROWS,
                description=(
                    f"至少 {MONTHLY_REVERSAL_REQUIRED_SIGNAL_ROWS} 个本股观测；"
                    f"最近 {MONTHLY_REVERSAL_SIGNAL_WINDOW} 个观测（含当日）都需满足历史充分性："
                    f"至少 {MONTHLY_REVERSAL_REQUIRED_PRICE_ROWS} 行，且 MA250、LLV(复权最低价,200)、"
                    "HHV(复权最高价,120) 可用。窗口未满或其中所需数值缺失时不可用。"
                ),
            )
        )
    return group(
        "signal",
        "AND",
        *children,
        label="First Qualified Monthly Reversal Trigger",
        description=(
            "当日 YXFZ 与无先前重复触发必须同时成立；"
            + ("并且必须有完整历史。" if require_history else "")
            + "含当日抑制窗口只允许首个合格触发，不把过去触发延展为今日信号。"
        ),
    )


def calculate_yxfz(frame: pd.DataFrame) -> pd.Series:
    """Return ``FYX1 AND ... AND FYX7``, treating unavailable values as false."""

    columns = [f"fyx{index}" for index in range(1, 8)]
    missing = sorted(set(columns).difference(frame.columns))
    if missing:
        raise ValueError(f"YXFZ input is missing columns: {missing}")
    return frame.loc[:, columns].fillna(False).astype("bool").all(axis="columns")


def calculate_monthly_reversal_signal(
    yxfz: pd.Series,
    *,
    history_sufficient: pd.Series | None = None,
) -> pd.Series:
    """Return true when current YXFZ is the first true in the last 15 rows."""

    frame = pd.DataFrame({"yxfz": yxfz.fillna(False).astype("bool")})
    if history_sufficient is not None:
        frame["signal_history_sufficient"] = history_sufficient.fillna(False).astype(
            "bool"
        )
    signal = monthly_reversal_signal_conditions(
        require_history=history_sufficient is not None
    ).mask(frame)
    return signal.rename(yxfz.name)


def calculate_monthly_reversal_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Calculate the complete FYX/YXFZ/signal history for one ticker.

    Rows must contain persisted v2 OHLC, plus point-in-time ``rps50`` and
    ``rps120`` where available.  Every rolling calculation is backward-looking,
    includes the current row, and requires a complete ticker-row window.
    """

    missing = sorted(set(_PRICE_INPUT_COLUMNS).difference(frame.columns))
    if missing:
        raise ValueError(f"Monthly Reversal input is missing columns: {missing}")
    if frame.empty:
        return frame.copy()

    result = frame.copy()
    _root = monthly_reversal_conditions()
    _conditions = definitions(_root)
    result["date"] = normalize_date_values(result["date"])
    tickers = result["ticker"].dropna().astype(str).unique()
    if len(tickers) != 1:
        raise ValueError("Monthly Reversal features require exactly one ticker")
    result = result.sort_values("date", kind="mergesort", ignore_index=True)
    if bool(result["date"].duplicated().any()):
        raise ValueError("Monthly Reversal input contains duplicate ticker dates")
    for column in ("rps50", "rps120"):
        if column not in result:
            result[column] = np.nan
        result[column] = pd.to_numeric(result[column], errors="coerce").astype(
            "float64"
        )

    result = add_adjusted_ohlc(result)
    close = result["adj_close"]
    high = result["adj_high"]
    low = result["adj_low"]

    for window in (20, 120, 200, 250):
        result[f"ma{window}"] = moving_average(close, window)
    for window in (5, 10, 30, 50, 80, 120):
        result[f"hhv_h_{window}"] = highest_value(high, window)
    for window in (50, 70):
        result[f"hhv_c_{window}"] = highest_value(close, window)
    for window in (10, 20, 30, 50, 120, 200):
        result[f"llv_l_{window}"] = lowest_value(low, window)

    rps50 = result["rps50"]
    rps120 = result["rps120"]
    result["rps50_available"] = np.isfinite(rps50) & rps50.ge(0)
    result["rps120_available"] = np.isfinite(rps120) & rps120.ge(0)

    # FYX1 and the related high-RPS/new-high branch.
    result["fyx11"] = _conditions["fyx11"].mask(result)
    result["fyx12"] = _conditions["fyx12"].mask(result)
    result["fyx1"] = _conditions["fyx1"].mask(result)
    result["fyx130"] = _conditions["fyx130"].mask(result)
    result["fyx131"] = _conditions["fyx131"].mask(result)
    result["fyx13"] = _conditions["fyx13"].mask(result)

    # FYX2: rising lows / compact structure.
    result["fyx21"] = _conditions["fyx21"].mask(result)
    result["fyx22"] = _conditions["fyx22"].mask(result)
    result["fyx23"] = _conditions["fyx23"].mask(result)
    result["fyx2"] = _conditions["fyx2"].mask(result)

    # FYX3: first create each day's own NH80, then count its last ten rows.
    nh80_available = high.notna() & result["hhv_h_80"].notna()
    result["nh80"] = high.ge(result["hhv_h_80"])
    result["fyx31"] = rolling_count(result["nh80"], 10).gt(0) & rolling_count(
        nh80_available, 10
    ).eq(10)
    result["fyx32"] = _conditions["fyx32"].mask(result)
    result["fyx3"] = _conditions["fyx3"].mask(result)

    # FYX4: trend position, with a guarded positive MA200 denominator.
    result["fyx4"] = _conditions["fyx4"].mask(result)

    # FYX5: each historical comparison uses that row's own MA200.
    nn200_available = close.notna() & result["ma200"].notna()
    result["nn200"] = close.gt(result["ma200"])
    result["aa200"] = rolling_count(result["nn200"], _MA200_COUNT_WINDOW).where(
        rolling_count(nn200_available, _MA200_COUNT_WINDOW).eq(_MA200_COUNT_WINDOW)
    )
    result["fyx51"] = _conditions["fyx51"].mask(result)
    lnn200_available = low.notna() & result["ma200"].notna()
    result["lnn200"] = low.lt(result["ma200"])
    result["laa200"] = rolling_count(result["lnn200"], _MA200_COUNT_WINDOW).where(
        rolling_count(lnn200_available, _MA200_COUNT_WINDOW).eq(_MA200_COUNT_WINDOW)
    )
    result["fyx52"] = _conditions["fyx52"].mask(result)
    result["fyx5"] = _conditions["fyx5"].mask(result)

    # FYX6: long trend and platform width.
    result["fyx601"] = _conditions["fyx601"].mask(result)
    result["fyx602"] = _conditions["fyx602"].mask(result)
    result["fyx603"] = _conditions["fyx603"].mask(result)
    result["fyx61"] = _conditions["fyx61"].mask(result)
    result["fyx62"] = _conditions["fyx62"].mask(result)
    result["fyx63"] = _conditions["fyx63"].mask(result)
    result["fyx6"] = _conditions["fyx6"].mask(result)

    # FYX7: proximity to prior highs, with positive guarded denominators.
    result["fyx71"] = _conditions["fyx71"].mask(result)
    result["fyx72"] = _conditions["fyx72"].mask(result)
    result["fyx73"] = _conditions["fyx73"].mask(result)
    result["fyx7"] = _conditions["fyx7"].mask(result)

    result["yxfz"] = _conditions["yxfz"].mask(result)

    result["history_session_count"] = np.arange(1, len(result) + 1, dtype="int64")
    result["history_sufficient"] = (
        result["history_session_count"].ge(MONTHLY_REVERSAL_REQUIRED_PRICE_ROWS)
        & result["ma250"].notna()
        & result["llv_l_200"].notna()
        & result["hhv_h_120"].notna()
    )
    result["signal_history_sufficient"] = (
        result["history_sufficient"]
        .astype("int64")
        .rolling(
            window=MONTHLY_REVERSAL_SIGNAL_WINDOW,
            min_periods=MONTHLY_REVERSAL_SIGNAL_WINDOW,
        )
        .sum()
        .eq(MONTHLY_REVERSAL_SIGNAL_WINDOW)
    )
    result["signal"] = calculate_monthly_reversal_signal(
        result["yxfz"],
        history_sufficient=result["signal_history_sufficient"],
    )

    result["price_available"] = result["adjusted_ohlc_valid"]
    no_rps = ~(result["rps50_available"] | result["rps120_available"])
    result["status"] = np.select(
        [
            ~result["adjusted_ohlc_valid"],
            ~result["history_sufficient"],
            no_rps,
        ],
        ["invalid_adjusted_ohlc", "insufficient_history", "rps_unavailable"],
        default="evaluated",
    )
    for column in FYX_BOOLEAN_COLUMNS:
        result[column] = result[column].fillna(False).astype("bool")
    set_condition_tree(result, _root)
    return result


def calculate_monthly_reversal_history(
    ticker: str,
    start_date: date | str | None = None,
    end_date: date | str | None = None,
    *,
    prices_root: Path = DEFAULT_OUTPUT_ROOT,
    universe_path: Path = DEFAULT_UNIVERSE,
    rps_root: Path | None = DEFAULT_RPS_ROOT,
    rps_snapshots: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Return complete explainable strategy rows for one ticker and date range.

    The returned range is warmed with older price rows and 14 older RPS
    snapshots, so its first row can be evaluated without look-ahead or a
    truncated BARSSINCEN-style window.
    """

    universe = load_universe(universe_path)
    normalized_ticker = normalize_ticker(ticker)
    if normalized_ticker is None or normalized_ticker not in universe:
        raise MonthlyReversalTickerNotFoundError(
            f"Ticker is not in the requested Universe: {ticker!r}"
        )
    try:
        requested_start, requested_end = resolve_history_bounds(
            start_date,
            end_date,
            prices_root=prices_root,
            lookbacks=MONTHLY_REVERSAL_RPS_LOOKBACKS,
        )
    except StrategyDataError as exc:
        raise MonthlyReversalError(str(exc)) from exc
    requested_sessions = sessions_in_range(requested_start, requested_end)
    evaluation_sessions = resolve_strategy_sessions(
        requested_end,
        len(requested_sessions) + MONTHLY_REVERSAL_SIGNAL_WINDOW - 1,
    )
    price_rows, loaded_session_count = load_strategy_price_history(
        required_sessions=MONTHLY_REVERSAL_LOAD_SESSIONS,
        start_date=evaluation_sessions[0],
        end_date=requested_end,
        prices_root=prices_root,
        universe=universe,
    )
    rps_rows = load_or_calculate_rps(
        evaluation_sessions,
        lookbacks=MONTHLY_REVERSAL_RPS_LOOKBACKS,
        prices_root=prices_root,
        universe_path=universe_path,
        price_rows=price_rows,
        universe=universe,
        rps_root=rps_root,
        rps_snapshots=rps_snapshots,
        result_tickers=(normalized_ticker,),
    )
    ticker_prices = price_rows.loc[
        price_rows["ticker"].eq(normalized_ticker)
        & price_rows["date"].le(requested_end)
    ].copy()
    feature_input = merge_prices_and_rps(
        ticker_prices, rps_rows, lookbacks=MONTHLY_REVERSAL_RPS_LOOKBACKS
    )
    features = calculate_monthly_reversal_features(feature_input)
    result = features.loc[
        features["date"].ge(requested_start) & features["date"].le(requested_end)
    ].reset_index(drop=True)
    result.attrs.update(
        {
            "requested_start": requested_start,
            "requested_end": requested_end,
            "loaded_price_session_count": loaded_session_count,
            "rps_snapshot_count": len(evaluation_sessions),
        }
    )
    return result


def evaluate_monthly_reversal(
    ticker: str,
    as_of_date: date | str,
    *,
    prices_root: Path = DEFAULT_OUTPUT_ROOT,
    universe_path: Path = DEFAULT_UNIVERSE,
    rps_root: Path | None = DEFAULT_RPS_ROOT,
    rps_snapshots: pd.DataFrame | None = None,
) -> pd.Series:
    """Return one stock's full Monthly Reversal diagnosis on one session."""

    requested = coerce_session_date(
        as_of_date, lookbacks=MONTHLY_REVERSAL_RPS_LOOKBACKS
    )
    history = calculate_monthly_reversal_history(
        ticker,
        start_date=requested,
        end_date=requested,
        prices_root=prices_root,
        universe_path=universe_path,
        rps_root=rps_root,
        rps_snapshots=rps_snapshots,
    )
    matching = history.loc[history["date"].eq(requested)]
    if not matching.empty:
        return matching.iloc[0].copy()
    normalized = normalize_ticker(ticker)
    return _unavailable_explanation(normalized or str(ticker), requested)


def screen_monthly_reversal(
    as_of_date: date | str,
    *,
    signal_only: bool = True,
    prices_root: Path = DEFAULT_OUTPUT_ROOT,
    universe_path: Path = DEFAULT_UNIVERSE,
    rps_root: Path | None = DEFAULT_RPS_ROOT,
    rps_snapshots: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Screen the complete Universe, using current FYX1 as a safe prefilter."""

    requested = coerce_session_date(
        as_of_date, lookbacks=MONTHLY_REVERSAL_RPS_LOOKBACKS
    )
    universe = load_universe(universe_path)
    evaluation_sessions = resolve_strategy_sessions(
        requested,
        MONTHLY_REVERSAL_SIGNAL_WINDOW,
    )
    price_rows, loaded_session_count = load_strategy_price_history(
        required_sessions=MONTHLY_REVERSAL_LOAD_SESSIONS,
        start_date=evaluation_sessions[0],
        end_date=requested,
        prices_root=prices_root,
        universe=universe,
    )
    rps_rows = load_or_calculate_rps(
        evaluation_sessions,
        lookbacks=MONTHLY_REVERSAL_RPS_LOOKBACKS,
        prices_root=prices_root,
        universe_path=universe_path,
        price_rows=price_rows,
        universe=universe,
        rps_root=rps_root,
        rps_snapshots=rps_snapshots,
    )
    current_rps = rps_rows.loc[rps_rows["date"].eq(requested)].set_index("ticker")
    fyx1_mask = current_rps["rps50"].gt(87) | current_rps["rps120"].gt(90)
    candidates = tuple(current_rps.index[fyx1_mask])

    current_rows: list[pd.Series] = []
    if candidates:
        candidate_prices = price_rows.loc[price_rows["ticker"].isin(candidates)]
        for ticker, ticker_prices in candidate_prices.groupby("ticker", sort=False):
            ticker_rps = rps_rows.loc[rps_rows["ticker"].eq(ticker)]
            feature_input = merge_prices_and_rps(
                ticker_prices, ticker_rps, lookbacks=MONTHLY_REVERSAL_RPS_LOOKBACKS
            )
            features = calculate_monthly_reversal_features(feature_input)
            current = features.loc[features["date"].eq(requested)]
            if not current.empty:
                current_rows.append(current.iloc[0])

    if current_rows:
        all_current = pd.DataFrame(current_rows)
        filter_column = "signal" if signal_only else "yxfz"
        selected = all_current.loc[all_current[filter_column]].copy()
        selected = selected.sort_values("ticker", kind="mergesort")
        result = selected.loc[:, SCREEN_COLUMNS].reset_index(drop=True)
        yxfz_count = int(all_current["yxfz"].sum())
        signal_count = int(all_current["signal"].sum())
    else:
        result = pd.DataFrame(columns=SCREEN_COLUMNS)
        yxfz_count = 0
        signal_count = 0

    result.attrs.update(
        {
            "as_of_date": requested,
            "universe_count": len(universe),
            "fyx1_candidate_count": len(candidates),
            "yxfz_count": yxfz_count,
            "signal_count": signal_count,
            "loaded_price_session_count": loaded_session_count,
            "rps_snapshot_count": len(evaluation_sessions),
            "fyx1_prefilter_used": True,
        }
    )
    return result


def _unavailable_explanation(ticker: str, requested: date) -> pd.Series:
    values: dict[str, object] = {
        "date": requested,
        "ticker": ticker,
        "rps50": INVALID_RPS,
        "rps120": INVALID_RPS,
        "price_available": False,
        "rps50_available": False,
        "rps120_available": False,
        "history_session_count": 0,
        "history_sufficient": False,
        "signal_history_sufficient": False,
        "status": "price_unavailable",
    }
    values.update({column: False for column in FYX_BOOLEAN_COLUMNS})
    return pd.Series(values)
