"""Canonical predicate descriptions shared by screening and research.

Masks retain pandas' existing two-valued screening behavior. Missing-data
interpretation belongs to the diagnostics consumer, never to production masks.
Only immutable column references and definitions are retained in frame attrs.
"""

from __future__ import annotations

import json
import operator
from dataclasses import asdict, dataclass
from functools import reduce

import pandas as pd

from momentum_screener.technical_features import rolling_count, safe_ratio


@dataclass(frozen=True)
class Value:
    column: str
    shift: int = 0
    denominator: str | None = None
    count: int = 0
    valid_count: bool = False
    sum_window: int = 0
    fill_value: bool | None = None

    def series(self, frame: pd.DataFrame) -> pd.Series:
        values = frame[self.column]
        if self.column.startswith("rps") and self.column[3:].isdigit():
            values = pd.to_numeric(values, errors="coerce")
        if self.denominator:
            values = safe_ratio(values, frame[self.denominator])
        if self.shift:
            values = values.shift(self.shift, fill_value=self.fill_value)
        if self.count:
            values = rolling_count(
                values.notna() if self.valid_count else values, self.count
            )
        if self.sum_window:
            values = (
                pd.to_numeric(values)
                .rolling(self.sum_window, min_periods=self.sum_window)
                .sum()
            )
        return values


@dataclass(frozen=True)
class Condition:
    condition_id: str
    label: str
    value: Value | None = None
    operator: str | None = None
    threshold: float | bool | str | Value | None = None
    unit: str | None = None
    children: tuple[Condition, ...] = ()
    logical_operator: str | None = None
    description: str = ""
    # Diagnostics-only prerequisites. False availability does not change masks.
    available: tuple[Value, ...] = ()
    unavailable_on_false: bool = False
    display_value: Value | None = None
    display_threshold: float | None = None

    def mask(self, frame: pd.DataFrame) -> pd.Series:
        if self.children:
            combine = operator.and_ if self.logical_operator == "AND" else operator.or_
            return reduce(combine, (child.mask(frame) for child in self.children))
        assert self.value is not None
        values = self.value.series(frame)
        threshold = (
            self.threshold.series(frame)
            if isinstance(self.threshold, Value)
            else self.threshold
        )
        if self.operator == "RPS available":
            return pd.to_numeric(values, errors="coerce").between(0, 100)
        operations = {
            ">": operator.gt,
            ">=": operator.ge,
            "<": operator.lt,
            "<=": operator.le,
            "==": operator.eq,
        }
        return operations[self.operator](values, threshold).fillna(False).astype(bool)


def value_expression(value: Value) -> str:
    """Describe the existing column transform without evaluating another formula."""
    expression = value.column
    if value.denominator:
        expression = f"safe_ratio({expression}, {value.denominator})"
    if value.shift:
        expression = f"REF({expression}, {value.shift})"
    if value.count:
        if value.valid_count:
            expression = f"NOT_NULL({expression})"
        expression = f"COUNT({expression}, {value.count})"
    if value.sum_window:
        expression = f"SUM({expression}, {value.sum_window})"
    return expression


def _operand_text(value: float | bool | str | Value | None, unit: str | None) -> str:
    if isinstance(value, Value):
        return value_expression(value)
    if isinstance(value, bool):
        return str(value)
    if isinstance(value, (int, float)):
        return f"{value:g} ({value * 100:g}%)" if unit == "ratio" else f"{value:g}"
    return str(value)


def _description(*parts: str) -> str:
    return " ".join(part.strip().rstrip("。.") + "。" for part in parts if part.strip())


def compare(
    condition_id: str,
    column: str | Value,
    op: str,
    threshold: float | bool | Value,
    *,
    label: str | None = None,
    unit: str | None = None,
    available: tuple[Value, ...] = (),
    description: str = "",
) -> Condition:
    reference = Value(column) if isinstance(column, str) else column
    expression = f"{value_expression(reference)} {op} {_operand_text(threshold, unit)}"
    comparison = {
        ">": "严格大于，等于阈值不通过",
        "<": "严格小于，等于阈值不通过",
        ">=": "大于或等于，允许相等",
        "<=": "小于或等于，允许相等",
        "==": "必须相等",
    }[op]
    units = {
        "ratio": "比率显示为百分比，差距用百分点",
        "RPS points": "RPS 分数点，不是收益率百分比",
        "observations": "单位为该 ticker 的历史观测数",
        "price": "单位为价格，价格口径见上述字段说明",
    }
    return Condition(
        condition_id,
        label or condition_id.replace("_", " "),
        reference,
        op,
        threshold,
        unit,
        description=_description(
            description or "比较当前观测的指标值与指定阈值或参照指标",
            f"公式：{expression}",
            comparison,
            units.get(unit, ""),
        ),
        available=available,
    )


def boolean(
    column: str,
    *,
    label: str | None = None,
    available: tuple[Value, ...] = (),
    availability: bool = False,
    description: str = "",
    display: Value | None = None,
    threshold: float | None = None,
) -> Condition:
    return Condition(
        column,
        label or column.replace("_", " "),
        Value(column),
        "==",
        True,
        children=(),
        description=_description(
            description or "要求当前观测满足该规范布尔条件",
            f"规范结果要求：{column} == True",
            (
                f"数量要求：{value_expression(display)} >= {_operand_text(threshold, 'observations')}；完整模式和有效性仍以规范布尔结果为准"
                if display is not None and threshold is not None
                else ""
            ),
        ),
        available=available,
        unavailable_on_false=availability,
        display_value=display,
        display_threshold=threshold,
    )


def group(
    condition_id: str,
    op: str,
    *children: Condition,
    label: str | None = None,
    description: str = "",
) -> Condition:
    return Condition(
        condition_id,
        label or condition_id.replace("_", " "),
        children=tuple(children),
        logical_operator=op,
        description=_description(
            description or "按下列子条件判断这一组合要求",
            "AND：所有参与子条件都必须满足"
            if op == "AND"
            else "OR：满足任一可用备选分支即可，其他共同前提仍由父组约束",
            f"公式：({f' {op} '.join(c.condition_id for c in children)}) == True",
        ),
    )


def rps_available(column: str) -> Condition:
    return Condition(
        f"{column}_available",
        f"{column.upper()} availability",
        Value(column),
        "RPS available",
        "0..100",
        "RPS points",
        unavailable_on_false=True,
        description=(
            f"读取选定交易日持久化的 {column.upper()}（{column[3:]} 交易日区间的相对强度排名）；"
            "有效范围为 0..100 分，-1 或缺失表示不可用，不以其他日期或零分填补。"
            f"公式：0 <= {column} <= 100；该条件检查数据可用性，不代表达到选股分数阈值。"
        ),
    )


def definitions(root: Condition) -> dict[str, Condition]:
    result = {root.condition_id: root}
    for child in root.children:
        result.update(definitions(child))
    return result


def set_condition_tree(frame: pd.DataFrame, root: Condition) -> None:
    """Use a JSON-safe, cheap-to-copy attr for pandas/Arrow interoperability."""
    frame.attrs["signal_condition"] = json.dumps(asdict(root), default=float)


def get_condition_tree(frame: pd.DataFrame) -> Condition:
    stored = frame.attrs["signal_condition"]
    if isinstance(stored, Condition):
        return stored

    def decode(value: dict) -> Condition:
        value = dict(value)
        for field in ("value", "display_value"):
            if value[field] is not None:
                value[field] = Value(**value[field])
        if isinstance(value["threshold"], dict):
            value["threshold"] = Value(**value["threshold"])
        value["available"] = tuple(Value(**r) for r in value["available"])
        value["children"] = tuple(decode(c) for c in value["children"])
        return Condition(**value)

    return decode(json.loads(stored))
