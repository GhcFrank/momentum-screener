"""Read-only, single-ticker signal diagnostics using canonical predicates.

No Streamlit, signal CSV, Universe screening, RPS calculation or network calls.
The production bool signal is deliberately separate from data availability.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Sequence
from dataclasses import dataclass, replace
from datetime import date
from enum import Enum
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd

from momentum_screener import (
    blue_diamond,
    blue_diamond_core,
    daily_watch_3,
    trend_reacceleration,
    trend_reacceleration_entry,
)
from momentum_screener.generation_context import (
    require_no_incomplete_activation,
    validate_manifest_generations,
)
from momentum_screener.historical_screening import (
    SUPPORTED_STRATEGIES,
    HistoricalStrategy,
)
from momentum_screener.local_price_data import (
    LocalFile,
    read_local_price_rows,
    require_unchanged_files,
)
from momentum_screener.market_cap_storage import (
    DEFAULT_MARKET_CAP_ROOT,
    read_market_cap,
)
from momentum_screener.prices import DEFAULT_OUTPUT_ROOT
from momentum_screener.rps_storage import DEFAULT_RPS_ROOT, read_stock_rps_history
from momentum_screener.stock_search_data import (
    load_search_coverage,
    normalize_search_ticker,
    resolve_search_session,
)
from momentum_screener.storage_manifest import ManifestError, resolve_local_asset_path
from momentum_screener.strategy_conditions import (
    Condition,
    Value,
    get_condition_tree,
    set_condition_tree,
)
from momentum_screener.strategy_data import resolve_strategy_sessions

LOGGER = logging.getLogger(__name__)


class DiagnosticStatus(str, Enum):
    PASS = "pass"
    FAIL = "fail"
    UNAVAILABLE = "unavailable"
    NOT_APPLICABLE = "not_applicable"
    ERROR = "error"


@dataclass(frozen=True)
class ConditionDiagnostic:
    condition_id: str
    label: str
    description: str
    status: DiagnosticStatus
    actual_value: object | None = None
    operator: str | None = None
    threshold: object | None = None
    unit: str | None = None
    gap: float | None = None
    reason: str | None = None
    logical_operator: str | None = None
    children: tuple[ConditionDiagnostic, ...] = ()


@dataclass(frozen=True)
class StrategyDiagnostic:
    strategy_id: str
    strategy_version: str
    ticker: str
    session: date
    signal: bool | None
    status: DiagnosticStatus
    conditions: tuple[ConditionDiagnostic, ...] = ()
    blocking_condition_ids: tuple[str, ...] = ()
    unavailable_condition_ids: tuple[str, ...] = ()
    reason: str | None = None


@dataclass(frozen=True)
class SourceIdentity:
    source: str
    root: str
    # None fingerprints a missing referenced file, including absent manifests.
    files: tuple[tuple[str, LocalFile | None], ...]
    error: str | None = None


@dataclass(frozen=True)
class DiagnosticIdentity:
    ticker: str
    session: date
    start: date
    strategies: tuple[tuple[str, str, str, str], ...]
    sources: tuple[SourceIdentity, ...]


@dataclass(frozen=True)
class DataIssue:
    source: str
    status: DiagnosticStatus
    reason: str


@dataclass(frozen=True)
class StockSignalDiagnostics:
    ticker: str
    requested_date: date
    session: date
    strategies: tuple[StrategyDiagnostic, ...]
    identity: DiagnosticIdentity | None
    data_issues: tuple[DataIssue, ...] = ()
    semantics: str = "Current strategy definitions applied to historical local data."


def aggregate_status(op: str, statuses: Sequence[DiagnosticStatus]) -> DiagnosticStatus:
    """Three-valued AND/OR; N/A explicitly does not participate."""
    states = [s for s in statuses if s != DiagnosticStatus.NOT_APPLICABLE]
    if not states:
        return DiagnosticStatus.NOT_APPLICABLE
    decisive = DiagnosticStatus.FAIL if op == "AND" else DiagnosticStatus.PASS
    if decisive in states:
        return decisive
    if DiagnosticStatus.ERROR in states:
        return DiagnosticStatus.ERROR
    if DiagnosticStatus.UNAVAILABLE in states:
        return DiagnosticStatus.UNAVAILABLE
    return DiagnosticStatus.PASS if op == "AND" else DiagnosticStatus.FAIL


def walk_conditions(condition: ConditionDiagnostic):
    yield condition
    for child in condition.children:
        yield from walk_conditions(child)


def blocking_ids(condition: ConditionDiagnostic) -> tuple[str, ...]:
    """Only failing paths required by the root; passing OR siblings are ignored."""
    if condition.status != DiagnosticStatus.FAIL:
        return ()
    if not condition.children:
        return (condition.condition_id,)
    return tuple(
        dict.fromkeys(
            key for child in condition.children for key in blocking_ids(child)
        )
    )


def _scalar(value: object) -> object | None:
    if pd.isna(value):
        return None
    return value.item() if isinstance(value, np.generic) else value


def _available(value: object, reference: Value) -> bool:
    if pd.isna(value):
        return False
    if reference.count and reference.valid_count:
        return value == reference.count
    if reference.column.startswith("rps") and reference.column != "rps_sum":
        return bool(np.isfinite(value) and 0 <= value <= 100)
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (float, int, np.number)):
        return bool(np.isfinite(value))
    return True


class _ConditionEvaluator:
    """Memoize column transforms and shared subtrees within one feature frame."""

    def __init__(self, frame: pd.DataFrame):
        self.root = get_condition_tree(frame)
        self.frame = frame.copy(deep=False)
        # Pandas propagates attrs into intermediate Series. Keep the immutable
        # tree outside those numerical operations to avoid repeated deep copies.
        self.frame.attrs = {}
        self.values: dict[Value, pd.Series] = {}
        self.masks: dict[Condition, pd.Series] = {}
        self.results: dict[tuple[Condition, int], ConditionDiagnostic] = {}

    def value(self, reference: Value, position: int) -> object:
        if reference not in self.values:
            self.values[reference] = reference.series(self.frame)
        return self.values[reference].iloc[position]

    def evaluate(self, condition: Condition, position: int) -> ConditionDiagnostic:
        key = (condition, position)
        if key not in self.results:
            self.results[key] = self._evaluate(condition, position)
        return self.results[key]

    def _evaluate(self, condition: Condition, position: int) -> ConditionDiagnostic:
        result = ConditionDiagnostic(
            condition.condition_id,
            condition.label,
            condition.description,
            DiagnosticStatus.UNAVAILABLE,
            operator=condition.operator,
            unit=condition.unit,
            logical_operator=condition.logical_operator,
        )
        if condition.children:
            children = tuple(self.evaluate(c, position) for c in condition.children)
            status = aggregate_status(
                condition.logical_operator, [c.status for c in children]
            )
            unresolved = [
                f"{c.label}: {c.status.value.upper()}"
                for c in children
                if c.status != DiagnosticStatus.PASS
            ]
            return replace(
                result,
                children=children,
                status=status,
                actual_value=status == DiagnosticStatus.PASS
                if status in (DiagnosticStatus.PASS, DiagnosticStatus.FAIL)
                else None,
                threshold=True,
                reason=(
                    f"{condition.logical_operator} 组合尚未满足："
                    + "；".join(unresolved)
                )
                if status
                in (
                    DiagnosticStatus.FAIL,
                    DiagnosticStatus.UNAVAILABLE,
                    DiagnosticStatus.ERROR,
                )
                else None,
            )
        assert condition.value is not None
        actual = self.value(condition.value, position)
        threshold = (
            self.value(condition.threshold, position)
            if isinstance(condition.threshold, Value)
            else condition.threshold
        )
        result = replace(
            result, actual_value=_scalar(actual), threshold=_scalar(threshold)
        )
        if condition.display_value:
            result = replace(
                result,
                actual_value=_scalar(self.value(condition.display_value, position)),
                operator=">="
                if condition.display_threshold is not None
                else result.operator,
                threshold=condition.display_threshold
                if condition.display_threshold is not None
                else result.threshold,
                unit="observations"
                if condition.display_threshold is not None
                else result.unit,
            )
        references = (condition.value, *condition.available)
        missing = [
            r.column for r in references if not _available(self.value(r, position), r)
        ]
        if isinstance(condition.threshold, Value) and not _available(
            threshold, condition.threshold
        ):
            missing.append(condition.threshold.column)
        # A boolean condition's False is an ordinary failure unless it is an
        # explicit availability guard. Dependencies that are bool are guards.
        if isinstance(actual, (bool, np.bool_)) and not condition.unavailable_on_false:
            missing = [r for r in missing if r != condition.value.column]
        if condition.condition_id == "previous_setup_not_satisfied" and position > 0:
            setup = self.root.children[0]
            previous = self.evaluate(setup, position - 1)
            result = replace(
                result,
                description=(
                    condition.description
                    + f" Previous observation: {self.frame.iloc[position - 1]['date']}."
                ),
            )
            if previous.status in (
                DiagnosticStatus.UNAVAILABLE,
                DiagnosticStatus.ERROR,
            ):
                return replace(result, reason="Previous setup is indeterminate.")
            missing = []
        if condition.condition_id == "prior_yxfz_count" and position >= 1:
            trigger = self.root.children[0]
            count = condition.value.sum_window
            previous = [
                self.evaluate(trigger, p)
                for p in range(max(0, position - count), position)
            ]
            # A known prior trigger definitively fails suppression, regardless
            # of other missing historical RPS. Otherwise those gaps matter.
            if not any(p.status == DiagnosticStatus.PASS for p in previous) and any(
                p.status in (DiagnosticStatus.UNAVAILABLE, DiagnosticStatus.ERROR)
                for p in previous
            ):
                missing.append("historical YXFZ inputs")
        if missing:
            return replace(
                result, reason="Unavailable: " + ", ".join(dict.fromkeys(missing))
            )
        if condition not in self.masks:
            self.masks[condition] = condition.mask(self.frame)
        passed = bool(self.masks[condition].iloc[position])
        if condition.unavailable_on_false and not passed:
            result = replace(
                result, reason=condition.description or "Required data unavailable."
            )
        else:
            result = replace(
                result,
                status=DiagnosticStatus.PASS if passed else DiagnosticStatus.FAIL,
            )
            if not passed and isinstance(actual, (bool, np.bool_)):
                result = replace(
                    result,
                    reason=f"规范布尔结果为 {bool(actual)}，要求为 {threshold}；完整历史模式见 Description。",
                )
                if condition.condition_id == "previous_setup_not_satisfied":
                    result = replace(
                        result,
                        reason="上一股票观测已满足基础 setup；当前属于持续 setup，并非新一段首次触发。",
                    )
        if (
            condition.operator in (">", ">=", "<", "<=", "==")
            and all(
                isinstance(v, (int, float, np.number))
                and not isinstance(v, (bool, np.bool_))
                for v in (actual, threshold)
            )
            and result.status != DiagnosticStatus.UNAVAILABLE
        ):
            gap = float(actual) - float(threshold)
            if condition.unit == "ratio":
                gap *= 100
            direction = "above" if gap > 0 else "below" if gap < 0 else "at"
            unit = (
                "percentage points"
                if condition.unit == "ratio"
                else condition.unit or "units"
            )
            reason = f"{abs(gap):g} {unit} {direction} threshold."
            if not passed and actual == threshold and condition.operator in (">", "<"):
                reason += " Equality is insufficient for this strict comparison."
            result = replace(result, gap=gap, reason=reason)
        return result


def diagnose_conditions(frame: pd.DataFrame, position: int = -1) -> ConditionDiagnostic:
    """Explain a canonical feature frame without recomputing technical features."""
    return _ConditionEvaluator(frame).evaluate(
        get_condition_tree(frame), position % len(frame)
    )


def _selected(strategy_ids: Sequence[str] | None) -> tuple[HistoricalStrategy, ...]:
    ids = (
        tuple(SUPPORTED_STRATEGIES)
        if strategy_ids is None
        else tuple(dict.fromkeys(strategy_ids))
    )
    if not ids or any(key not in SUPPORTED_STRATEGIES for key in ids):
        raise ValueError("Select registered historical strategies.")
    return tuple(SUPPORTED_STRATEGIES[key] for key in ids)


def _source_identity(source: str, root: Path, start: date, end: date) -> SourceIdentity:
    manifest = root / "manifest.json"
    paths = [manifest]
    identities = []
    error = None
    try:
        payload = json.loads(manifest.read_text())
        if not isinstance(payload, dict) or not isinstance(payload.get("assets"), dict):
            raise TypeError("Local manifest assets must be a mapping.")
        paths += [
            resolve_local_asset_path(root, asset["local_path"])
            for year, asset in sorted(payload["assets"].items())
            if year.isdigit() and start.year <= int(year) <= end.year
        ]
    except (OSError, ValueError, KeyError, TypeError, ManifestError) as exc:
        error = f"{type(exc).__name__}: {exc}"
    for path in paths:
        try:
            identity = LocalFile.inspect(path)
        except (OSError, ValueError) as exc:
            identity = None
            if not isinstance(exc, FileNotFoundError):
                error = f"{type(exc).__name__}: {exc}"
        identities.append((str(path.resolve()), identity))
    return SourceIdentity(source, str(root.resolve()), tuple(identities), error)


def diagnostic_identity(
    ticker: str,
    session: date,
    *,
    strategy_ids: Sequence[str] | None = None,
    prices_root: Path = DEFAULT_OUTPUT_ROOT,
    rps_root: Path = DEFAULT_RPS_ROOT,
    market_cap_root: Path = DEFAULT_MARKET_CAP_ROOT,
) -> DiagnosticIdentity:
    """Cheap manifest/partition restat identity; never reads price/RPS frames."""
    strategies = _selected(strategy_ids)
    require_no_incomplete_activation(prices_root.parent.parent)
    count = max(
        max(s.load_sessions, s.required_price_rows + s.prior_rps_rows)
        for s in strategies
    )
    first = resolve_strategy_sessions(session, count)[0]
    # Match existing strategy loader semantics: retain the complete first year
    # to accommodate sparse ticker observations without filling exchange gaps.
    start = date(first.year, 1, 1)
    return DiagnosticIdentity(
        normalize_search_ticker(ticker),
        session,
        start,
        tuple(
            (
                s.strategy_id,
                s.version,
                json.dumps(dict(s.config), sort_keys=True),
                repr(s.calculate_features),
            )
            for s in strategies
        ),
        tuple(
            _source_identity(name, Path(root), a, session)
            for name, root, a in (
                ("prices", prices_root, start),
                ("rps", rps_root, start),
                ("market_cap", market_cap_root, session),
            )
        ),
    )


def _shared_features(
    strategy: HistoricalStrategy, frame: pd.DataFrame, cache: dict
) -> pd.DataFrame:
    """Share only recognized canonical families with identical configurations."""
    function = strategy.calculate_features
    if isinstance(function, partial) and (
        function.args or set(function.keywords).difference({"config"})
    ):
        # Preserve arbitrary configured callable semantics; only the standard
        # config-only family adapters participate in feature reuse.
        if function not in cache:
            cache[function] = function(frame)
        return cache[function]
    plain = function.func if isinstance(function, partial) else function
    families = (
        (
            (
                blue_diamond.calculate_blue_diamond_features,
                blue_diamond_core.calculate_blue_diamond_core_features,
            ),
            blue_diamond.calculate_blue_diamond_features,
            blue_diamond.BlueDiamondConfig,
        ),
        (
            (
                daily_watch_3.calculate_daily_watch_3_features,
                daily_watch_3.calculate_daily_watch_3_core_features,
            ),
            daily_watch_3.calculate_daily_watch_3_features,
            daily_watch_3.DailyWatch3Config,
        ),
        (
            (
                trend_reacceleration.calculate_trend_reacceleration_features,
                trend_reacceleration_entry.calculate_trend_reacceleration_entry_features,
            ),
            trend_reacceleration.calculate_trend_reacceleration_features,
            trend_reacceleration.TrendReaccelerationConfig,
        ),
    )
    for functions, calculate, config_type in families:
        if plain not in functions:
            continue
        config_values = dict(strategy.config)
        if isinstance(function, partial):
            # An explicit configured callable remains authoritative.
            from dataclasses import asdict

            if "config" in function.keywords:
                config_values = asdict(function.keywords["config"])
        key = (calculate, json.dumps(config_values, sort_keys=True))
        if key not in cache:
            cache[key] = calculate(frame, config=config_type(**config_values))
        features = cache[key]
        if (
            plain
            == trend_reacceleration_entry.calculate_trend_reacceleration_entry_features
        ):
            return trend_reacceleration_entry.select_trend_reacceleration_entry(
                features
            )
        if plain in (
            blue_diamond_core.calculate_blue_diamond_core_features,
            daily_watch_3.calculate_daily_watch_3_core_features,
        ):
            features = features.copy()
            features["signal"] = features["core_signal"]
            features["setup"] = features["core_signal"]
            set_condition_tree(features, get_condition_tree(features).children[0])
        return features
    key = (function, json.dumps(dict(strategy.config), sort_keys=True))
    if key not in cache:
        cache[key] = function(frame)
    return cache[key]


def evaluate_stock_signals(
    ticker: str,
    session: date,
    *,
    strategy_ids: Sequence[str] | None = None,
    prices_root: Path = DEFAULT_OUTPUT_ROOT,
    rps_root: Path = DEFAULT_RPS_ROOT,
    market_cap_root: Path = DEFAULT_MARKET_CAP_ROOT,
) -> StockSignalDiagnostics:
    """Evaluate registry strategies against exact-date persisted local history."""
    ticker = normalize_search_ticker(ticker)
    strategies = _selected(strategy_ids)
    requested = session
    issues: list[DataIssue] = []

    def failed(status: DiagnosticStatus, reason: str, identity=None):
        return StockSignalDiagnostics(
            ticker,
            requested,
            session,
            tuple(
                StrategyDiagnostic(
                    s.strategy_id,
                    s.version,
                    ticker,
                    session,
                    None,
                    status,
                    reason=reason,
                )
                for s in strategies
            ),
            identity,
            tuple(issues),
        )

    try:
        coverage_source = LocalFile.inspect(prices_root / "manifest.json")
        coverage = load_search_coverage(coverage_source)
        session = resolve_search_session(requested, coverage)
    except (OSError, ValueError) as exc:
        issues.append(DataIssue("prices", DiagnosticStatus.UNAVAILABLE, str(exc)))
        return failed(DiagnosticStatus.UNAVAILABLE, str(exc))
    except Exception as exc:
        LOGGER.exception("Shared diagnostic coverage loading failed")
        issues.append(DataIssue("prices", DiagnosticStatus.ERROR, str(exc)))
        return failed(DiagnosticStatus.ERROR, str(exc))
    identity = diagnostic_identity(
        ticker,
        session,
        strategy_ids=strategy_ids,
        prices_root=prices_root,
        rps_root=rps_root,
        market_cap_root=market_cap_root,
    )
    if identity.sources[0].files[0][1] != coverage_source:
        return failed(
            DiagnosticStatus.ERROR,
            "Price manifest changed while resolving the session; evaluate again.",
        )
    try:
        if any(f is None for _, f in identity.sources[0].files):
            raise FileNotFoundError("A referenced local price partition is missing.")
        files = tuple(f for _, f in identity.sources[0].files if f is not None)
        require_unchanged_files(files)
        prices = read_local_price_rows(
            (ticker,),
            identity.start,
            session,
            tuple(f for f in files if Path(f.path).suffix == ".parquet"),
            columns=("open", "high", "low", "close", "adj_close", "volume"),
        )
        if prices.empty or not prices["date"].eq(session).any():
            return failed(
                DiagnosticStatus.UNAVAILABLE,
                "Missing exact-session ticker price; no earlier observation substituted.",
                identity,
            )
    except FileNotFoundError as exc:
        issues.append(DataIssue("prices", DiagnosticStatus.UNAVAILABLE, str(exc)))
        return failed(DiagnosticStatus.UNAVAILABLE, str(exc), identity)
    except Exception as exc:
        LOGGER.exception("Shared diagnostic price loading failed")
        issues.append(DataIssue("prices", DiagnosticStatus.ERROR, str(exc)))
        return failed(
            DiagnosticStatus.ERROR, f"Shared price loading failed: {exc}", identity
        )
    for source, read in (
        (
            "rps",
            lambda: read_stock_rps_history(
                ticker, start_date=identity.start, end_date=session, root=rps_root
            ),
        ),
        (
            "market_cap",
            lambda: read_market_cap(
                tickers=(ticker,),
                start_date=session,
                end_date=session,
                root=market_cap_root,
            ),
        ),
    ):
        try:
            source_identity = next(s for s in identity.sources if s.source == source)
            if any(f is None for _, f in source_identity.files):
                issues.append(
                    DataIssue(
                        source,
                        DiagnosticStatus.UNAVAILABLE,
                        "Local manifest or referenced partition missing.",
                    )
                )
                continue
            if source == "rps":
                validate_manifest_generations(prices_root, rps_root)
            rows = read()
            if rows.empty:
                issues.append(
                    DataIssue(
                        source,
                        DiagnosticStatus.UNAVAILABLE,
                        "No exact local observations in the requested range.",
                    )
                )
            if not rows.empty:
                # Retain only this ticker's exact keys even if a future reader
                # implementation broadens its returned range.
                rows = rows.loc[rows["ticker"].eq(ticker) & rows["date"].le(session)]
                columns = [
                    c
                    for c in rows
                    if c in ("date", "ticker", "market_cap")
                    or (c.startswith("rps") and c[3:].isdigit())
                ]
                prices = prices.merge(
                    rows[columns],
                    on=["date", "ticker"],
                    how="left",
                    validate="one_to_one",
                )
        except Exception as exc:
            LOGGER.exception("Shared diagnostic %s loading failed", source)
            issues.append(DataIssue(source, DiagnosticStatus.ERROR, str(exc)))
    results = []
    cache: dict = {}
    for strategy in strategies:
        try:
            features = _shared_features(strategy, prices, cache)
            row = features.loc[features["date"].eq(session)].iloc[-1]
            signal = bool(row["signal"])
            if "signal_condition" not in features.attrs:
                results.append(
                    StrategyDiagnostic(
                        strategy.strategy_id,
                        strategy.version,
                        ticker,
                        session,
                        signal,
                        DiagnosticStatus.NOT_APPLICABLE,
                        reason="Diagnostics not implemented",
                    )
                )
                continue
            root = diagnose_conditions(features, features.index.get_loc(row.name))
            conditions = [root]
            if "core_signal" in features and not strategy.requires_market_cap:
                turnover = (
                    "turnover"
                    if "turnover" in features
                    else "turnover_market_cap_proxy"
                )
                conditions.append(
                    ConditionDiagnostic(
                        "turnover_information",
                        "Turnover (informational)",
                        "Core 不应用换手资格过滤，缺少 Market Cap 不阻止 Core 通过；此值只供研究展示。"
                        "公式：原始收盘价 × 原始成交量 / 同日精确匹配的市值；这是市值代理比率，不是流通股换手率。",
                        DiagnosticStatus.NOT_APPLICABLE,
                        actual_value=_scalar(row[turnover]),
                        unit="ratio",
                    )
                )
            if strategy.strategy_id == "trend_reacceleration_entry":
                position = features.index.get_loc(row.name)
                previous = features.iloc[position - 1]["date"] if position else None
                official = resolve_strategy_sessions(session, 2)[0]
                conditions.append(
                    ConditionDiagnostic(
                        "previous_observation",
                        "Previous ticker observation",
                        "Entry 使用完整预热历史中、该 ticker 按日期排序后的前一条观测（REF(date, 1)），"
                        "不是强制使用前一交易所交易日。无前一行时不可用；有日期缺口时说明与前一 XNYS session 的差别，"
                        "不填补缺失交易日，也不改变 setup 的 shift 规则。",
                        DiagnosticStatus.PASS
                        if previous
                        else DiagnosticStatus.UNAVAILABLE,
                        actual_value=previous,
                        reason=f"Previous exchange session: {official}; skipped exchange sessions: {previous is not None and previous != official}.",
                    )
                )
            if strategy.strategy_id == "monthly_reversal":
                triggers = features.loc[
                    features["date"].le(session) & features["yxfz"], "date"
                ]
                last = triggers.iloc[-1] if not triggers.empty else None
                age = (
                    len(features.loc[features["date"].gt(last)])
                    if last is not None
                    else None
                )
                conditions.append(
                    ConditionDiagnostic(
                        "trigger_history",
                        "Reversal Trigger Dates and Observation Age (YXFZ)",
                        "统计已加载且不晚于选定 session 的 YXFZ=True 观测；最近触发日期是最后一条这类观测的日期。"
                        "触发年龄 = COUNT(date > 最近触发日期)，仅计算该 ticker 已有的后续观测，当日触发年龄为 0，"
                        "不按日历天数计龄，不补缺失观测。这是信息项，不另行判断资格；最终 signal 要求当前 YXFZ，"
                        "并通过规范条件树中的历史重复触发抑制窗口，旧触发不会持续作为有效信号。",
                        DiagnosticStatus.NOT_APPLICABLE,
                        actual_value=last,
                        reason=f"Latest trigger: {last}; age: {age} ticker observations. Prior trigger dates in loaded history: {tuple(triggers)}.",
                    )
                )
            unavailable = tuple(
                dict.fromkeys(
                    c.condition_id
                    for c in walk_conditions(root)
                    if not c.children
                    and c.status
                    in (DiagnosticStatus.UNAVAILABLE, DiagnosticStatus.ERROR)
                )
            )
            results.append(
                StrategyDiagnostic(
                    strategy.strategy_id,
                    strategy.version,
                    ticker,
                    session,
                    signal,
                    root.status,
                    tuple(conditions),
                    blocking_ids(root),
                    unavailable,
                )
            )
        except Exception as exc:
            LOGGER.exception("Signal diagnostics failed for %s", strategy.strategy_id)
            results.append(
                StrategyDiagnostic(
                    strategy.strategy_id,
                    strategy.version,
                    ticker,
                    session,
                    None,
                    DiagnosticStatus.ERROR,
                    reason=f"{type(exc).__name__}: {exc}",
                )
            )
    # Never retain a result assembled across source replacements.
    if (
        diagnostic_identity(
            ticker,
            session,
            strategy_ids=strategy_ids,
            prices_root=prices_root,
            rps_root=rps_root,
            market_cap_root=market_cap_root,
        )
        != identity
    ):
        return failed(
            DiagnosticStatus.ERROR,
            "Local datasets changed during evaluation; evaluate again.",
        )
    return StockSignalDiagnostics(
        ticker, requested, session, tuple(results), identity, tuple(issues)
    )
