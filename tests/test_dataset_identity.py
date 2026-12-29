from __future__ import annotations

import json
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from momentum_screener.dataset_identity import (
    DATASET_IDENTITY_NAME,
    DatasetIdentityError,
    membership_sha256,
    ordered_universe_sha256,
    require_runtime_identity,
    require_same_generation,
    universe_identity_fields,
    validate_universe_identity,
)
from momentum_screener.prices import (
    PRICE_SCHEMA,
    BackfillIncompleteError,
    StagingError,
    build_run_key,
    load_or_create_run_state,
    run_backfill,
    validate_backfill_dataset,
)
from momentum_screener.release_storage import (
    dataset_identity_differences,
    dataset_identity_from_manifest,
    runtime_dataset_identity,
)


def test_membership_hash_normalizes_sorts_and_rejects_ambiguous_membership() -> None:
    assert membership_sha256((" msft ", "brk.b", "AAPL")) == membership_sha256(
        ("AAPL", "BRK-B", "MSFT")
    )
    assert ordered_universe_sha256(("MSFT", "AAPL")) != ordered_universe_sha256(
        ("AAPL", "MSFT")
    )
    for tickers in ((), ("AAPL", " aapl "), ("BRK.B", "BRK-B"), ("$bad",)):
        with pytest.raises(DatasetIdentityError):
            membership_sha256(tickers)


def test_legacy_order_is_verified_and_new_format_requires_generation() -> None:
    legacy = universe_identity_fields(("MSFT", "AAPL"))
    validate_universe_identity(legacy, ("MSFT", "AAPL"))
    with pytest.raises(DatasetIdentityError, match="hash"):
        validate_universe_identity(legacy, ("AAPL", "MSFT"))
    modern = universe_identity_fields(("MSFT", "AAPL"), rebuild_id="quarter-1")
    validate_universe_identity(modern, ("AAPL", "MSFT"))
    with pytest.raises(DatasetIdentityError, match="rebuild_id"):
        validate_universe_identity({**modern, "rebuild_id": None}, ("AAPL", "MSFT"))
    with pytest.raises(DatasetIdentityError, match="version"):
        validate_universe_identity(
            {**modern, "universe_hash_version": "unknown"}, ("AAPL", "MSFT")
        )


def test_sidecar_controls_generation_even_with_identical_membership(
    tmp_path: Path,
) -> None:
    universe = tmp_path / "universe.csv"
    universe.write_text("ticker\nMSFT\nAAPL\n", encoding="utf-8")
    legacy, tickers = runtime_dataset_identity(universe_path=universe)
    assert legacy.rebuild_id is None and tickers == ("MSFT", "AAPL")
    current = universe_identity_fields(tickers, rebuild_id="quarter-2")
    (tmp_path / DATASET_IDENTITY_NAME).write_text(json.dumps(current), encoding="utf-8")
    identity, _ = runtime_dataset_identity(universe_path=universe)
    assert identity.rebuild_id == "quarter-2"
    require_runtime_identity(current, universe)
    with pytest.raises(DatasetIdentityError):
        require_runtime_identity(
            universe_identity_fields(tickers, rebuild_id="quarter-1"), universe
        )
    with pytest.raises(DatasetIdentityError):
        require_same_generation(legacy.as_dict(), current)
    old = dataset_identity_from_manifest(
        {**identity.as_dict(), "rebuild_id": "quarter-1"}, context="old"
    )
    assert dataset_identity_differences(identity, old) == {
        "rebuild_id": {"expected": "quarter-2", "actual": "quarter-1"}
    }


def test_explicit_rebuild_has_fixed_target_and_isolated_resumable_batches(
    tmp_path: Path,
) -> None:
    universe = tmp_path / "universe.csv"
    universe.write_text("ticker\nAAA\n", encoding="utf-8")
    calls: list[dict[str, Any]] = []

    def download(**kwargs: Any) -> pd.DataFrame:
        calls.append(kwargs)
        return pd.DataFrame(
            {
                "Open": [10.0],
                "High": [11.0],
                "Low": [9.0],
                "Close": [10.0],
                "Adj Close": [10.0],
                "Volume": [100],
            },
            index=pd.to_datetime(["2016-01-04"]),
        )

    common: dict[str, Any] = {
        "universe_path": universe,
        "staging_root": tmp_path / "batches",
        "target_session": date(2016, 1, 4),
        "now": datetime(2016, 1, 6, tzinfo=UTC),
        "max_retries": 0,
        "pause_seconds": 0,
        "download_func": download,
    }
    first = run_backfill(output_root=tmp_path / "first", rebuild_id="first", **common)
    assert first["rebuild_id"] == "first"
    assert first["universe_hash_version"] == "membership_v2"
    assert first["requested_end_exclusive"] == "2016-01-05"
    assert calls[0]["start"] == "2016-01-01" and calls[0]["end"] == "2016-01-05"
    validate_backfill_dataset(tmp_path / "first", universe_path=universe)
    run_backfill(output_root=tmp_path / "resume", rebuild_id="first", **common)
    assert len(calls) == 1
    run_backfill(output_root=tmp_path / "next", rebuild_id="second", **common)
    assert len(calls) == 2
    assert len(list((tmp_path / "batches").glob("*/run_state.json"))) == 2


def test_resume_rejects_corrupt_order_fingerprint(tmp_path: Path) -> None:
    tickers = ("AAA", "BBB")
    key = build_run_key(tickers, date(2016, 1, 1), date(2016, 1, 6), rebuild_id="one")
    arguments: dict[str, Any] = {
        "run_key": key,
        "universe_path": tmp_path / "universe.csv",
        "universe_hash": membership_sha256(tickers),
        "tickers": tickers,
        "start_date": date(2016, 1, 1),
        "end_exclusive": date(2016, 1, 6),
        "batch_size": 2,
        "resume": True,
        "rebuild_id": "one",
    }
    state = load_or_create_run_state(tmp_path / key, **arguments)
    state["ordered_execution_sha256"] = "0" * 64
    (tmp_path / key / "run_state.json").write_text(json.dumps(state), encoding="utf-8")
    with pytest.raises(StagingError, match="ordered_execution_sha256"):
        load_or_create_run_state(tmp_path / key, **arguments)


def test_strict_rebuild_retries_no_data_when_provider_recovers(tmp_path: Path) -> None:
    universe = tmp_path / "universe.csv"
    universe.write_text("ticker\nAAA\n", encoding="utf-8")
    calls = 0
    recovered = False

    def download(**_kwargs: Any) -> pd.DataFrame:
        nonlocal calls
        calls += 1
        if not recovered:
            return pd.DataFrame()
        return pd.DataFrame(
            {
                "Open": [10.0],
                "High": [11.0],
                "Low": [9.0],
                "Close": [10.0],
                "Adj Close": [10.0],
                "Volume": [100],
            },
            index=pd.to_datetime(["2016-01-04"]),
        )

    arguments: dict[str, Any] = {
        "universe_path": universe,
        "output_root": tmp_path / "prices",
        "staging_root": tmp_path / "batches",
        "target_session": date(2016, 1, 4),
        "now": datetime(2016, 1, 6, tzinfo=UTC),
        "rebuild_id": "one",
        "download_func": download,
        "max_retries": 0,
        "pause_seconds": 0,
    }
    with pytest.raises(BackfillIncompleteError, match="no_data"):
        run_backfill(**arguments)
    assert not (tmp_path / "prices").exists()
    failed_calls = calls
    recovered = True
    manifest = run_backfill(**arguments)
    assert calls == failed_calls + 1
    assert manifest["successful_ticker_count"] == 1


@pytest.mark.parametrize("damage", ["sha256", "size_bytes", "legacy_row_count"])
def test_resume_rejects_modified_successful_batches_before_downloading(
    tmp_path: Path,
    damage: str,
) -> None:
    universe = tmp_path / "universe.csv"
    universe.write_text("ticker\nAAA\n", encoding="utf-8")

    def download(**_kwargs: Any) -> pd.DataFrame:
        return pd.DataFrame(
            {
                "Open": [10.0, 11.0],
                "High": [11.0, 12.0],
                "Low": [9.0, 10.0],
                "Close": [10.0, 11.0],
                "Adj Close": [10.0, 11.0],
                "Volume": [100, 110],
            },
            index=pd.to_datetime(["2016-01-04", "2016-01-05"]),
        )

    arguments: dict[str, Any] = {
        "universe_path": universe,
        "staging_root": tmp_path / "batches",
        "target_session": date(2016, 1, 5),
        "now": datetime(2016, 1, 7, tzinfo=UTC),
        "rebuild_id": "one",
        "max_retries": 0,
        "pause_seconds": 0,
    }
    run_backfill(output_root=tmp_path / "first", download_func=download, **arguments)
    state_path = next((tmp_path / "batches").glob("*/run_state.json"))
    state = json.loads(state_path.read_text(encoding="utf-8"))
    batch = state_path.parent / "batch_0000.parquet"
    if damage == "sha256":
        state["batches"]["0000"]["sha256"] = "0" * 64
    elif damage == "size_bytes":
        state["batches"]["0000"]["size_bytes"] += 1
    else:
        state["batches"]["0000"].pop("sha256")
        state["batches"]["0000"].pop("size_bytes")
        rows = pq.read_table(batch).to_pandas().iloc[:1]
        pq.write_table(
            pa.Table.from_pandas(rows, schema=PRICE_SCHEMA, preserve_index=False), batch
        )
    state_path.write_text(json.dumps(state), encoding="utf-8")

    def forbidden_download(**_kwargs: Any) -> pd.DataFrame:
        raise AssertionError("Damaged cache must fail before downloading")

    with pytest.raises(StagingError, match="size/hash|row count"):
        run_backfill(
            output_root=tmp_path / "second",
            download_func=forbidden_download,
            **arguments,
        )
    assert not (tmp_path / "second").exists()
