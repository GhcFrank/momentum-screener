from __future__ import annotations

import json
from datetime import date
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from momentum_screener.rps_storage import (
    RpsStorageError,
    persist_rps_snapshot,
    read_rps_history,
    rps_schema,
)


def _snapshot(session: date) -> pd.DataFrame:
    values: dict[str, object] = {"ticker": ["AAA", "BBB"], "as_of_date": session}
    for horizon in (20, 50, 120, 250):
        values[f"rps{horizon}"] = [0.0, 100.0]
        values[f"return_{horizon}"] = [0.1, 0.2]
        values[f"rps{horizon}_base_date"] = date(2025, 8, 1)
    return pd.DataFrame(values)


@pytest.mark.parametrize("operation", ["read", "append"])
@pytest.mark.parametrize(
    "damage", ["valid_parquet_edit", "incorrect_declared_row_count"]
)
def test_rps_reads_and_daily_appends_reject_damaged_committed_history(
    tmp_path: Path,
    operation: str,
    damage: str,
) -> None:
    universe = tmp_path / "universe.csv"
    universe.write_text("ticker\nAAA\nBBB\n", encoding="utf-8")
    root = tmp_path / "rps"
    persist_rps_snapshot(
        _snapshot(date(2026, 8, 31)), root=root, universe_path=universe
    )
    partition = root / "daily/year=2026/rps.parquet"
    if damage == "valid_parquet_edit":
        rows = pq.read_table(partition).to_pandas()
        rows.loc[0, "return_20"] = 0.15
        pq.write_table(
            pa.Table.from_pandas(rows, schema=rps_schema(), preserve_index=False),
            partition,
        )
    else:
        path = root / "manifest.json"
        manifest = json.loads(path.read_text(encoding="utf-8"))
        manifest["partition_row_counts"]["2026"] += 1
        manifest["total_row_count"] += 1
        path.write_text(json.dumps(manifest), encoding="utf-8")
    before = {path: path.read_bytes() for path in root.rglob("*") if path.is_file()}
    with pytest.raises(RpsStorageError, match="integrity|row count"):
        if operation == "read":
            read_rps_history(root=root)
        else:
            persist_rps_snapshot(
                _snapshot(date(2026, 9, 1)), root=root, universe_path=universe
            )
    assert {
        path: path.read_bytes() for path in root.rglob("*") if path.is_file()
    } == before
