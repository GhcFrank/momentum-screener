from __future__ import annotations

import json
from datetime import date

import pandas as pd

from momentum_screener.company_metadata import (
    enrich_company_metadata,
    get_company_metadata,
    load_company_metadata,
    refresh_company_metadata,
)


def test_loader_lookup_and_left_enrichment_keep_missing_tickers(tmp_path) -> None:
    path = tmp_path / "ticker_metadata.csv"
    path.write_text(
        "ticker,sector,industry\nNVDA,Technology,Semiconductors\n",
        encoding="utf-8",
    )

    metadata = load_company_metadata(path)
    assert load_company_metadata(tmp_path / "missing.csv").empty
    lookup = get_company_metadata(["NVDA", "XYZ"], metadata)
    assert lookup["ticker"].tolist() == ["NVDA", "XYZ"]
    assert lookup.loc[0, "sector"] == "Technology"
    assert lookup.loc[0, "industry"] == "Semiconductors"
    assert lookup.loc[1, ["sector", "industry"]].isna().all()

    signals = pd.DataFrame(
        {"ticker": ["XYZ", "NVDA"], "signal": [True, True], "score": [1, 2]}
    )
    signals.attrs["selection"] = "already-complete"
    enriched = enrich_company_metadata(signals, metadata)
    assert enriched["ticker"].tolist() == ["XYZ", "NVDA"]
    assert enriched["signal"].tolist() == [True, True]
    assert enriched["score"].tolist() == [1, 2]
    assert pd.isna(enriched.loc[0, "industry"])
    assert enriched.loc[1, "industry"] == "Semiconductors"
    assert enriched.attrs["selection"] == "already-complete"


def test_refresh_fetches_missing_and_force_preserves_good_values_on_failure(
    tmp_path,
) -> None:
    universe = tmp_path / "universe.csv"
    universe.write_text("ticker\nAAPL\nNVDA\n", encoding="utf-8")
    output = tmp_path / "ticker_metadata.csv"
    output.write_text(
        "ticker,sector,industry,updated_at\n"
        "AAPL,Technology,Consumer Electronics,2026-08-01\n",
        encoding="utf-8",
    )

    requested: list[str] = []

    def missing_provider(ticker: str) -> dict[str, object]:
        requested.append(ticker)
        return {"sector": "Technology", "industry": "Semiconductors"}

    initial = refresh_company_metadata(
        universe_path=universe,
        output_path=output,
        provider=missing_provider,
        max_workers=1,
        request_interval_seconds=0,
        refreshed_on=date(2026, 9, 11),
    )
    assert initial.requested_count == 1
    assert requested == ["NVDA"]

    def force_provider(ticker: str) -> dict[str, object]:
        if ticker == "AAPL":
            raise RuntimeError("temporary Yahoo failure")
        return {"sector": "Technology", "industry": "Semiconductors"}

    result = refresh_company_metadata(
        force=True,
        universe_path=universe,
        output_path=output,
        provider=force_provider,
        max_workers=1,
        request_interval_seconds=0,
        refreshed_on=date(2026, 9, 12),
    )
    refreshed = load_company_metadata(output).set_index("ticker")

    assert result.universe_count == 2
    assert result.requested_count == 2
    assert result.request_failure_count == 1
    assert refreshed.loc["AAPL", "sector"] == "Technology"
    assert refreshed.loc["AAPL", "industry"] == "Consumer Electronics"
    assert refreshed.loc["AAPL", "updated_at"] == "2026-08-01"
    assert refreshed.loc["NVDA", "industry"] == "Semiconductors"
    assert refreshed.loc["NVDA", "updated_at"] == "2026-09-12"
    assert result.failed_tickers == ("AAPL",)
    failures = pd.read_csv(result.failure_report_path)
    assert failures["ticker"].tolist() == ["AAPL"]
    assert "temporary Yahoo failure" in failures.iloc[0]["reason"]
    assert json.loads(result.report_path.read_text())["request_failure_count"] == 1


def test_metadata_retains_retired_rows_and_partial_force_response(tmp_path) -> None:
    universe = tmp_path / "universe.csv"
    universe.write_text("ticker\nAAA\nNEW\n")
    output = tmp_path / "ticker_metadata.csv"
    output.write_text(
        "ticker,sector,industry,updated_at\n"
        "AAA,Technology,Software,2026-01-01\n"
        "OLD,Industrials,Machines,2025-01-01\n"
    )

    def provider(ticker):
        if ticker == "NEW":
            raise TimeoutError("provider unavailable")
        return {"sector": "New Sector", "industry": ""}

    result = refresh_company_metadata(
        force=True,
        universe_path=universe,
        output_path=output,
        provider=provider,
        max_workers=1,
        request_interval_seconds=0,
        refreshed_on=date(2026, 9, 12),
    )
    rows = load_company_metadata(output).set_index("ticker")
    assert rows.loc["AAA", "sector"] == "New Sector"
    assert rows.loc["AAA", "industry"] == "Software"
    assert rows.loc["OLD", "industry"] == "Machines"
    assert rows.loc["OLD", "updated_at"] == "2025-01-01"
    assert rows.loc["NEW", ["sector", "industry"]].isna().all()
    assert result.universe_count == 2
    assert result.industry_available_count == 1
    assert result.missing_industry_count == 1


def test_metadata_first_refresh_failure_is_nonblocking_and_reported(tmp_path) -> None:
    universe = tmp_path / "universe.csv"
    universe.write_text("ticker\nAAA\n")
    output = tmp_path / "ticker_metadata.csv"
    result = refresh_company_metadata(
        universe_path=universe,
        output_path=output,
        provider=lambda _: {},
        max_workers=1,
        request_interval_seconds=0,
    )
    assert result.request_failure_count == result.missing_sector_count == 1
    assert result.failed_tickers == ("AAA",)
    assert not output.exists()
    assert result.failure_report_path.is_file()
    assert result.report_path.is_file()
