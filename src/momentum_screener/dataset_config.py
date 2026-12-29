"""Stable identity configuration for the authoritative daily-price dataset."""

from datetime import date

DATASET_SCHEMA_VERSION = "daily_prices_v2"
DEFAULT_BACKFILL_START = date(2016, 1, 1)
DISCOVERY_TARGET_SIZE = 2000
# Optional caller override; the active Universe is not capped by discovery size.
EXPECTED_UNIVERSE_SIZE: int | None = None
DEFAULT_RELEASE_TAG = "marketData"
DATASET_IDENTITY_FIELDS = (
    "schema_version",
    "universe_sha256",
    "requested_start",
    "universe_ticker_count",
    "universe_hash_version",
    "rebuild_id",
)
