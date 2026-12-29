"""Content-verified full replacement, interruption recovery, and daily gates."""

from __future__ import annotations

import copy
import hashlib
import json
from datetime import date

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from momentum_screener import rebuild_publication as publication
from momentum_screener.dataset_identity import (
    DatasetIdentityError,
    universe_identity_fields,
)
from momentum_screener.release_storage import ReleaseStorageError
from momentum_screener.rps_storage import RPS_SCHEMA
from momentum_screener.storage_manifest import (
    PRICE_SCHEMA,
    build_asset_record,
    write_json_atomically,
)


class MemoryGitHub:
    token = "test-token"
    api_base = "https://api.test"

    def __init__(self):
        self.releases = {
            tag: {"assets": [], "upload_url": f"https://upload.test/{tag}"}
            for tag, _ in publication.DATASETS.values()
        }
        self.contents = {tag: {} for tag in self.releases}
        self.writes = []
        self.downloads = []
        self.workflow_state = "disabled_manually"
        self.active = False
        self.failure_name = None
        self.next_id = 1

    def put(self, tag, name, payload):
        self.contents[tag][name] = payload
        self.releases[tag]["assets"] = [
            asset for asset in self.releases[tag]["assets"] if asset["name"] != name
        ]
        self.releases[tag]["assets"].append(
            {
                "id": self.next_id,
                "name": name,
                "size": len(payload),
                "url": f"https://download.test/{tag}/{name}",
            }
        )
        self.next_id += 1

    def request_json(self, method, url, **kwargs):
        assert method == "GET", "Tests must never mutate Actions or create Releases"
        if "/actions/workflows/" in url:
            if "/runs?" in url:
                return {
                    "workflow_runs": [{"status": "in_progress"}] if self.active else []
                }
            return {"state": self.workflow_state}
        return copy.deepcopy(self.releases[url.rsplit("/", 1)[-1]])

    def download_to(self, asset, destination):
        tag = asset["url"].split("/")[-2]
        payload = self.contents[tag][asset["name"]]
        destination.parent.mkdir(parents=True, exist_ok=True)
        with destination.open("xb") as output:
            output.write(payload)
        self.downloads.append(f"{tag}:{asset['name']}")
        return len(payload)

    def request_empty(self, method, url):
        assert method == "DELETE"
        asset_id = int(url.rsplit("/", 1)[-1])
        for tag, release in self.releases.items():
            for asset in release["assets"]:
                if asset["id"] == asset_id:
                    del self.contents[tag][asset["name"]]
                    release["assets"].remove(asset)
                    self.writes.append((tag, "DELETE", asset["name"]))
                    return
        raise AssertionError("Unknown asset deletion")

    def upload_file(self, upload_url, *, asset_name, path):
        tag = upload_url.rsplit("/", 1)[-1]
        if self.failure_name == asset_name:
            self.failure_name = None
            raise ReleaseStorageError("Simulated POST failure after DELETE")
        self.put(tag, asset_name, path.read_bytes())
        self.writes.append((tag, "POST", asset_name))
        return self.releases[tag]["assets"][-1]


def _universe(path, tickers, rebuild_id=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("ticker\n" + "\n".join(tickers) + "\n")
    if rebuild_id is not None:
        write_json_atomically(
            path.parent / "dataset_identity.json",
            universe_identity_fields(tickers, rebuild_id=rebuild_id),
        )


def _dataset(root, kind, tickers, rebuild_id, value=10.0, session="2026-09-08"):
    root.mkdir(parents=True, exist_ok=True)
    identity = universe_identity_fields(tickers, rebuild_id=rebuild_id)
    schema = PRICE_SCHEMA if kind == "prices" else RPS_SCHEMA
    values = {}
    for field in schema:
        if field.name == "ticker":
            values[field.name] = list(tickers)
        elif pa.types.is_date32(field.type):
            values[field.name] = [date.fromisoformat(session)] * len(tickers)
        elif pa.types.is_integer(field.type):
            values[field.name] = [100] * len(tickers)
        else:
            values[field.name] = [value] * len(tickers)
    asset_path = root / "daily" / "year=2026" / f"{kind}.parquet"
    asset_path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pydict(values, schema=schema), asset_path)
    assets = {
        "2026": build_asset_record(
            asset_path,
            asset_name=f"{kind}-year-2026.parquet",
            local_path=f"daily/year=2026/{kind}.parquet",
        )
    }
    payload = {
        **identity,
        "schema_version": "daily_prices_v2" if kind == "prices" else "rps_v2",
        "completed": True,
        "latest_session": session,
        "actual_min_date": session,
        "total_row_count": len(tickers),
        "partition_row_counts": {"2026": len(tickers)},
        "assets": assets,
    }
    if kind == "prices":
        coverage = root / "ticker_coverage.csv"
        coverage.write_text(
            "ticker,status\n" + "\n".join(f"{ticker},success" for ticker in tickers)
        )
        assets["ticker_coverage"] = build_asset_record(
            coverage,
            asset_name="prices-ticker-coverage.csv",
            local_path="ticker_coverage.csv",
        )
        payload.update(
            source="yahoo_finance_via_yfinance",
            requested_start="2016-01-01",
            actual_max_date=session,
            last_successful_update_utc="2026-09-08T22:00:00Z",
        )
    else:
        payload.update(lookbacks=[20, 50, 120, 250], price_field="adj_close")
    write_json_atomically(root / "manifest.json", payload)
    return payload


@pytest.fixture
def publication_case(tmp_path):
    data = tmp_path / "data"
    staging = data / "rebuild" / "quarter-2"
    new_tickers = ("AAA", "BBB")
    _universe(data / "universe/universe.csv", new_tickers, "quarter-2")
    _universe(staging / "universe/universe.csv", new_tickers, "quarter-2")
    github = MemoryGitHub()
    sources = {}
    for kind in ("prices", "rps"):
        old_root = tmp_path / "source" / kind
        source = _dataset(old_root, kind, ("AAA",), None)
        sources[kind] = source
        tag, name = publication.DATASETS[kind]
        github.put(tag, name, (old_root / "manifest.json").read_bytes())
        for asset in source["assets"].values():
            github.put(
                tag, asset["asset_name"], (old_root / asset["local_path"]).read_bytes()
            )
        _dataset(staging / kind, kind, new_tickers, "quarter-2", 20.0)
    cap_path = tmp_path / "observed-caps.parquet"
    pq.write_table(
        pa.table({"date": [date(2026, 9, 8)], "ticker": ["OLD"], "market_cap": [123]}),
        cap_path,
    )
    cap = {
        **universe_identity_fields(("OLD",)),
        "schema_version": "market_cap_v1",
        "dataset_type": "point_in_time_market_cap",
        "completed": True,
        "earliest_session": "2026-09-08",
        "latest_session": "2026-09-08",
        "total_row_count": 1,
        "partition_row_counts": {"2026": 1},
        "assets": {
            "2026": build_asset_record(
                cap_path,
                asset_name="market-cap-year-2026.parquet",
                local_path="daily/year=2026/market_cap.parquet",
            )
        },
        "updated_at": "2026-09-08T22:00:00Z",
        "snapshots": {
            "2026-09-08": {
                "requested_ticker_count": 1,
                "stored_ticker_count": 1,
                "missing_ticker_count": 0,
                "observed_at": "2026-09-08T22:00:00Z",
            }
        },
    }
    sources["market_cap"] = cap
    github.put("marketCapData", "market-cap-manifest.json", json.dumps(cap).encode())
    github.put("marketCapData", "market-cap-year-2026.parquet", cap_path.read_bytes())
    github.put("marketData", "daily-screening-2026-09-08.json", b"already sent")
    github.put("marketData", "daily-failure-2026-09-07.json", b"record")
    github.put("rpsData", "research.csv", b"unrelated")
    plan = {
        "rebuild_id": "quarter-2",
        "target_session": "2026-09-08",
        "new_universe_hash": universe_identity_fields(
            new_tickers, rebuild_id="quarter-2"
        )["universe_sha256"],
        "source_manifests": sources,
    }
    return {
        "rebuild_root": staging,
        "data_root": data,
        "plan": plan,
        "repository": "owner/repo",
        "client": github,
    }


def test_publication_preview_baseline_and_explicit_maintenance(publication_case):
    args = publication_case
    github = args["client"]
    assert publication.verify_remote_baseline(
        plan=args["plan"], repository=args["repository"], client=github
    )["success"]
    assert publication.publish_rebuild(**args)["dry_run"]
    assert github.writes == []
    assert not (args["rebuild_root"] / publication.JOURNAL_NAME).exists()
    github.workflow_state = "active"
    with pytest.raises(publication.RebuildPublicationError, match="Pause"):
        publication.publish_rebuild(confirm=True, **args)
    github.workflow_state = "disabled_manually"
    github.active = True
    with pytest.raises(publication.RebuildPublicationError, match="active daily"):
        publication.publish_rebuild(confirm=True, **args)
    github.active = False
    baseline = args["plan"]["source_manifests"]["prices"]
    changed = {
        **baseline,
        "latest_session": "2026-09-09",
        "actual_max_date": "2026-09-09",
    }
    github.put("marketData", "prices-manifest.json", json.dumps(changed).encode())
    with pytest.raises(publication.RebuildPublicationError, match="baseline"):
        publication.verify_remote_baseline(
            plan=args["plan"], repository=args["repository"], client=github
        )
    assert github.writes == []


def test_manifest_delete_failure_resumes_without_reupload_and_preserves_history(
    publication_case,
):
    args = publication_case
    github = args["client"]
    cap_before = copy.deepcopy(github.contents["marketCapData"])
    github.failure_name = "rps-manifest.json"
    with pytest.raises(ReleaseStorageError, match="POST failure"):
        publication.publish_rebuild(confirm=True, **args)
    assert "rps-manifest.json" not in github.contents["rpsData"]
    marker = json.loads(github.contents["marketData"][publication.PUBLICATION_MARKER])
    assert marker["status"] == "publishing"
    with pytest.raises((publication.RebuildPublicationError, DatasetIdentityError)):
        publication.check_daily_readiness(
            universe_path=args["data_root"] / "universe/universe.csv",
            repository=args["repository"],
            client=github,
        )
    price_uploads = sum(
        item == ("marketData", "POST", "prices-year-2026.parquet")
        for item in github.writes
    )
    result = publication.publish_rebuild(confirm=True, **args)
    assert result["daily_readiness"]["ready"]
    assert (
        sum(
            item == ("marketData", "POST", "prices-year-2026.parquet")
            for item in github.writes
        )
        == price_uploads
        == 1
    )
    for tag, manifest_name in (
        publication.DATASETS[kind] for kind in ("prices", "rps")
    ):
        posts = [
            name
            for item_tag, method, name in github.writes
            if method == "POST"
            and item_tag == tag
            and name != publication.PUBLICATION_MARKER
        ]
        assert posts[-1] == manifest_name
    assert github.contents["marketCapData"] == cap_before
    assert (
        github.contents["marketData"]["daily-screening-2026-09-08.json"]
        == b"already sent"
    )
    assert github.contents["rpsData"]["research.csv"] == b"unrelated"
    assert (
        "marketData:prices-year-2026.parquet" in github.downloads
    )  # no SHA digest => bytes verified
    assert publication.rollback_publication(**args)["dry_run"]
    assert (
        publication.rollback_publication(confirm=True, **args)["phase"] == "rolled_back"
    )
    for kind in ("prices", "rps"):
        tag, name = publication.DATASETS[kind]
        assert (
            json.loads(github.contents[tag][name])
            == args["plan"]["source_manifests"][kind]
        )
    assert github.contents["marketCapData"] == cap_before
    _universe(args["data_root"] / "universe/universe.csv", ("AAA",))
    (args["data_root"] / "universe/dataset_identity.json").unlink()
    assert publication.check_daily_readiness(
        universe_path=args["data_root"] / "universe/universe.csv",
        repository=args["repository"],
        client=github,
    )["ready"]


def test_publication_stops_on_unknown_remote_changes_or_broken_backup(publication_case):
    args = publication_case
    github = args["client"]
    github.failure_name = "rps-year-2026.parquet"
    with pytest.raises(ReleaseStorageError):
        publication.publish_rebuild(confirm=True, **args)
    github.put("marketData", "prices-year-2026.parquet", b"external overwrite")
    writes = len(github.writes)
    with pytest.raises(
        publication.RebuildPublicationError, match="outside this publication"
    ):
        publication.publish_rebuild(confirm=True, **args)
    with pytest.raises(
        publication.RebuildPublicationError, match="outside this publication"
    ):
        publication.rollback_publication(confirm=True, **args)
    assert len(github.writes) == writes


@pytest.mark.parametrize("rollback_only_intent", [False, True])
def test_rollback_requires_verified_backup_and_resume_is_safe(
    publication_case, rollback_only_intent
):
    args = publication_case
    github = args["client"]
    publication.publish_rebuild(confirm=True, **args)
    path = args["rebuild_root"] / "remote_backup/prices/prices-year-2026.parquet"
    original = path.read_bytes()
    path.write_bytes(b"corrupt backup")
    writes = len(github.writes)
    with pytest.raises(publication.RebuildPublicationError, match="backup"):
        publication.rollback_publication(confirm=True, **args)
    assert len(github.writes) == writes
    path.write_bytes(original)
    github.failure_name = "prices-manifest.json"
    with pytest.raises(ReleaseStorageError, match="POST failure"):
        publication.rollback_publication(confirm=True, **args)
    if rollback_only_intent:
        journal_path = args["rebuild_root"] / publication.JOURNAL_NAME
        journal = json.loads(journal_path.read_text())
        key = "prices:prices-manifest.json"
        assert key in journal["rollback_intended"]
        journal["publish_intended"].remove(key)
        write_json_atomically(journal_path, journal)
    assert (
        publication.rollback_publication(confirm=True, **args)["phase"] == "rolled_back"
    )


def test_daily_gate_supports_legacy_and_same_generation_advancement(
    publication_case, tmp_path
):
    args = publication_case
    github = args["client"]
    legacy_universe = tmp_path / "legacy/universe.csv"
    _universe(legacy_universe, ("AAA",))
    assert (
        publication.check_daily_readiness(
            universe_path=legacy_universe, repository=args["repository"], client=github
        )["rebuild_id"]
        is None
    )
    publication.publish_rebuild(confirm=True, **args)
    for kind in ("prices", "rps"):
        root = tmp_path / "next-day" / kind
        manifest = _dataset(root, kind, ("BBB", "AAA"), "quarter-2", 21.0, "2026-09-09")
        tag, name = publication.DATASETS[kind]
        github.put(tag, name, (root / "manifest.json").read_bytes())
        for asset in manifest["assets"].values():
            github.put(
                tag, asset["asset_name"], (root / asset["local_path"]).read_bytes()
            )
    # The original complete marker's hashes refer to rebuild day; a daily update
    # advances manifests without changing generation or requiring a new marker.
    assert publication.check_daily_readiness(
        universe_path=args["data_root"] / "universe/universe.csv",
        repository=args["repository"],
        client=github,
        verify_assets=True,
    )["ready"]
    manifest = json.loads(github.contents["rpsData"]["rps-manifest.json"])
    manifest["rebuild_id"] = "other-quarter"
    github.put("rpsData", "rps-manifest.json", json.dumps(manifest).encode())
    with pytest.raises(DatasetIdentityError, match="different Universe/rebuild"):
        publication.check_daily_readiness(
            universe_path=args["data_root"] / "universe/universe.csv",
            repository=args["repository"],
            client=github,
        )


def test_same_size_remote_corruption_is_not_accepted_without_digest(publication_case):
    args = publication_case
    github = args["client"]
    original = github.contents["marketData"]["prices-year-2026.parquet"]
    github.put(
        "marketData",
        "prices-year-2026.parquet",
        bytes([original[0] ^ 1]) + original[1:],
    )
    with pytest.raises(publication.RebuildPublicationError, match="size/hash"):
        publication.publish_rebuild(confirm=True, **args)
    assert github.writes == []
    assert (
        hashlib.sha256(original).hexdigest()
        != hashlib.sha256(
            github.contents["marketData"]["prices-year-2026.parquet"]
        ).hexdigest()
    )
