# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""llama-server b12464 /metrics through the worker catalog and DSight report."""

from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from test_dsight_metric_catalog import sample

from srtctl.analysis.metric_catalog import describe_metric
from srtctl.dsight.build import build_dashboard
from srtctl.dsight.engines import DIALECTS
from srtctl.dsight.query import TraceDataset


@pytest.mark.parametrize(
    ("suffix", "group", "unit"),
    [
        ("requests_processing", "Engine scheduling", "requests"),
        ("requests_deferred", "Engine scheduling", "requests"),
        ("n_busy_slots_per_decode", "Engine iterations", "slots/call"),
        ("n_decode_total", "Engine iterations", "calls"),
        ("prompt_tokens_seconds", "Engine iterations", "tokens/s"),
        ("predicted_tokens_seconds", "Engine iterations", "tokens/s"),
        ("prompt_tokens_cached_total", "Engine KV cache", "tokens"),
        ("prompt_tokens_total", "Engine requests and latency", "tokens"),
        ("prompt_seconds_total", "Engine requests and latency", "s"),
        ("tokens_predicted_total", "Engine requests and latency", "tokens"),
        ("tokens_predicted_seconds_total", "Engine requests and latency", "s"),
        ("n_tokens_max", "Engine requests and latency", "tokens"),
        ("spec_decode_num_drafts_total", "Engine speculative decoding", "steps"),
        ("spec_decode_num_draft_tokens_total", "Engine speculative decoding", "tokens"),
        ("spec_decode_num_accepted_tokens_total", "Engine speculative decoding", "tokens"),
        ("spec_decode_num_accepted_tokens_per_pos_total", "Engine speculative decoding", "tokens"),
    ],
)
def test_llamacpp_worker_families(suffix: str, group: str, unit: str) -> None:
    info = describe_metric(f"llamacpp:{suffix}")
    assert (info["component"], info["group"], info["unit"]) == ("Workers", group, unit)


def test_llamacpp_scrape_in_dsight(tmp_path: Path) -> None:
    # TYPE lines are checked against the catalog separately. Tachometer keeps the
    # sample names and inline labels, with worker metadata on each row.
    scrape = (Path(__file__).parent / "fixtures/llamacpp-b12464.prom").read_text()
    worker = {"scraper_endpoint": "backend_agg0_rank0", "worker_role": "agg", "worker_process": "0"}
    rows = [sample("llamacpp:prompt_tokens_total", 56.0, time=0, **worker)]
    for line in scrape.splitlines():
        if not line.startswith("#"):
            name, value = line.split()
            rows.append(sample(name, float(value), **worker))
    root = tmp_path / "logs/tachometer/local"
    root.mkdir(parents=True)
    pq.write_table(pa.Table.from_pylist(rows), root / "final.parquet")

    report = build_dashboard(tmp_path / "logs", tmp_path / "report")
    assert report["capabilities"]["worker_metrics"]
    trace = TraceDataset.from_path(report["data"])
    catalog = {item["name"]: item for item in trace.data["metric_catalog"]}
    assert set(catalog) == {row["metric_name"].partition("{")[0] for row in rows}
    dialect = next(d for d in DIALECTS if d.name == "llamacpp")
    for name, definition in dialect.metrics:
        assert (catalog[name]["title"], catalog[name]["unit"]) == (definition.label, definition.unit)
    assert catalog["llamacpp:requests_processing"]["title"] == "Running requests"
    assert catalog["llamacpp:requests_deferred"]["title"] == "Waiting requests"
    assert catalog["llamacpp:n_tokens_max"]["value_kind"] == "counter"
    assert catalog["llamacpp:prompt_tokens_cached_total"]["title"] == "Reused prompt tokens"

    def query(suffix: str) -> list[dict]:
        return trace.query("metrics", name=f"llamacpp:{suffix}", worker="agg-0", points=True)["items"]

    (prompt,) = query("prompt_tokens_total")
    assert [point[1] for point in prompt["points"]] == [56, 60]
    (generation,) = query("predicted_tokens_seconds")
    assert (generation["value_kind"], generation["unit"], generation["last"]) == ("stored", "tokens/s", 10.4823)
    accepted = query("spec_decode_num_accepted_tokens_per_pos_total")
    assert {s["labels"]["metric.position"]: s["last"] for s in accepted} == {"0": 2, "1": 2, "2": 0, "3": 0}
    assert all(s["rank"] is None for s in accepted)
    assert not query("kv_cache_usage_ratio") and not query("kv_cache_tokens")
