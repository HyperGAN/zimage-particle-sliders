"""Audit complete paired workloads, including reconstruction of the saved slider."""

import hashlib
import json
from pathlib import Path

import pytest


DATA = json.loads((Path(__file__).parents[1] / "docs/local-image-boxes.json").read_text())


def test_identity_and_scenes():
    assert DATA["model"] == "z-image-turbo"
    assert DATA["revision"] == "f332072aa78be7aecdf3ee76d5c247082da564a6"
    assert DATA["precision"] == "float32"
    assert DATA["schema"] == "particle-slider-local-image-v1"
    assert DATA["panels"] and DATA["trials"]
    for digest, panel in DATA["panels"].items():
        payload = json.dumps(panel, sort_keys=True, separators=(",", ":")).encode()
        assert hashlib.sha256(payload).hexdigest() == digest
        train = {v for row in panel["training"] for v in row.values()}
        held = {prompt for prompt, seed in panel["held"]}
        assert len(train) == 8 and len(held) == 3 and not train & held


@pytest.mark.parametrize("t", DATA["trials"], ids=lambda t: t["run"])
def test_paired_trial(t):
    panel = DATA["panels"][t["panel"]]
    limits, peaks, times = t["limits"], t["peaks"], t["times"]
    assert limits["swap_bytes"] == 0
    assert limits["physical_device"] == "NVIDIA RTX A6000"
    assert 0 < peaks["scope_peak_mib"] <= limits["scope_limit_gib"] * 1024
    assert 0 < peaks["fit_reserved_mib"] <= limits["torch_cap_mib"]
    assert 0 < peaks["replay_reserved_mib"] <= limits["torch_cap_mib"]
    assert peaks["gpu_sampled_mib"] > 0
    assert 0 < times["ready_s"] <= times["prep_s"] < times["first_s"]
    assert times["first_s"] < times["prep_s"] + times["fit_and_export_s"]
    assert all(times[k] > 0 for k in ("reopen_s", "control_s", "active_s"))
    assert sum(times[k] for k in ("reopen_s", "control_s", "active_s")) <= times["replay_s"] + 0.002
    total = sum(times[k] for k in ("prep_s", "fit_and_export_s", "replay_s"))
    assert times["active_worker_s"] == pytest.approx(total, abs=0.002)
    assert len(bytes.fromhex(t["raw_sha256"])) == 32
    assert t["formulation"] == "particle-joint2-r16-v1"
    assert [row["seed"] for row in t["held"]] == [s for p, s in panel["held"]]
    for row in t["held"]:
        control, active = row["control"], row["active"]
        assert control["strength"] == 0 and active["strength"] == 1
        assert row["unloaded_sha256"] == control["pixels_sha256"]
        assert active["pixels_sha256"] != control["pixels_sha256"]
        assert control["relative_drop_pct"] == 0
    if "external_replay" in t:
        replay = t["external_replay"]
        assert replay["raw_sha256"] == t["raw_sha256"] and replay["elapsed_s"] > 0
        assert replay["pairs"] == [
            {key: row[key]["pixels_sha256"] for key in ("control", "active")}
            for row in t["held"]
        ]


def test_held_out_replay_and_prepared_identity_match():
    assert DATA["runtime"] == "native-cuda-fp32-math-v1"
    assert len(DATA["staged"]["source"]) == 7
    full, cached, repeat = DATA["trials"]
    assert cached["frozen_rows"]["origin"] == full["run"]
    assert len(bytes.fromhex(cached["frozen_rows"]["sha256"])) == 32
    assert cached["limits"] == repeat["limits"]
    assert full["raw_sha256"] == cached["raw_sha256"]
    assert all(v == 0 for v in DATA["parity"]["rows_max_delta"].values())
    for pair, (a, b) in zip(DATA["parity"]["comparisons"], [(full, cached), (cached, repeat)], strict=True):
        assert pair["pair"] == [a["run"], b["run"]]
        assert pair["max_tensor_delta"] == 0
        assert pair["same_file"] == (a["raw_sha256"] == b["raw_sha256"])
        assert pair["same_pixels"] == {"control": 3, "active": 3}
        for x, y in zip(a["held"], b["held"], strict=True):
            for mode in ("control", "active"):
                assert x[mode]["pixels_sha256"] == y[mode]["pixels_sha256"]
            assert x["active"]["relative_drop_pct"] > 0
