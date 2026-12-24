"""Tests for disjoint seed splits (AC-4), multi-seed/multi-fault probes (H5), and recurrent schedule (H3)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from testbed.cli import run_suite
from testbed.types import RunRecord
from testbed.worlds.base import schedule_recurrent_shifts
from testbed.worlds.class_c import ContinuousControlFamily
from testbed.worlds.class_d import DiscreteAutomataFamily
from testbed.worlds.class_r import RelationalRewriteFamily

_BASE_CFG = {
    "seed": 20270101,
    "classes": ["D"],
    "tiers": ["low"],
    "seeds_per_slot": 2,
    "include_class_r_disembodied": False,
    "modes": [
        {
            "name": "masked_primary",
            "masked_viability": True,
            "primary": True,
            "classes": ["D"],
            "tiers": ["low"],
        },
        {
            "name": "standard_diagnostic",
            "masked_viability": False,
            "primary": False,
            "classes": ["D"],
            "tiers": ["low"],
        },
    ],
    "horizon": 160,
    "window": 25,
    "lam": 0.0,
    "max_gate_attempts": 150,
    "agents": ["ref_static"],
    "budgets": {
        "max_array_flops": 500000,
        "max_py_ops": 50000,
        "max_state_bits": 4000000,
        "init_max_array_flops": 500000,
        "init_max_py_ops": 50000,
        "init_max_state_bits": 16000000,
        "step_timeout_s": 5.0,
        "memory_budget_bytes": 67108864,
    },
    "run_probes": False,
}


def test_disjoint_from_seeds_rejects_overlap_and_records_split(tmp_path: Path) -> None:
    bad_cfg = dict(_BASE_CFG)
    bad_cfg["split"] = "held_out"
    bad_cfg["disjoint_from_seeds"] = [20261230, 20270101]
    bad_path = tmp_path / "bad_split.json"
    bad_path.write_text(json.dumps(bad_cfg), encoding="utf-8")

    with pytest.raises(ValueError, match="disjoint_from_seeds"):
        run_suite(bad_path, tmp_path / "bad_out")

    ok_cfg = dict(_BASE_CFG)
    ok_cfg["split"] = "held_out"
    ok_cfg["disjoint_from_seeds"] = [20261230, 20261231]
    ok_cfg["seeds_per_slot"] = 1
    ok_path = tmp_path / "ok_split.json"
    ok_path.write_text(json.dumps(ok_cfg), encoding="utf-8")

    out_dir = tmp_path / "ok_out"
    summary = run_suite(ok_path, out_dir)
    assert summary["pareto"]["split"] == "held_out"

    records = [
        RunRecord.from_json(line)
        for line in (out_dir / "ledger.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(records) > 0
    assert all(r.split == "held_out" for r in records)


def test_probes_all_slots_and_multi_fault_types(tmp_path: Path) -> None:
    cfg = dict(_BASE_CFG)
    cfg["seeds_per_slot"] = 2
    cfg["horizon"] = 180
    cfg["window"] = 30
    cfg["run_probes"] = True
    cfg["probes"] = {
        "all_slots": True,
        "fault_types": ["sensor_noise", "actuator_perm", "action_latency"],
        "t_fault": 60,
        "calibration_ticks": 8,
        "n_rand_trials": 2,
        "throttle_factor": 0.25,
        "classes": ["D"],
        "tiers": ["low"],
        "agents": ["ref_static"],
    }
    cfg_path = tmp_path / "probes_multi.json"
    cfg_path.write_text(json.dumps(cfg), encoding="utf-8")

    out_dir = tmp_path / "probes_out"
    summary = run_suite(cfg_path, out_dir)

    records = [
        RunRecord.from_json(line)
        for line in (out_dir / "ledger.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    primary_records = [r for r in records if r.sync_meta.masked_viability]
    # Primary RunRecord count must NOT be inflated by multi-fault probes (still 2 slots, not 6).
    assert len(primary_records) == 2
    assert all(r.m_attr is not None for r in primary_records)
    assert all(r.probe_fault_type == "sensor_noise" for r in primary_records)

    probes_path = out_dir / "probes.jsonl"
    assert probes_path.is_file(), "Expected probes.jsonl for multi-fault probe run"
    probe_rows = [
        json.loads(line)
        for line in probes_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    # 2 slots x 3 fault types = 6 deterministic probe rows
    assert len(probe_rows) == 6
    assert {r["fault_type"] for r in probe_rows} == {
        "sensor_noise",
        "actuator_perm",
        "action_latency",
    }
    assert len({r["seed"] for r in probe_rows}) == 2
    ar8 = summary["pareto"]["audit_checks"]["AR-8"]
    assert set(ar8["probed_fault_types"]) == {
        "sensor_noise",
        "actuator_perm",
        "action_latency",
    }
    assert ar8["probed_fault_runs"] == 6


def test_recurrent_world_schedule_unit_and_cli(tmp_path: Path) -> None:
    shifts = schedule_recurrent_shifts(horizon=512, window=50, revert_after_shifts=1)
    assert len(shifts) == 2
    assert shifts[0] >= 100
    assert (shifts[1] - shifts[0]) >= 100
    assert (512 - shifts[1]) >= 100

    with pytest.raises(ValueError):
        schedule_recurrent_shifts(horizon=200, window=50, revert_after_shifts=1)

    # Class D: law A -> law B -> law A
    w_d = DiscreteAutomataFamily.generate(
        tier="low",
        seed=42,
        horizon=512,
        lam=0.05,
        window=50,
        shift_ticks_override=shifts,
        revert_after_shifts=1,
    )
    assert w_d.shift_ticks == shifts
    assert w_d._laws.regime_at(0) == w_d._laws.regime_at(shifts[1] + 5)
    assert w_d._laws.regime_at(0) != w_d._laws.regime_at(shifts[0] + 5)

    # Class C: law A -> law B -> law A
    w_c = ContinuousControlFamily().generate(
        tier="medium",
        seed=42,
        horizon=512,
        lam=0.05,
        window=50,
        shift_ticks_override=shifts,
        revert_after_shifts=1,
    )
    assert w_c.shift_ticks == shifts
    assert w_c.regime_at(0) is w_c.regime_at(shifts[1] + 5)
    assert w_c.regime_at(0) is not w_c.regime_at(shifts[0] + 5)

    # Class R: regime_schedule 0 -> 1 -> 0
    w_r = RelationalRewriteFamily().generate(
        tier="medium",
        seed=42,
        horizon=512,
        lam=0.05,
        window=50,
        shift_ticks_override=shifts,
        revert_after_shifts=1,
    )
    assert w_r.shift_ticks == shifts
    assert w_r._spec.regime_schedule == (0, 1, 0)
    w_r.reset()
    seen_regimes: list[int] = [w_r._active_regime]
    for _ in range(shifts[1] + 2):
        _, _, info = w_r.step(0)
        if info["shifted"]:
            seen_regimes.append(int(info["active_regime"]))
    assert seen_regimes == [0, 1, 0]

    # CLI integration with world_schedule: {"mode": "recurrent", "revert_after_shifts": 1}
    cfg = dict(_BASE_CFG)
    cfg["seeds_per_slot"] = 1
    cfg["horizon"] = 320
    cfg["window"] = 50
    cfg["lam"] = 0.05
    cfg["world_schedule"] = {"mode": "recurrent", "revert_after_shifts": 1}
    cfg_path = tmp_path / "recurrent.json"
    cfg_path.write_text(json.dumps(cfg), encoding="utf-8")

    out_dir = tmp_path / "recurrent_out"
    summary = run_suite(cfg_path, out_dir)
    assert summary["pareto"]["world_schedule"] == {"mode": "recurrent", "revert_after_shifts": 1}
    assert summary["pareto"]["audit_checks"]["AR-6"]["shifted_slots"] >= 1
    assert summary["pareto"]["audit_checks"]["AR-6"]["passed"] is True
