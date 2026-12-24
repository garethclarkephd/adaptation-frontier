"""Tests for expanded ledger bootstrap summaries and scripts/evaluate_hypotheses.py."""

from __future__ import annotations

import json
import math
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from testbed.ledger import ResourceLedger
from testbed.rng import SeedStream
from testbed.types import RunRecord, SynchronousTickMetadata, TierName, WorldClass

REPO_ROOT = Path(__file__).resolve().parent.parent
EVAL_SCRIPT = REPO_ROOT / "scripts" / "evaluate_hypotheses.py"


def _reject_nan(val: str) -> None:
    raise ValueError(f"Non-RFC-8259 constant: {val!r}")


def _strict_loads(raw: str) -> Any:
    return json.loads(raw, parse_constant=_reject_nan)


def _make_record(
    *,
    agent_id: str,
    world_class: WorldClass = "D",
    tier: TierName = "low",
    seed: int = 1,
    lg_bits: int = 100,
    prior_bits: int = 1000,
    train_bits: int = 0,
    train_flops: int = 0,
    e_raw: int | None = 200,
    e_zstd: int | None = 120,
    e_post_shift: float | None = 100.0,
    e_post_shift_censored: bool = False,
    converged: bool = True,
    array_flops: int = 500,
    py_ops: int = 200,
    peak_state_bits: int = 4000,
    g_via: float = 0.8,
    g_ood_ret: float = 0.75,
    t_rec: float | None = 20.0,
    t_rec_censored: bool = False,
    d_b: float = 0.4,
    m_attr: float | None = None,
    m_cal: float | None = None,
    m_throttle: float | None = None,
    surprise_ratio: float | None = None,
    masked_viability: bool = True,
    disqualified: bool = False,
    disembodied: bool = False,
    provenance: str = "verified_in_repo",
    split: str = "held_out",
    probe_fault_type: str | None = None,
) -> RunRecord:
    return RunRecord(
        agent_id=agent_id,
        world_class=world_class,
        tier=tier,
        seed=seed,
        lg_bits=lg_bits,
        prior_bits=prior_bits,
        train_bits=train_bits,
        train_flops=train_flops,
        e_raw=e_raw,
        e_zstd=e_zstd,
        e_post_shift=e_post_shift,
        episode_bits=4600,
        converged=converged,
        array_flops=array_flops,
        py_ops=py_ops,
        peak_state_bits=peak_state_bits,
        g_via=g_via,
        g_ood_ret=g_ood_ret,
        t_rec=t_rec,
        d_b=d_b,
        m_attr=m_attr,
        m_cal=m_cal,
        m_throttle=m_throttle,
        u_ece=None,
        surprise_ratio=surprise_ratio,
        sync_meta=SynchronousTickMetadata(
            discrete_ticks=True,
            world_lag_ticks=1,
            masked_viability=masked_viability,
        ),
        disqualified=disqualified,
        audit_failure_reason="disq" if disqualified else None,
        recovered=(
            None
            if e_post_shift is None
            else (not e_post_shift_censored and not t_rec_censored)
        ),
        t_rec_censored=t_rec_censored,
        e_post_shift_censored=e_post_shift_censored,
        disembodied=disembodied,
        provenance=provenance,  # type: ignore[arg-type]
        split=split,
        probe_fault_type=probe_fault_type,
    )


def _write_jsonl(path: Path, items: list[Any]) -> Path:
    lines = [
        item.to_json() if hasattr(item, "to_json") else json.dumps(item, sort_keys=True, allow_nan=False)
        for item in items
    ]
    path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8", newline="\n")
    return path


def _run_eval_cli(args: list[str]) -> dict[str, Any]:
    proc = subprocess.run(
        [sys.executable, str(EVAL_SCRIPT), *args],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"stderr:\n{proc.stderr}\nstdout:\n{proc.stdout}"
    if "--out" in args:
        return {}
    return _strict_loads(proc.stdout)


# ---------------------------------------------------------------------------
# 1. Expanded _build_track_class_summaries() tests
# ---------------------------------------------------------------------------


def test_expanded_track_class_summaries_fields_censoring_and_replay() -> None:
    ledger = ResourceLedger()
    records = [
        # Embodied R, agent b1, low tier (1 converged uncensored, 1 non-converged censored)
        _make_record(
            agent_id="b1_ssm",
            world_class="R",
            tier="low",
            seed=1,
            lg_bits=100,
            e_raw=100,
            e_zstd=60,
            e_post_shift=50.0,
            e_post_shift_censored=False,
            t_rec=10.0,
            t_rec_censored=False,
            converged=True,
            g_via=0.8,
            g_ood_ret=0.7,
            m_attr=0.6,
            m_cal=None,
            m_throttle=0.2,
            peak_state_bits=2000,
            prior_bits=900,
        ),
        _make_record(
            agent_id="b1_ssm",
            world_class="R",
            tier="low",
            seed=2,
            lg_bits=120,
            e_raw=None,
            e_zstd=None,
            e_post_shift=150.0,
            e_post_shift_censored=True,
            t_rec=40.0,
            t_rec_censored=True,
            converged=False,
            g_via=0.6,
            g_ood_ret=0.5,
            m_attr=None,
            m_cal=None,
            m_throttle=None,
            peak_state_bits=2400,
            prior_bits=900,
        ),
        # Embodied R, agent b1, high tier (uncensored)
        _make_record(
            agent_id="b1_ssm",
            world_class="R",
            tier="high",
            seed=3,
            lg_bits=200,
            e_raw=180,
            e_zstd=90,
            e_post_shift=80.0,
            e_post_shift_censored=False,
            t_rec=20.0,
            t_rec_censored=False,
            converged=True,
            g_via=0.7,
            g_ood_ret=0.6,
            m_attr=0.8,
            m_cal=None,
            m_throttle=0.4,
            peak_state_bits=2800,
            prior_bits=900,
            train_bits=50,
            train_flops=100,
        ),
        # Disembodied R must be isolated under "R_disembodied"
        _make_record(
            agent_id="b1_ssm",
            world_class="R",
            tier="low",
            seed=4,
            g_via=0.99,
            disembodied=True,
            e_post_shift=1.0,
            m_cal=0.9,
        ),
        # Disqualified and unverified records excluded
        _make_record(
            agent_id="b1_ssm",
            world_class="R",
            tier="low",
            seed=5,
            g_via=0.0,
            disqualified=True,
        ),
        _make_record(
            agent_id="ext_agent",
            world_class="R",
            tier="low",
            seed=6,
            g_via=1.0,
            provenance="unverified_external",
        ),
    ]
    for r in records:
        ledger.add_record(r, provenance=r.provenance)

    s1 = ledger._build_track_class_summaries(ledger.records, SeedStream(42), bootstrap_resamples=200)
    s2 = ledger._build_track_class_summaries(ledger.records, SeedStream(42), bootstrap_resamples=200)
    assert json.dumps(s1, sort_keys=True, allow_nan=False) == json.dumps(
        s2, sort_keys=True, allow_nan=False
    )

    assert set(s1.keys()) == {"R", "R_disembodied"}
    assert "ext_agent" not in s1["R"]["agents"]
    assert s1["R"]["record_count"] == 3
    assert s1["R_disembodied"]["record_count"] == 1

    b1 = s1["R"]["agents"]["b1_ssm"]
    # Existing keys preserved
    for k in ("array_flops", "d_b", "g_via", "log2_lg_slope", "py_ops", "record_count", "tiers"):
        assert k in b1
    assert b1["record_count"] == 3
    assert b1["tiers"] == ["high", "low"]
    assert b1["converged_count"] == 2
    assert b1["total_count"] == 3

    # Pooled CI dicts
    for k in ("e_raw", "e_zstd", "g_ood_ret", "m_attr", "m_throttle", "peak_state_bits", "prior_bits"):
        ci = b1[k]
        assert ci is not None
        assert ci["ci_low"] <= ci["median"] <= ci["ci_high"]

    # Empty metric -> None
    assert b1["m_cal"] is None

    # Censored metrics: sorted pairs for e_post_shift are [(50, F), (80, F), (150, T)] -> median 80 (uncensored)
    ep = b1["e_post_shift"]
    assert ep["median"] == pytest.approx(80.0)
    assert ep["censored_count"] == 1
    assert ep["any_censored"] is True
    assert ep["median_censored"] is False

    # Per-tier breakdown
    assert set(b1["by_tier"].keys()) == {"low", "high"}
    low = b1["by_tier"]["low"]
    assert low["converged_count"] == 1
    assert low["total_count"] == 2
    # Low e_post_shift pairs are [(50, F), (150, T)] -> even n, median includes censored value -> median_censored=True!
    assert low["e_post_shift"]["censored_count"] == 1
    assert low["e_post_shift"]["any_censored"] is True
    assert low["e_post_shift"]["median_censored"] is True
    assert low["t_rec"]["median_censored"] is True
    assert low["m_cal"] is None
    assert low["e_raw"]["median"] == pytest.approx(100.0)

    high = b1["by_tier"]["high"]
    assert high["e_post_shift"]["censored_count"] == 0
    assert high["e_post_shift"]["any_censored"] is False
    assert high["e_post_shift"]["median_censored"] is False
    assert high["train_bits"] == pytest.approx(50.0)
    assert high["train_flops"] == pytest.approx(100.0)


# ---------------------------------------------------------------------------
# 2. Hypothesis evaluator tests: SUPPORTED, REFUTED, INCONCLUSIVE
# ---------------------------------------------------------------------------


def _build_all_supported_fixture(tmp_path: Path) -> tuple[Path, Path, Path, Path]:
    eval_recs: list[RunRecord] = []
    h3_recs: list[RunRecord] = []
    probes: list[dict[str, Any]] = []

    for wc in ("D", "C", "R"):
        # H1a: online b1 beats a2_tx_online by >= 2x E_post_shift at matched/lower (P, flops, py_ops)
        # H2: b1 strictly 3D Pareto dominates a1_tx_small, a1_tx_large, a2_tx_online on BOTH low and high
        # H1b: pretrained a1_tx_small has higher train_bits + E_post_shift than online b1 at matched G_via
        # H4 (R): b1 has >= 1.5x higher g_ood_ret than P-matched a1_tx_small with g_via(low) >= 0.50
        for tier, lg, g_a1s, g_a1l, g_a2, g_b1, f_b1, p_b1 in (
            ("low", 100, 0.80, 0.78, 0.76, 0.83, 300, 150),
            ("high", 400, 0.30, 0.75, 0.72, 0.79, 400, 180),
        ):
            for s in (1, 2, 3):
                eval_recs.append(
                    _make_record(
                        agent_id="a1_tx_small",
                        world_class=wc,
                        tier=tier,
                        seed=s,
                        lg_bits=lg,
                        prior_bits=1000,
                        train_bits=5000,
                        train_flops=100000,
                        e_post_shift=90.0,
                        array_flops=500,
                        py_ops=250,
                        g_via=g_a1s,
                        g_ood_ret=0.40,
                    )
                )
                eval_recs.append(
                    _make_record(
                        agent_id="a1_tx_large",
                        world_class=wc,
                        tier=tier,
                        seed=s,
                        lg_bits=lg,
                        prior_bits=2000,
                        train_bits=9000,
                        train_flops=200000,
                        e_post_shift=70.0,
                        array_flops=1200,
                        py_ops=500,
                        g_via=g_a1l,
                        g_ood_ret=0.45,
                    )
                )
                eval_recs.append(
                    _make_record(
                        agent_id="a2_tx_online",
                        world_class=wc,
                        tier=tier,
                        seed=s,
                        lg_bits=lg,
                        prior_bits=1000,
                        train_bits=0,
                        train_flops=0,
                        e_post_shift=300.0,
                        array_flops=500,
                        py_ops=250,
                        g_via=g_a2,
                        g_ood_ret=0.42,
                    )
                )
                eval_recs.append(
                    _make_record(
                        agent_id="b1_ssm_consolidate",
                        world_class=wc,
                        tier=tier,
                        seed=s,
                        lg_bits=lg,
                        prior_bits=950,  # within ±15% of 1000 and <= 1.15x
                        train_bits=0,
                        train_flops=0,
                        e_post_shift=100.0,  # 3x lower than a2 (300)
                        array_flops=f_b1,
                        py_ops=p_b1,
                        g_via=g_b1,
                        g_ood_ret=0.85,  # > 1.5x of a1_tx_small (0.40)
                    )
                )

        # Disembodied R noise record (must be ignored by embodied Class R verdicts!)
        if wc == "R":
            eval_recs.append(
                _make_record(
                    agent_id="a2_tx_online",
                    world_class="R",
                    tier="low",
                    seed=99,
                    e_post_shift=1.0,
                    g_via=1.0,
                    g_ood_ret=1.0,
                    disembodied=True,
                )
            )
        # Disqualified & unverified records (must be excluded and counted!)
        eval_recs.append(
            _make_record(
                agent_id="b1_ssm_consolidate",
                world_class=wc,
                tier="low",
                seed=98,
                e_post_shift=9999.0,
                disqualified=True,
            )
        )
        eval_recs.append(
            _make_record(
                agent_id="c_unverified",
                world_class=wc,
                tier="low",
                seed=97,
                g_via=1.0,
                provenance="unverified_external",
            )
        )

        # H3: b1 beats both a3_tx_window and a3_tx_linattn by >= +0.15 G_via at matched peak_state_bits
        for s in (1, 2, 3):
            h3_recs.append(
                _make_record(
                    agent_id="a3_tx_window",
                    world_class=wc,
                    tier="medium",
                    seed=s,
                    peak_state_bits=8000,
                    g_via=0.50,
                    array_flops=500,
                    py_ops=200,
                )
            )
            h3_recs.append(
                _make_record(
                    agent_id="a3_tx_linattn",
                    world_class=wc,
                    tier="medium",
                    seed=s,
                    peak_state_bits=8200,
                    g_via=0.55,
                    array_flops=600,
                    py_ops=220,
                )
            )
            h3_recs.append(
                _make_record(
                    agent_id="b1_ssm_consolidate",
                    world_class=wc,
                    tier="medium",
                    seed=s,
                    peak_state_bits=8100,
                    g_via=0.78,
                    array_flops=400,
                    py_ops=180,
                )
            )

        # H5: probes.jsonl with b4_dual_boundary beating a2_tx_online by >= +0.15 M_attr
        for ft in ("sensor_noise", "actuator_perm"):
            for s in (1, 2):
                probes.append(
                    {
                        "agent_id": "a2_tx_online",
                        "world_class": wc,
                        "tier": "low",
                        "slot_idx": s - 1,
                        "seed": s,
                        "split": "held_out",
                        "fault_type": ft,
                        "t_fault": 100,
                        "m_attr": 0.45,
                        "m_cal": 0.50,
                        "m_throttle": 0.20,
                        "surprise_ratio": 1.02,
                        "surprise_within_tolerance": True,
                    }
                )
                probes.append(
                    {
                        "agent_id": "b4_dual_boundary",
                        "world_class": wc,
                        "tier": "low",
                        "slot_idx": s - 1,
                        "seed": s,
                        "split": "held_out",
                        "fault_type": ft,
                        "t_fault": 100,
                        "m_attr": 0.72,
                        "m_cal": 0.65,
                        "m_throttle": 0.15,
                        "surprise_ratio": 1.04,
                        "surprise_within_tolerance": True,
                    }
                )

    eval_path = _write_jsonl(tmp_path / "eval_ledger.jsonl", eval_recs)
    h3_path = _write_jsonl(tmp_path / "h3_ledger.jsonl", h3_recs)
    probes_path = _write_jsonl(tmp_path / "probes.jsonl", probes)
    out_json = tmp_path / "report.json"
    return eval_path, h3_path, probes_path, out_json


def test_all_hypotheses_supported_and_outputs(tmp_path: Path) -> None:
    eval_path, h3_path, probes_path, out_json = _build_all_supported_fixture(tmp_path)
    out_md = tmp_path / "report.md"

    _run_eval_cli(
        [
            "--eval-ledger",
            str(eval_path),
            "--h3-ledger",
            str(h3_path),
            "--h5-probes",
            str(probes_path),
            "--out",
            str(out_json),
            "--markdown-out",
            str(out_md),
            "--bootstrap-resamples",
            "100",
            "--seed",
            "20270101",
        ]
    )

    raw_json = out_json.read_text(encoding="utf-8")
    report = _strict_loads(raw_json)
    assert out_md.is_file()
    md = out_md.read_text(encoding="utf-8")
    for h in ("H1a", "H1b", "H2", "H3", "H4", "H5"):
        assert h in md
        assert report["hypotheses"][h]["status"] == "SUPPORTED", f"{h}: {report['hypotheses'][h]}"

    # Excluded counts properly logged
    ex = report["excluded_counts"]["eval_ledger"]
    assert ex["disqualified"] == 3
    assert ex["unverified_external"] == 3
    assert ex["disembodied"] == 1

    # Byte-identical replay with same seed
    out_json_2 = tmp_path / "report2.json"
    _run_eval_cli(
        [
            "--eval-ledger",
            str(eval_path),
            "--h3-ledger",
            str(h3_path),
            "--h5-probes",
            str(probes_path),
            "--out",
            str(out_json_2),
            "--bootstrap-resamples",
            "100",
            "--seed",
            "20270101",
        ]
    )
    assert out_json.read_text(encoding="utf-8") == out_json_2.read_text(encoding="utf-8")


def test_all_hypotheses_refuted(tmp_path: Path) -> None:
    eval_recs: list[RunRecord] = []
    h3_recs: list[RunRecord] = []
    h5_recs: list[RunRecord] = []

    for wc in ("D", "C", "R"):
        for tier in ("low", "high"):
            for s in (1, 2):
                # H1a refuted: b1 e_post_shift (180) within 2x of a2 (200)
                # H1b refuted: a1_tx_small train_bits (20) + e_post_shift (50) = 70 < b1 (180) at matched G_via
                # H2 refuted: a1_tx_small stays undominated on both tiers (higher g_via & lower compute)
                # H4 refuted: P-matched a1_tx_small matches g_ood_ret (0.65 vs 0.68)
                eval_recs.append(
                    _make_record(
                        agent_id="a1_tx_small",
                        world_class=wc,
                        tier=tier,
                        seed=s,
                        prior_bits=1000,
                        train_bits=20,
                        train_flops=100,
                        e_post_shift=50.0,
                        array_flops=200,
                        py_ops=100,
                        g_via=0.80,
                        g_ood_ret=0.65,
                    )
                )
                eval_recs.append(
                    _make_record(
                        agent_id="a2_tx_online",
                        world_class=wc,
                        tier=tier,
                        seed=s,
                        prior_bits=1000,
                        e_post_shift=200.0,
                        array_flops=500,
                        py_ops=250,
                        g_via=0.75,
                        g_ood_ret=0.60,
                    )
                )
                eval_recs.append(
                    _make_record(
                        agent_id="b1_ssm_consolidate",
                        world_class=wc,
                        tier=tier,
                        seed=s,
                        prior_bits=1000,
                        e_post_shift=180.0,
                        array_flops=450,
                        py_ops=220,
                        g_via=0.79,
                        g_ood_ret=0.68,
                    )
                )

        # H3 refuted: both a3 controls match b1 on G_via and compute
        for s in (1, 2):
            for aid in ("a3_tx_window", "a3_tx_linattn", "b1_ssm_consolidate"):
                h3_recs.append(
                    _make_record(
                        agent_id=aid,
                        world_class=wc,
                        tier="medium",
                        seed=s,
                        peak_state_bits=8000,
                        g_via=0.60,
                        array_flops=400,
                        py_ops=200,
                    )
                )

        # H5 refuted via --h5-ledger fallback: a2 matches M_attr within 0.15
        for s in (1, 2):
            h5_recs.append(
                _make_record(
                    agent_id="a2_tx_online",
                    world_class=wc,
                    tier="low",
                    seed=s,
                    m_attr=0.60,
                    m_cal=0.55,
                    surprise_ratio=1.01,
                )
            )
            h5_recs.append(
                _make_record(
                    agent_id="c1_active_bayes",
                    world_class=wc,
                    tier="low",
                    seed=s,
                    m_attr=0.68,
                    m_cal=0.58,
                    surprise_ratio=1.02,
                )
            )

    eval_path = _write_jsonl(tmp_path / "eval.jsonl", eval_recs)
    h3_path = _write_jsonl(tmp_path / "h3.jsonl", h3_recs)
    h5_path = _write_jsonl(tmp_path / "h5.jsonl", h5_recs)

    report = _run_eval_cli(
        [
            "--eval-ledger",
            str(eval_path),
            "--h3-ledger",
            str(h3_path),
            "--h5-ledger",
            str(h5_path),
            "--bootstrap-resamples",
            "100",
        ]
    )
    for h in ("H1a", "H1b", "H2", "H3", "H4", "H5"):
        assert report["hypotheses"][h]["status"] == "REFUTED", f"{h}: {report['hypotheses'][h]}"


def test_right_censored_and_missing_data_inconclusive(tmp_path: Path) -> None:
    eval_recs: list[RunRecord] = []
    probes: list[dict[str, Any]] = []

    for wc in ("D", "C", "R"):
        # H1a & H1b right-censored candidate lower median -> MUST be INCONCLUSIVE!
        eval_recs.append(
            _make_record(
                agent_id="a2_tx_online",
                world_class=wc,
                tier="low",
                seed=1,
                prior_bits=1000,
                e_post_shift=400.0,
                e_post_shift_censored=False,
                g_via=0.70,
            )
        )
        eval_recs.append(
            _make_record(
                agent_id="a1_tx_small",
                world_class=wc,
                tier="low",
                seed=1,
                prior_bits=1000,
                train_bits=500,
                train_flops=1000,
                e_post_shift=50.0,
                e_post_shift_censored=False,
                g_via=0.72,
            )
        )
        eval_recs.append(
            _make_record(
                agent_id="b1_ssm_consolidate",
                world_class=wc,
                tier="low",
                seed=1,
                prior_bits=1000,
                e_post_shift=100.0,
                e_post_shift_censored=True,  # censored lower bound cannot claim lower!
                g_via=0.71,
            )
        )
        # Missing high tier -> H2 & H4 INCONCLUSIVE
        # Missing a3 controls -> H3 INCONCLUSIVE
        # H5 surprise_ratio out of tolerance on C (±10%) and D/R (±25%) -> INCONCLUSIVE
        probes.append(
            {
                "agent_id": "a2_tx_online",
                "world_class": wc,
                "tier": "low",
                "slot_idx": 0,
                "seed": 1,
                "split": "held_out",
                "fault_type": "sensor_noise",
                "t_fault": 100,
                "m_attr": 0.40,
                "m_cal": 0.40,
                "m_throttle": 0.2,
                "surprise_ratio": 1.0,
                "surprise_within_tolerance": True,
            }
        )
        probes.append(
            {
                "agent_id": "b4_dual_boundary",
                "world_class": wc,
                "tier": "low",
                "slot_idx": 0,
                "seed": 1,
                "split": "held_out",
                "fault_type": "sensor_noise",
                "t_fault": 100,
                "m_attr": 0.80,
                "m_cal": 0.70,
                "m_throttle": 0.2,
                "surprise_ratio": 1.40 if wc != "C" else 1.15,  # violates ±25% (D/R) and ±10% (C)
                "surprise_within_tolerance": False,
            }
        )

    eval_path = _write_jsonl(tmp_path / "eval.jsonl", eval_recs)
    probes_path = _write_jsonl(tmp_path / "probes.jsonl", probes)

    report = _run_eval_cli(
        [
            "--eval-ledger",
            str(eval_path),
            "--h5-probes",
            str(probes_path),
            "--bootstrap-resamples",
            "100",
        ]
    )
    for h in ("H1a", "H1b", "H2", "H3", "H4", "H5"):
        assert report["hypotheses"][h]["status"] == "INCONCLUSIVE", f"{h}: {report['hypotheses'][h]}"
