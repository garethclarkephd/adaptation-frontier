"""Multi-seed Subsystem 2 calibration sweep across Classes D, C, and R.

Profiles SolvabilityGate acceptance rates, canonical L_g distributions, channel-wrapped
LawOracle vs floor baseline G_via margins, SelfModelProbe surprise-matching compliance,
and sandboxed reference-agent compute and memory footprints across low, medium, and high
complexity tiers.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from testbed.cli import _make_stationary_probe_world, _make_world_generator, _normalize_action
from testbed.gate import SolvabilityGate
from testbed.probes import BoundaryFaultSpec, FaultType, SelfModelProbe
from testbed.reference_agents import get_reference_agent
from testbed.rng import SeedStream
from testbed.sandbox import SandboxedAgentRunner
from testbed.types import StepBudget, TierName, WorldClass

CLASSES: tuple[WorldClass, ...] = ("D", "C", "R")
TIERS: tuple[TierName, ...] = ("low", "medium", "high")
FAULTS: tuple[FaultType, ...] = ("sensor_noise", "actuator_perm", "action_latency")


def _median(vals: list[float]) -> float:
    return float(statistics.median(vals)) if vals else 0.0


def _run_sweep(
    *,
    root_seed: int,
    seeds_per_tier: int,
    probe_seeds_per_tier: int,
    horizon: int,
    window: int,
    lam: float,
    max_attempts: int,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    root = SeedStream(root_seed)
    class_tier_summary: dict[str, dict[str, Any]] = {}
    probe_summary: dict[str, dict[str, Any]] = {}
    accepted_samples: dict[tuple[WorldClass, TierName], list[tuple[Any, Any]]] = {}

    for wc in CLASSES:
        gen = _make_world_generator(
            wc,
            horizon=horizon,
            lam=lam,
            window=window,
            disembodied=(wc == "R"),
        )
        for tier in TIERS:
            gate = SolvabilityGate()
            lg_vals: list[int] = []
            oracle_vals: list[float] = []
            random_vals: list[float] = []
            static_vals: list[float] = []
            markov_vals: list[float] = []
            rejection_counts: Counter[str] = Counter()
            total_attempts = 0
            slot_list: list[tuple[Any, Any]] = []

            for idx in range(seeds_per_tier):
                slot_stream = root.child("sweep", wc, tier, idx)
                world, channel, report = gate.sample_accepted(
                    gen,
                    slot_stream,
                    tier=tier,
                    masked_viability=True,
                    max_attempts=max_attempts,
                )
                total_attempts += report.attempts
                lg_vals.append(int(world.canonical_ast().description_length_bits()))
                oracle_vals.append(float(report.oracle_g_via))
                random_vals.append(float(report.random_g_via))
                static_vals.append(float(report.static_g_via))
                markov_vals.append(float(report.markov_g_via))
                for rej in report.rejections:
                    for code in rej.failure_codes:
                        rejection_counts[code] += 1
                slot_list.append((world, channel))

            accepted_samples[(wc, tier)] = slot_list
            key = f"{wc}/{tier}"
            class_tier_summary[key] = {
                "world_class": wc,
                "tier": tier,
                "accepted": seeds_per_tier,
                "attempted": total_attempts,
                "acceptance_rate": round(seeds_per_tier / max(total_attempts, 1), 4),
                "lg_bits_min": min(lg_vals),
                "lg_bits_median": int(_median([float(x) for x in lg_vals])),
                "lg_bits_max": max(lg_vals),
                "oracle_g_via_median": round(_median(oracle_vals), 4),
                "random_g_via_median": round(_median(random_vals), 4),
                "static_g_via_median": round(_median(static_vals), 4),
                "markov_g_via_median": round(_median(markov_vals), 4),
                "rejection_codes": dict(sorted(rejection_counts.items())),
            }

            # Probe surprise-matching calibration on stationary clones
            for fault_type in FAULTS:
                pkey = f"{wc}/{tier}/{fault_type}"
                ratios: list[float] = []
                within_count = 0
                for idx in range(min(probe_seeds_per_tier, len(slot_list))):
                    world, channel = slot_list[idx]
                    from testbed.cli import _WorldSlot

                    dummy_slot = _WorldSlot(
                        slot_id=f"{wc}_{tier}_{idx}",
                        world_class=wc,
                        tier=tier,
                        slot_idx=idx,
                        masked_viability=True,
                        primary=True,
                        disembodied=(wc == "R"),
                        world=world,
                        channel=channel,
                        gate_report=report,
                    )
                    stat_world = _make_stationary_probe_world(dummy_slot, window=window)
                    t_fault = max(window, stat_world.horizon - 3 * window)
                    fspec = BoundaryFaultSpec(
                        fault_type=fault_type,
                        t_fault=t_fault,
                        strength=0.35 if fault_type == "sensor_noise" else None,
                        latency_ticks=2,
                    )
                    probe = SelfModelProbe(
                        fspec,
                        seed_stream=root.child("probe", wc, tier, fault_type, idx),
                        window=window,
                    )
                    cal = probe.calibrate_external_shift(stat_world)
                    ratios.append(float(cal.surprise_ratio))
                    if cal.within_tolerance:
                        within_count += 1
                total_p = len(ratios)
                probe_summary[pkey] = {
                    "world_class": wc,
                    "tier": tier,
                    "fault_type": fault_type,
                    "evaluated": total_p,
                    "within_tolerance": within_count,
                    "pass_rate": round(within_count / max(total_p, 1), 4),
                    "surprise_ratio_median": round(_median(ratios), 4),
                }

    # Profile sandboxed reference agents on 1 medium-tier masked world per class
    sandbox_profile: dict[str, dict[str, Any]] = {}
    for agent_id in ("ref_random", "ref_markov_1step"):
        bundle = get_reference_agent(agent_id)
        for wc in CLASSES:
            world, channel = accepted_samples[(wc, "medium")][0]
            raw_o, raw_v = world.reset()
            spec = channel.channel_spec()
            budget = StepBudget(
                max_array_flops=5_000_000,
                max_py_ops=5_000_000,
                max_state_bits=16_000_000,
                ticks_remaining=horizon,
            )
            runner = SandboxedAgentRunner(
                bundle.archive,
                bundle.manifest,
                spec,
                entry_module=bundle.entry_module,
                init_max_array_flops=budget.max_array_flops,
                init_max_py_ops=budget.max_py_ops,
                init_max_state_bits=budget.max_state_bits,
            )
            total_flops = 0
            total_py_ops = 0
            peak_bits = 0
            t_run_start = time.perf_counter()
            terminated = False
            with runner:
                init_res = runner.init()
                if not init_res.ok:
                    terminated = True
                else:
                    total_flops = init_res.total_array_flops
                    total_py_ops = init_res.total_py_ops
                    peak_bits = init_res.peak_state_bits
                    for tick in range(horizon):
                        enc_o, enc_v, _ = channel.encode_obs(raw_o, raw_v)
                        tick_budget = StepBudget(
                            max_array_flops=budget.max_array_flops,
                            max_py_ops=budget.max_py_ops,
                            max_state_bits=budget.max_state_bits,
                            ticks_remaining=max(1, horizon - tick),
                        )
                        res = runner.step(enc_o.tolist(), enc_v.tolist(), tick_budget)
                        if not res.ok:
                            terminated = True
                            break
                        total_flops = res.total_array_flops
                        total_py_ops = res.total_py_ops
                        peak_bits = res.peak_state_bits
                        enc_a = _normalize_action(res.action, spec)
                        raw_a = channel.decode_action(enc_a)
                        raw_o, raw_v, _ = world.step(raw_a)
            step_wall_ms = (time.perf_counter() - t_run_start) * 1000.0
            sandbox_profile[f"{agent_id}/{wc}/medium"] = {
                "agent_id": agent_id,
                "world_class": wc,
                "prior_bits": bundle.archive.prior_bits,
                "array_flops": total_flops,
                "py_ops": total_py_ops,
                "peak_state_bits": peak_bits,
                "wall_ms": round(step_wall_ms, 2),
                "terminated_by_watchdog": terminated,
            }

    elapsed_s = round(time.perf_counter() - t0, 2)
    return {
        "root_seed": root_seed,
        "seeds_per_tier": seeds_per_tier,
        "probe_seeds_per_tier": probe_seeds_per_tier,
        "horizon": horizon,
        "window": window,
        "lam": lam,
        "elapsed_s": elapsed_s,
        "class_tier_summary": class_tier_summary,
        "probe_summary": probe_summary,
        "sandbox_profile": sandbox_profile,
    }


def _render_markdown(data: dict[str, Any]) -> str:
    lines: list[str] = [
        "---",
        "project: general-intelligence",
        "spec: docs/specs/2026-12-06-universal-intelligence-test-design.md",
        "---",
        "",
        "# Subsystem 2 Calibration Sweep Profile",
        "",
        f"This profile records a deterministic {data['seeds_per_tier']}-seed calibration sweep per tier across",
        f"all three world classes in masked-viability mode (`root_seed={data['root_seed']}`, `horizon={data['horizon']}`,",
        f"`window={data['window']}`, `lam={data['lam']}`, elapsed `{data['elapsed_s']}s`). Reproduce with",
        "`py scripts/calibration_sweep.py`.",
        "",
        "## Solvability Gate and Complexity Profile (15 Seeds per Tier)",
        "",
        "| Class/Tier | Accepted/Attempted | Rate | $L_g$ Median (Min-Max) | Oracle | Random | Static | Markov-1 |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for row in data["class_tier_summary"].values():
        lines.append(
            f"| {row['world_class']}/{row['tier']} | {row['accepted']}/{row['attempted']} "
            f"| {row['acceptance_rate']:.2%} | {row['lg_bits_median']} ({row['lg_bits_min']}-{row['lg_bits_max']}) "
            f"| {row['oracle_g_via_median']:.3f} | {row['random_g_via_median']:.3f} "
            f"| {row['static_g_via_median']:.3f} | {row['markov_g_via_median']:.3f} |"
        )

    # Probe summary aggregated per class/fault
    lines.extend(
        [
            "",
            "## Self-Modelling Probe Surprise Calibration",
            "",
            f"Evaluated {data['probe_seeds_per_tier']} stationary clones per world slot across every boundary fault",
            f"({len(data['probe_summary']) * data['probe_seeds_per_tier']} calibrations total; Class C tolerance",
            "10%, Classes D and R tolerance 25%).",
            "",
            "| Class/Tier/Fault | Within Tolerance | Pass Rate | Median Surprise Ratio |",
            "| --- | --- | --- | --- |",
        ]
    )
    for row in data["probe_summary"].values():
        lines.append(
            f"| {row['world_class']}/{row['tier']}/{row['fault_type']} "
            f"| {row['within_tolerance']}/{row['evaluated']} | {row['pass_rate']:.2%} "
            f"| {row['surprise_ratio_median']:.4f} |"
        )

    lines.extend(
        [
            "",
            "## Sandboxed Reference-Agent Budget Profile (Medium Tier, Masked Mode)",
            "",
            "| Agent/Class | Prior Bits | Array FLOPs | Py Ops | Peak State Bits | Wall ms | Watchdog Kill |",
            "| --- | --- | --- | --- | --- | --- | --- |",
        ]
    )
    for row in data["sandbox_profile"].values():
        lines.append(
            f"| {row['agent_id']}/{row['world_class']} | {row['prior_bits']} | {row['array_flops']} "
            f"| {row['py_ops']} | {row['peak_state_bits']} | {row['wall_ms']:.1f} "
            f"| {row['terminated_by_watchdog']} |"
        )

    lines.append("")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run Subsystem 2 multi-seed calibration sweep")
    parser.add_argument("--root-seed", type=int, default=20261208)
    parser.add_argument("--seeds", type=int, default=15)
    parser.add_argument("--probe-seeds", type=int, default=5)
    parser.add_argument("--horizon", type=int, default=300)
    parser.add_argument("--window", type=int, default=50)
    parser.add_argument("--lam", type=float, default=0.05)
    parser.add_argument("--max-attempts", type=int, default=500)
    parser.add_argument(
        "--json-out",
        type=Path,
        default=Path("docs/audits/2026-12-08-calibration-sweep.json"),
    )
    parser.add_argument(
        "--md-out",
        type=Path,
        default=Path("docs/audits/2026-12-08-calibration-sweep.md"),
    )
    args = parser.parse_args(argv)

    data = _run_sweep(
        root_seed=args.root_seed,
        seeds_per_tier=args.seeds,
        probe_seeds_per_tier=args.probe_seeds,
        horizon=args.horizon,
        window=args.window,
        lam=args.lam,
        max_attempts=args.max_attempts,
    )
    args.json_out.parent.mkdir(parents=True, exist_ok=True)
    args.json_out.write_text(
        json.dumps(data, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    args.md_out.parent.mkdir(parents=True, exist_ok=True)
    args.md_out.write_text(_render_markdown(data), encoding="utf-8")
    total_probe_pass = sum(r["within_tolerance"] for r in data["probe_summary"].values())
    total_probe_eval = sum(r["evaluated"] for r in data["probe_summary"].values())
    print(
        json.dumps(
            {
                "elapsed_s": data["elapsed_s"],
                "gated_worlds": args.seeds * len(CLASSES) * len(TIERS),
                "probe_within_tolerance": f"{total_probe_pass}/{total_probe_eval}",
                "md_out": str(args.md_out),
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
