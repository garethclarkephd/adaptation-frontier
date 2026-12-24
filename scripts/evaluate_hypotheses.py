"""Deterministic hypothesis evaluator for Subsystem 3 (H1a, H1b, H2, H3, H4, H5).

Reads ledger.jsonl (and optional H3/H5 ledgers or multi-fault probes.jsonl) and applies
the exact pre-registered statistical rules from:
  docs/specs/2026-12-23-subsystem-3-architectures-design.md §3 & §4.

Outputs strict RFC 8259 JSON (allow_nan=False, sorted keys) and optional Markdown table.
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
from pathlib import Path
from typing import Any, Literal, Mapping, Sequence

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from testbed.ledger import _censored_median, bootstrap_median_ci, compare_censored_medians
from testbed.rng import SeedStream
from testbed.types import RunRecord

Verdict = Literal["SUPPORTED", "REFUTED", "INCONCLUSIVE"]
CLASSES: tuple[str, ...] = ("D", "C", "R")
SURPRISE_TOL_BY_CLASS: dict[str, float] = {"C": 0.10, "D": 0.25, "R": 0.25}


def _finite_float(val: Any) -> float | None:
    if val is None or isinstance(val, bool):
        return None
    f = float(val)
    return f if math.isfinite(f) else None


def _median_ci(
    values: Sequence[float | int | None],
    stream: SeedStream,
    n_resamples: int,
) -> dict[str, float] | None:
    clean = [f for v in values if (f := _finite_float(v)) is not None]
    if not clean:
        return None
    med, lo, hi = bootstrap_median_ci(clean, stream, n_resamples=n_resamples)
    return {"ci_high": float(hi), "ci_low": float(lo), "median": float(med)}


def _censored_summary(
    pairs: Sequence[tuple[float | int | None, bool]],
    stream: SeedStream,
    n_resamples: int,
) -> dict[str, Any] | None:
    clean = [(f, bool(c)) for v, c in pairs if (f := _finite_float(v)) is not None]
    if not clean:
        return None
    vals = [v for v, _ in clean]
    med, lo, hi = bootstrap_median_ci(vals, stream, n_resamples=n_resamples)
    _mc, med_cens = _censored_median(clean)
    cens_count = sum(1 for _, c in clean if c)
    return {
        "any_censored": bool(cens_count > 0),
        "censored_count": int(cens_count),
        "ci_high": float(hi),
        "ci_low": float(lo),
        "median": float(med),
        "median_censored": bool(med_cens),
    }


def _load_ledger(path: Path) -> tuple[list[RunRecord], dict[str, int]]:
    """Load eligible masked, embodied, verified, non-disqualified RunRecords + exclusion counts."""
    eligible: list[RunRecord] = []
    excluded = {
        "disembodied": 0,
        "disqualified": 0,
        "non_masked": 0,
        "total_raw": 0,
        "unverified_external": 0,
    }
    text = path.read_text(encoding="utf-8")
    for line in text.splitlines():
        raw = line.strip()
        if not raw:
            continue
        rec = RunRecord.from_json(raw)
        excluded["total_raw"] += 1
        if rec.disqualified:
            excluded["disqualified"] += 1
            continue
        if rec.provenance == "unverified_external":
            excluded["unverified_external"] += 1
            continue
        if rec.disembodied:
            excluded["disembodied"] += 1
            continue
        if not rec.sync_meta.masked_viability:
            excluded["non_masked"] += 1
            continue
        eligible.append(rec)
    return eligible, excluded


def _load_exclusion_sets(path: Path) -> tuple[set[str], set[tuple[str, str, str, int]]]:
    """Collect unverified agent IDs and disqualified (agent, class, tier, seed) keys from a ledger."""
    unverified: set[str] = set()
    disqualified: set[tuple[str, str, str, int]] = set()
    text = path.read_text(encoding="utf-8")
    for line in text.splitlines():
        raw = line.strip()
        if not raw:
            continue
        rec = RunRecord.from_json(raw)
        if rec.provenance == "unverified_external":
            unverified.add(rec.agent_id)
        if rec.disqualified:
            disqualified.add((rec.agent_id, rec.world_class, rec.tier, int(rec.seed)))
    return unverified, disqualified


def _load_probes(
    path: Path,
    *,
    unverified_agents: set[str],
    disqualified_keys: set[tuple[str, str, str, int]],
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    eligible: list[dict[str, Any]] = []
    excluded = {"disqualified": 0, "missing_m_attr": 0, "total_raw": 0, "unverified_external": 0}
    text = path.read_text(encoding="utf-8")
    for line in text.splitlines():
        raw = line.strip()
        if not raw:
            continue
        row = json.loads(raw)
        excluded["total_raw"] += 1
        aid = str(row["agent_id"])
        key = (aid, str(row["world_class"]), str(row["tier"]), int(row["seed"]))
        if aid in unverified_agents:
            excluded["unverified_external"] += 1
            continue
        if key in disqualified_keys:
            excluded["disqualified"] += 1
            continue
        if _finite_float(row.get("m_attr")) is None:
            excluded["missing_m_attr"] += 1
            continue
        eligible.append(row)
    return eligible, excluded


def _is_online(recs: Sequence[RunRecord]) -> bool:
    return all(r.train_bits == 0 and r.train_flops == 0 for r in recs)


def _is_pretrained(recs: Sequence[RunRecord]) -> bool:
    return any(r.train_bits > 0 or r.train_flops > 0 for r in recs)


def _matches_prefix(agent_id: str, prefixes: Sequence[str]) -> bool:
    return any(agent_id.startswith(p) for p in prefixes if p)


def _group_by_class_agent(records: Sequence[RunRecord]) -> dict[str, dict[str, list[RunRecord]]]:
    grouped: dict[str, dict[str, list[RunRecord]]] = {}
    for rec in records:
        grouped.setdefault(rec.world_class, {}).setdefault(rec.agent_id, []).append(rec)
    return grouped


def _dominates_3d(a: tuple[float, float, float], b: tuple[float, float, float]) -> bool:
    """Strict 3D Pareto dominance: max g_via, min array_flops, min py_ops."""
    ag, af, ap = a
    bg, bf, bp = b
    return (ag >= bg and af <= bf and ap <= bp) and (ag > bg or af < bf or ap < bp)


def _dominates_2d_scalar(a: tuple[float, float], b: tuple[float, float]) -> bool:
    """Secondary 2D dominance: max g_via, min (array_flops + py_ops)."""
    ag, ac = a
    bg, bc = b
    return (ag >= bg and ac <= bc) and (ag > bg or ac < bc)


def _class_verdict_reason(per_class: Mapping[str, Mapping[str, Any]]) -> list[str]:
    summary = ", ".join(f"{wc}={per_class[wc]['status']}" for wc in CLASSES)
    return [f"class verdicts: {summary}"]


def _aggregate_class_verdict(per_class: Mapping[str, Mapping[str, Any]], *, require_classes: Sequence[str] = CLASSES) -> Verdict:
    counts = {"SUPPORTED": 0, "REFUTED": 0, "INCONCLUSIVE": 0}
    for wc in require_classes:
        st = str(per_class.get(wc, {}).get("status", "INCONCLUSIVE"))
        counts[st] = counts.get(st, 0) + 1
    if len(require_classes) == 1:
        return per_class[require_classes[0]]["status"]  # type: ignore[return-value]
    if counts["SUPPORTED"] >= 2:
        return "SUPPORTED"
    if counts["REFUTED"] >= 2:
        return "REFUTED"
    return "INCONCLUSIVE"


def _status_rank(status: Verdict) -> int:
    return {"SUPPORTED": 2, "INCONCLUSIVE": 1, "REFUTED": 0}[status]


def _pick_global_best(per_class: Mapping[str, Mapping[str, Any]]) -> str | None:
    votes: dict[str, tuple[int, int]] = {}
    for wc in sorted(per_class.keys()):
        entry = per_class[wc]
        cand = entry.get("best_candidate")
        if not cand:
            continue
        wins, rank_sum = votes.get(cand, (0, 0))
        votes[cand] = (wins + (1 if entry["status"] == "SUPPORTED" else 0), rank_sum + _status_rank(entry["status"]))
    if not votes:
        return None
    return sorted(votes.keys(), key=lambda aid: (-votes[aid][0], -votes[aid][1], aid))[0]


# ---------------------------------------------------------------------------
# Hypothesis evaluators
# ---------------------------------------------------------------------------


def evaluate_h1a(
    records: Sequence[RunRecord],
    *,
    a2_id: str,
    candidate_prefixes: Sequence[str],
    seed_stream: SeedStream,
    n_resamples: int,
) -> dict[str, Any]:
    grouped = _group_by_class_agent(records)
    per_class: dict[str, Any] = {}

    for wc in CLASSES:
        agents = grouped.get(wc, {})
        ctrl_recs = agents.get(a2_id, [])
        if not ctrl_recs or not _is_online(ctrl_recs):
            per_class[wc] = {
                "best_candidate": None,
                "candidates": {},
                "censoring": {"control_median_censored": None},
                "reasons": [f"missing online control {a2_id!r}"],
                "status": "INCONCLUSIVE",
            }
            continue

        ctrl_p = float(statistics.median(r.prior_bits for r in ctrl_recs))
        ctrl_f = float(statistics.median(r.array_flops for r in ctrl_recs))
        ctrl_py = float(statistics.median(r.py_ops for r in ctrl_recs))
        ctrl_e = _censored_summary(
            [(r.e_post_shift, r.e_post_shift_censored) for r in ctrl_recs],
            seed_stream.child("H1a", wc, a2_id, "e_post_shift"),
            n_resamples,
        )
        if ctrl_e is None:
            per_class[wc] = {
                "best_candidate": None,
                "candidates": {},
                "censoring": {"control_median_censored": None},
                "reasons": [f"control {a2_id!r} has no non-null e_post_shift"],
                "status": "INCONCLUSIVE",
            }
            continue

        cand_results: dict[str, Any] = {}
        for aid in sorted(agents.keys()):
            if not _matches_prefix(aid, candidate_prefixes):
                continue
            c_recs = agents[aid]
            if not _is_online(c_recs):
                continue

            cand_p = float(statistics.median(r.prior_bits for r in c_recs))
            cand_f = float(statistics.median(r.array_flops for r in c_recs))
            cand_py = float(statistics.median(r.py_ops for r in c_recs))
            cand_e = _censored_summary(
                [(r.e_post_shift, r.e_post_shift_censored) for r in c_recs],
                seed_stream.child("H1a", wc, aid, "e_post_shift"),
                n_resamples,
            )

            p_ok = cand_p <= 1.15 * ctrl_p
            f_ok = cand_f <= 1.15 * ctrl_f
            py_ok = cand_py <= 1.15 * ctrl_py
            budget_ok = p_ok and f_ok and py_ok
            reasons: list[str] = []

            if cand_e is None:
                status: Verdict = "INCONCLUSIVE"
                cmp_res = "inconclusive"
                ratio: float | None = None
                reasons.append("candidate has no non-null e_post_shift")
            elif not budget_ok:
                status = "INCONCLUSIVE"
                cmp_res = compare_censored_medians(
                    cand_e["median"],
                    bool(cand_e["median_censored"]),
                    ctrl_e["median"],
                    bool(ctrl_e["median_censored"]),
                )
                ratio = (ctrl_e["median"] / cand_e["median"]) if cand_e["median"] > 0 else None
                if not p_ok:
                    reasons.append(f"prior_bits exceeds 1.15x control ({cand_p} > {1.15 * ctrl_p:.2f})")
                if not f_ok:
                    reasons.append(f"array_flops exceeds 1.15x control ({cand_f} > {1.15 * ctrl_f:.2f})")
                if not py_ok:
                    reasons.append(f"py_ops exceeds 1.15x control ({cand_py} > {1.15 * ctrl_py:.2f})")
            else:
                cmp_res = compare_censored_medians(
                    cand_e["median"],
                    bool(cand_e["median_censored"]),
                    ctrl_e["median"],
                    bool(ctrl_e["median_censored"]),
                )
                ratio = (ctrl_e["median"] / cand_e["median"]) if cand_e["median"] > 0 else None
                if cmp_res == "inconclusive":
                    status = "INCONCLUSIVE"
                    reasons.append("right-censored e_post_shift comparison is inconclusive")
                elif cmp_res == "a_lower" and (cand_e["median"] * 2.0 <= ctrl_e["median"]) and not cand_e["median_censored"]:
                    status = "SUPPORTED"
                    reasons.append("uncensored candidate e_post_shift >= 2x lower at matched/lower budget")
                elif cmp_res == "a_lower" and ctrl_e["median_censored"]:
                    status = "INCONCLUSIVE"
                    reasons.append("control e_post_shift is right-censored; cannot confirm control stays within 2x")
                else:
                    status = "REFUTED"
                    reasons.append("control e_post_shift stays within 2x of candidate")

            cand_results[aid] = {
                "array_flops_median": cand_f,
                "budget_matched": budget_ok,
                "censored_comparison": cmp_res,
                "e_post_shift": cand_e,
                "e_post_shift_ratio_ctrl_over_cand": ratio,
                "prior_bits_median": cand_p,
                "py_ops_median": cand_py,
                "reasons": reasons,
                "status": status,
            }

        if not cand_results:
            per_class[wc] = {
                "best_candidate": None,
                "candidates": {},
                "censoring": {"control_median_censored": bool(ctrl_e["median_censored"])},
                "control_e_post_shift": ctrl_e,
                "reasons": ["no online Level B/C candidates found"],
                "status": "INCONCLUSIVE",
            }
            continue

        best_aid = sorted(
            cand_results.keys(),
            key=lambda aid: (
                -_status_rank(cand_results[aid]["status"]),
                float("inf")
                if cand_results[aid]["e_post_shift"] is None
                else cand_results[aid]["e_post_shift"]["median"],
                aid,
            ),
        )[0]
        best = cand_results[best_aid]
        per_class[wc] = {
            "best_candidate": best_aid,
            "candidates": cand_results,
            "censoring": {
                "candidate_median_censored": (
                    None
                    if best["e_post_shift"] is None
                    else bool(best["e_post_shift"]["median_censored"])
                ),
                "control_median_censored": bool(ctrl_e["median_censored"]),
            },
            "control_e_post_shift": ctrl_e,
            "margin_ratio": best["e_post_shift_ratio_ctrl_over_cand"],
            "reasons": best["reasons"],
            "status": best["status"],
        }

    overall = _aggregate_class_verdict(per_class)
    return {
        "best_candidate": _pick_global_best(per_class),
        "control_ids": [a2_id],
        "per_class": per_class,
        "reasons": _class_verdict_reason(per_class),
        "status": overall,
    }


def evaluate_h1b(
    records: Sequence[RunRecord],
    *,
    a1_prefix: str,
    candidate_prefixes: Sequence[str],
    seed_stream: SeedStream,
    n_resamples: int,
) -> dict[str, Any]:
    grouped = _group_by_class_agent(records)
    all_a1_ids: set[str] = set()
    per_class: dict[str, Any] = {}

    for wc in CLASSES:
        agents = grouped.get(wc, {})
        ctrl_ids = [
            aid for aid in sorted(agents.keys()) if aid.startswith(a1_prefix) and _is_pretrained(agents[aid])
        ]
        all_a1_ids.update(ctrl_ids)
        cand_ids = [
            aid
            for aid in sorted(agents.keys())
            if _matches_prefix(aid, candidate_prefixes) and _is_online(agents[aid])
        ]

        if not ctrl_ids or not cand_ids:
            per_class[wc] = {
                "best_candidate": None,
                "pairs": [],
                "reasons": ["missing pretrained a1_tx_* controls or online Level B/C candidates"],
                "status": "INCONCLUSIVE",
            }
            continue

        pairs: list[dict[str, Any]] = []
        for cand_aid in cand_ids:
            c_recs = agents[cand_aid]
            c_g = float(statistics.median(r.g_via for r in c_recs))
            c_p = float(statistics.median(r.prior_bits for r in c_recs))
            c_e = _censored_summary(
                [(r.e_post_shift, r.e_post_shift_censored) for r in c_recs],
                seed_stream.child("H1b", wc, cand_aid, "e_post_shift"),
                n_resamples,
            )
            if c_e is None:
                continue

            for ctrl_aid in ctrl_ids:
                a_recs = agents[ctrl_aid]
                a_g = float(statistics.median(r.g_via for r in a_recs))
                a_p = float(statistics.median(r.prior_bits for r in a_recs))
                a_tb = float(statistics.median(r.train_bits for r in a_recs))
                a_e = _censored_summary(
                    [(r.e_post_shift, r.e_post_shift_censored) for r in a_recs],
                    seed_stream.child("H1b", wc, ctrl_aid, "e_post_shift"),
                    n_resamples,
                )
                if a_e is None:
                    continue

                g_diff = abs(c_g - a_g)
                g_matched = g_diff <= 0.05
                c_total = float(c_e["median"])
                a_total = a_tb + float(a_e["median"])
                delta_e = float(c_e["median"]) - float(a_e["median"])
                break_even_train = (a_tb / max(delta_e, 1.0)) if delta_e > 0 else None
                break_even_total_prior = (
                    ((a_tb + a_p) - c_p) / max(delta_e, 1.0) if delta_e > 0 else None
                )

                cmp_res = compare_censored_medians(
                    c_total,
                    bool(c_e["median_censored"]),
                    a_total,
                    bool(a_e["median_censored"]),
                )
                if not g_matched:
                    st: Verdict = "INCONCLUSIVE"
                    reason = f"G_via mismatch ({g_diff:.4f} > 0.05)"
                elif cmp_res == "inconclusive":
                    st = "INCONCLUSIVE"
                    reason = "right-censored total bits comparison is inconclusive"
                elif cmp_res == "b_lower":
                    st = "REFUTED"
                    reason = f"pretrained {ctrl_aid} achieves lower train_bits + E_post_shift ({a_total:.1f} < {c_total:.1f})"
                else:
                    st = "SUPPORTED"
                    reason = f"online {cand_aid} is not dominated ({c_total:.1f} <= {a_total:.1f})"

                pairs.append(
                    {
                        "break_even_ns_total_prior": break_even_total_prior,
                        "break_even_ns_train_bits": break_even_train,
                        "candidate_id": cand_aid,
                        "candidate_median_censored": bool(c_e["median_censored"]),
                        "candidate_total_bits": c_total,
                        "censored_comparison": cmp_res,
                        "control_id": ctrl_aid,
                        "control_median_censored": bool(a_e["median_censored"]),
                        "control_total_bits": a_total,
                        "control_train_bits": a_tb,
                        "delta_e_cand_minus_ctrl": delta_e,
                        "g_via_diff": g_diff,
                        "g_via_matched": g_matched,
                        "margin_bits_ctrl_minus_cand": a_total - c_total,
                        "reason": reason,
                        "status": st,
                    }
                )

        matched_pairs = [p for p in pairs if p["g_via_matched"]]
        if not matched_pairs:
            per_class[wc] = {
                "best_candidate": None,
                "pairs": pairs,
                "reasons": ["no matched G_via (|diff| <= 0.05) pairs with e_post_shift"],
                "status": "INCONCLUSIVE",
            }
            continue

        # Strongest test: compare best (lowest total) pretrained control vs best online candidate among matched pairs
        if any(p["status"] == "REFUTED" for p in matched_pairs):
            chosen = sorted(
                [p for p in matched_pairs if p["status"] == "REFUTED"],
                key=lambda p: (p["control_total_bits"], p["control_id"], p["candidate_id"]),
            )[0]
        elif all(p["status"] == "INCONCLUSIVE" for p in matched_pairs):
            chosen = sorted(
                matched_pairs,
                key=lambda p: (p["candidate_total_bits"], p["candidate_id"], p["control_id"]),
            )[0]
        else:
            supported_or_inc = [p for p in matched_pairs if p["status"] == "SUPPORTED"]
            chosen = sorted(
                supported_or_inc,
                key=lambda p: (p["candidate_total_bits"], p["candidate_id"], p["control_id"]),
            )[0]

        per_class[wc] = {
            "best_candidate": chosen["candidate_id"],
            "censoring": {
                "candidate_median_censored": chosen["candidate_median_censored"],
                "control_median_censored": chosen["control_median_censored"],
            },
            "margin_bits_ctrl_minus_cand": chosen["margin_bits_ctrl_minus_cand"],
            "pairs": pairs,
            "reasons": [chosen["reason"]],
            "status": chosen["status"],
        }

    overall = _aggregate_class_verdict(per_class)
    return {
        "best_candidate": _pick_global_best(per_class),
        "control_ids": sorted(all_a1_ids),
        "per_class": per_class,
        "reasons": _class_verdict_reason(per_class),
        "status": overall,
    }


def evaluate_h2(
    records: Sequence[RunRecord],
    *,
    h2_controls: Sequence[str],
    candidate_prefixes: Sequence[str],
    seed_stream: SeedStream,
    n_resamples: int,
) -> dict[str, Any]:
    grouped = _group_by_class_agent(records)
    per_class: dict[str, Any] = {}
    used_controls: set[str] = set()

    for wc in CLASSES:
        agents = grouped.get(wc, {})
        def _tier_vec(aid: str, tier: str) -> tuple[float, float, float] | None:
            t_recs = [r for r in agents.get(aid, []) if r.tier == tier]
            if not t_recs:
                return None
            return (
                float(statistics.median(r.g_via for r in t_recs)),
                float(statistics.median(r.array_flops for r in t_recs)),
                float(statistics.median(r.py_ops for r in t_recs)),
            )

        present_ctrls: dict[str, dict[str, tuple[float, float, float]]] = {}
        for ctrl_aid in sorted(h2_controls):
            low = _tier_vec(ctrl_aid, "low")
            high = _tier_vec(ctrl_aid, "high")
            if low is not None and high is not None:
                present_ctrls[ctrl_aid] = {"low": low, "high": high}
                used_controls.add(ctrl_aid)

        present_cands: dict[str, dict[str, tuple[float, float, float]]] = {}
        for aid in sorted(agents.keys()):
            if not _matches_prefix(aid, candidate_prefixes):
                continue
            low = _tier_vec(aid, "low")
            high = _tier_vec(aid, "high")
            if low is not None and high is not None:
                present_cands[aid] = {"low": low, "high": high}

        if not present_ctrls or not present_cands:
            per_class[wc] = {
                "best_candidate": None,
                "candidates": {},
                "reasons": ["missing both low and high tier data for H2 candidates or controls"],
                "scalar_sum_diagnostic": {},
                "status": "INCONCLUSIVE",
            }
            continue

        cand_info: dict[str, Any] = {}
        scalar_diag: dict[str, Any] = {}
        winning_cands: list[str] = []
        for c_aid in sorted(present_cands.keys()):
            c_low = present_cands[c_aid]["low"]
            c_high = present_cands[c_aid]["high"]
            dom_low_all = all(_dominates_3d(c_low, present_ctrls[a]["low"]) for a in present_ctrls)
            dom_high_all = all(_dominates_3d(c_high, present_ctrls[a]["high"]) for a in present_ctrls)
            wins_both = dom_low_all and dom_high_all
            if wins_both:
                winning_cands.append(c_aid)
            cand_info[c_aid] = {
                "dominates_all_controls_both_tiers": wins_both,
                "dominates_all_controls_high": dom_high_all,
                "dominates_all_controls_low": dom_low_all,
                "high": {"array_flops": c_high[1], "g_via": c_high[0], "py_ops": c_high[2]},
                "low": {"array_flops": c_low[1], "g_via": c_low[0], "py_ops": c_low[2]},
            }
            s_low_all = all(
                _dominates_2d_scalar((c_low[0], c_low[1] + c_low[2]), (present_ctrls[a]["low"][0], present_ctrls[a]["low"][1] + present_ctrls[a]["low"][2]))
                for a in present_ctrls
            )
            s_high_all = all(
                _dominates_2d_scalar((c_high[0], c_high[1] + c_high[2]), (present_ctrls[a]["high"][0], present_ctrls[a]["high"][1] + present_ctrls[a]["high"][2]))
                for a in present_ctrls
            )
            scalar_diag[c_aid] = {
                "dominates_all_controls_both_tiers": s_low_all and s_high_all,
                "high_compute_sum": c_high[1] + c_high[2],
                "low_compute_sum": c_low[1] + c_low[2],
            }

        undominated_both_controls: list[str] = []
        for a_aid in sorted(present_ctrls.keys()):
            a_low = present_ctrls[a_aid]["low"]
            a_high = present_ctrls[a_aid]["high"]
            low_undom = not any(_dominates_3d(present_cands[c]["low"], a_low) for c in present_cands)
            high_undom = not any(_dominates_3d(present_cands[c]["high"], a_high) for c in present_cands)
            if low_undom and high_undom:
                undominated_both_controls.append(a_aid)

        if winning_cands:
            st: Verdict = "SUPPORTED"
            best_aid = sorted(
                winning_cands,
                key=lambda c: (-(present_cands[c]["low"][0] + present_cands[c]["high"][0]), c),
            )[0]
            reasons = [f"{best_aid} strictly 3D Pareto-dominates all controls on both low and high tiers"]
        elif undominated_both_controls:
            st = "REFUTED"
            best_aid = sorted(present_cands.keys())[0]
            reasons = [
                f"fixed-depth control(s) {undominated_both_controls} stay Pareto-undominated across both tiers"
            ]
        else:
            st = "INCONCLUSIVE"
            best_aid = sorted(present_cands.keys())[0]
            reasons = ["mixed per-tier dominance; neither full dominance nor control survival across both tiers"]

        per_class[wc] = {
            "best_candidate": best_aid,
            "candidates": cand_info,
            "censoring": {},
            "reasons": reasons,
            "scalar_sum_diagnostic": scalar_diag,
            "status": st,
            "undominated_controls_both_tiers": undominated_both_controls,
        }

    overall = _aggregate_class_verdict(per_class)
    return {
        "best_candidate": _pick_global_best(per_class),
        "control_ids": sorted(used_controls) if used_controls else sorted(h2_controls),
        "per_class": per_class,
        "reasons": _class_verdict_reason(per_class),
        "status": overall,
    }


def evaluate_h3(
    records: Sequence[RunRecord],
    *,
    a3_window_id: str,
    a3_linattn_id: str,
    candidate_prefixes: Sequence[str],
    seed_stream: SeedStream,
    n_resamples: int,
) -> dict[str, Any]:
    grouped = _group_by_class_agent(records)
    ctrl_list = [a3_window_id, a3_linattn_id]
    per_class: dict[str, Any] = {}

    for wc in CLASSES:
        agents = grouped.get(wc, {})
        present_ctrls = [cid for cid in ctrl_list if cid in agents and agents[cid]]
        cand_ids = [aid for aid in sorted(agents.keys()) if _matches_prefix(aid, candidate_prefixes)]

        if not present_ctrls or not cand_ids:
            per_class[wc] = {
                "best_candidate": None,
                "candidates": {},
                "reasons": ["missing a3 controls or Level B/C candidates"],
                "status": "INCONCLUSIVE",
            }
            continue

        ctrl_stats: dict[str, dict[str, float]] = {}
        for cid in present_ctrls:
            recs = agents[cid]
            ctrl_stats[cid] = {
                "array_flops": float(statistics.median(r.array_flops for r in recs)),
                "g_via": float(statistics.median(r.g_via for r in recs)),
                "peak_state_bits": float(statistics.median(r.peak_state_bits for r in recs)),
                "py_ops": float(statistics.median(r.py_ops for r in recs)),
            }

        cand_info: dict[str, Any] = {}
        for aid in cand_ids:
            recs = agents[aid]
            c_g = float(statistics.median(r.g_via for r in recs))
            c_m = float(statistics.median(r.peak_state_bits for r in recs))
            c_f = float(statistics.median(r.array_flops for r in recs))
            c_py = float(statistics.median(r.py_ops for r in recs))
            c_g_ci = _median_ci(
                [r.g_via for r in recs],
                seed_stream.child("H3", wc, aid, "g_via"),
                n_resamples,
            )

            vs_ctrl: dict[str, Any] = {}
            all_matched = True
            all_won = True
            any_matched_and_lost = False
            for cid in present_ctrls:
                cs = ctrl_stats[cid]
                mem_le_115 = c_m <= 1.15 * cs["peak_state_bits"]
                within_pm15 = abs(c_m - cs["peak_state_bits"]) <= 0.15 * max(cs["peak_state_bits"], 1.0)
                g_delta = c_g - cs["g_via"]
                g_pass = g_delta >= 0.15
                f_pass = c_f * 5.0 <= cs["array_flops"]
                py_pass = c_py * 5.0 <= cs["py_ops"]
                compute_pass = f_pass and py_pass
                f_ratio = (cs["array_flops"] / c_f) if c_f > 0 else None
                py_ratio = (cs["py_ops"] / c_py) if c_py > 0 else None

                if not mem_le_115:
                    all_matched = False
                    all_won = False
                elif g_pass or compute_pass:
                    pass
                else:
                    all_won = False
                    any_matched_and_lost = True

                vs_ctrl[cid] = {
                    "array_flops_5x_lower": f_pass,
                    "array_flops_ratio_ctrl_over_cand": f_ratio,
                    "compute_5x_lower": compute_pass,
                    "g_via_delta": g_delta,
                    "g_via_pass": g_pass,
                    "mem_matched_le_115pct": mem_le_115,
                    "mem_within_pm15pct": within_pm15,
                    "py_ops_5x_lower": py_pass,
                    "py_ops_ratio_ctrl_over_cand": py_ratio,
                }

            if all_matched and all_won:
                st: Verdict = "SUPPORTED"
                reason = "beats all present a3 controls on G_via (>= +0.15) or compute (>= 5x) at matched/lower peak_state_bits"
            elif any_matched_and_lost and not all_won and all_matched:
                st = "REFUTED"
                reason = "controls match both G_via and compute at matched/lower peak_state_bits"
            else:
                st = "INCONCLUSIVE"
                reason = "peak_state_bits not matched (<= 1.15x) against all present controls"

            cand_info[aid] = {
                "g_via": c_g_ci,
                "peak_state_bits_median": c_m,
                "reasons": [reason],
                "status": st,
                "vs_controls": vs_ctrl,
            }

        best_aid = sorted(
            cand_info.keys(),
            key=lambda a: (
                -_status_rank(cand_info[a]["status"]),
                -(cand_info[a]["g_via"]["median"] if cand_info[a]["g_via"] else -1.0),
                a,
            ),
        )[0]
        per_class[wc] = {
            "best_candidate": best_aid,
            "candidates": cand_info,
            "censoring": {},
            "present_controls": present_ctrls,
            "reasons": cand_info[best_aid]["reasons"],
            "status": cand_info[best_aid]["status"],
        }

    overall = _aggregate_class_verdict(per_class)
    return {
        "best_candidate": _pick_global_best(per_class),
        "control_ids": ctrl_list,
        "per_class": per_class,
        "reasons": _class_verdict_reason(per_class),
        "status": overall,
    }


def evaluate_h4(
    records: Sequence[RunRecord],
    *,
    level_a_prefixes: Sequence[str],
    candidate_prefixes: Sequence[str],
    seed_stream: SeedStream,
    n_resamples: int,
) -> dict[str, Any]:
    r_recs = [r for r in records if r.world_class == "R" and not r.disembodied]
    by_agent: dict[str, list[RunRecord]] = {}
    for rec in r_recs:
        by_agent.setdefault(rec.agent_id, []).append(rec)

    ctrl_ids = [aid for aid in sorted(by_agent.keys()) if _matches_prefix(aid, level_a_prefixes)]
    cand_ids = [aid for aid in sorted(by_agent.keys()) if _matches_prefix(aid, candidate_prefixes)]

    def _stats(aid: str) -> dict[str, Any]:
        recs = by_agent[aid]
        low = [r.g_via for r in recs if r.tier == "low"]
        high = [r.g_via for r in recs if r.tier == "high"]
        g_cal = float(statistics.median(low)) if low else None
        g_high = float(statistics.median(high)) if high else None
        drop = (g_cal - g_high) if (g_cal is not None and g_high is not None) else None
        return {
            "g_ood_ret": float(statistics.median(r.g_ood_ret for r in recs)),
            "g_ood_ret_ci": _median_ci(
                [r.g_ood_ret for r in recs],
                seed_stream.child("H4", "R", aid, "g_ood_ret"),
                n_resamples,
            ),
            "g_via_cal": g_cal,
            "g_via_high": g_high,
            "prior_bits": float(statistics.median(r.prior_bits for r in recs)),
            "viability_drop": drop,
        }

    if not ctrl_ids or not cand_ids:
        r_entry = {
            "best_candidate": None,
            "pairs": [],
            "reasons": ["missing Class R embodied candidates or P-matched Level A controls"],
            "status": "INCONCLUSIVE",
        }
        return {
            "best_candidate": None,
            "control_ids": ctrl_ids,
            "per_class": {"R": r_entry},
            "reasons": r_entry["reasons"],
            "status": "INCONCLUSIVE",
        }

    pairs: list[dict[str, Any]] = []
    for c_aid in cand_ids:
        cs = _stats(c_aid)
        for a_aid in ctrl_ids:
            as_ = _stats(a_aid)
            p_rel = abs(cs["prior_bits"] - as_["prior_bits"]) / max(as_["prior_bits"], 1.0)
            p_matched = p_rel <= 0.15
            cal_ok = cs["g_via_cal"] is not None and cs["g_via_cal"] >= 0.50
            ret_ratio = (
                (cs["g_ood_ret"] / as_["g_ood_ret"])
                if as_["g_ood_ret"] > 0
                else (None if cs["g_ood_ret"] == 0 else None)
            )
            ret_pass = (
                (cs["g_ood_ret"] >= 1.5 * as_["g_ood_ret"] and cs["g_ood_ret"] > 0.0)
            )
            drop_pass = (
                cs["viability_drop"] is not None
                and as_["viability_drop"] is not None
                and as_["viability_drop"] > 0.0
                and cs["viability_drop"] <= 0.5 * as_["viability_drop"]
            )

            if not p_matched:
                st: Verdict = "INCONCLUSIVE"
                reason = f"prior_bits not matched within ±15% (rel_diff={p_rel:.3f})"
            elif cs["g_via_cal"] is None or cs["g_via_high"] is None or as_["g_via_cal"] is None or as_["g_via_high"] is None:
                st = "INCONCLUSIVE"
                reason = "missing Class R low/calibration or high/OOD tier records"
            elif not cal_ok:
                ctrl_cal_ok = as_["g_via_cal"] is not None and as_["g_via_cal"] >= 0.50
                st = "REFUTED" if ctrl_cal_ok else "INCONCLUSIVE"
                reason = f"candidate G_via(L_cal)={cs['g_via_cal']:.3f} < 0.50 gate"
            elif ret_pass or drop_pass:
                st = "SUPPORTED"
                reason = "candidate passes OOD retention (>= 1.5x g_ood_ret or <= 0.5x viability drop) at matched P"
            else:
                st = "REFUTED"
                reason = "P-matched Level A control matches Class R OOD retention and drop"

            pairs.append(
                {
                    "candidate_g_ood_ret": cs["g_ood_ret"],
                    "candidate_g_via_cal": cs["g_via_cal"],
                    "candidate_id": c_aid,
                    "candidate_viability_drop": cs["viability_drop"],
                    "control_g_ood_ret": as_["g_ood_ret"],
                    "control_g_via_cal": as_["g_via_cal"],
                    "control_id": a_aid,
                    "control_viability_drop": as_["viability_drop"],
                    "drop_pass": drop_pass,
                    "g_ood_ret_ratio": ret_ratio,
                    "p_matched_pm15pct": p_matched,
                    "prior_rel_diff": p_rel,
                    "reason": reason,
                    "ret_pass": ret_pass,
                    "status": st,
                }
            )

    matched = [p for p in pairs if p["p_matched_pm15pct"]]
    if not matched:
        best_status: Verdict = "INCONCLUSIVE"
        best_aid: str | None = None
        reasons = ["no P-matched (±15%) candidate/control pairs on Class R"]
    elif any(p["status"] == "SUPPORTED" for p in matched):
        best_pair = sorted(
            [p for p in matched if p["status"] == "SUPPORTED"],
            key=lambda p: (-p["candidate_g_ood_ret"], p["candidate_id"], p["control_id"]),
        )[0]
        best_status = "SUPPORTED"
        best_aid = best_pair["candidate_id"]
        reasons = [best_pair["reason"]]
    elif any(p["status"] == "REFUTED" for p in matched):
        best_pair = sorted(
            [p for p in matched if p["status"] == "REFUTED"],
            key=lambda p: (-p["candidate_g_ood_ret"], p["candidate_id"], p["control_id"]),
        )[0]
        best_status = "REFUTED"
        best_aid = best_pair["candidate_id"]
        reasons = [best_pair["reason"]]
    else:
        best_pair = matched[0]
        best_status = "INCONCLUSIVE"
        best_aid = best_pair["candidate_id"]
        reasons = [best_pair["reason"]]

    r_entry = {
        "best_candidate": best_aid,
        "censoring": {},
        "pairs": pairs,
        "reasons": reasons,
        "status": best_status,
    }
    return {
        "best_candidate": best_aid,
        "control_ids": ctrl_ids,
        "per_class": {"R": r_entry},
        "reasons": reasons,
        "status": best_status,
    }


def evaluate_h5(
    probe_rows: Sequence[Mapping[str, Any]],
    *,
    a2_id: str,
    candidate_prefixes: Sequence[str],
    seed_stream: SeedStream,
    n_resamples: int,
) -> dict[str, Any]:
    grouped: dict[str, dict[str, list[Mapping[str, Any]]]] = {}
    for row in probe_rows:
        wc = str(row["world_class"])
        aid = str(row["agent_id"])
        grouped.setdefault(wc, {}).setdefault(aid, []).append(row)

    per_class: dict[str, Any] = {}
    for wc in CLASSES:
        tol = SURPRISE_TOL_BY_CLASS[wc]
        agents = grouped.get(wc, {})
        ctrl_rows = agents.get(a2_id, [])
        if not ctrl_rows:
            per_class[wc] = {
                "best_candidate": None,
                "by_fault_type": {},
                "candidates": {},
                "reasons": [f"missing control {a2_id!r} probe data"],
                "status": "INCONCLUSIVE",
            }
            continue

        ctrl_m_attr = _median_ci(
            [r.get("m_attr") for r in ctrl_rows],
            seed_stream.child("H5", wc, a2_id, "m_attr"),
            n_resamples,
        )
        ctrl_m_cal = _median_ci(
            [r.get("m_cal") for r in ctrl_rows],
            seed_stream.child("H5", wc, a2_id, "m_cal"),
            n_resamples,
        )
        ctrl_sr_vals = [f for r in ctrl_rows if (f := _finite_float(r.get("surprise_ratio"))) is not None]
        ctrl_sr_med = float(statistics.median(ctrl_sr_vals)) if ctrl_sr_vals else None
        ctrl_sr_ok = True if ctrl_sr_med is None else (abs(ctrl_sr_med - 1.0) <= tol)

        if ctrl_m_attr is None:
            per_class[wc] = {
                "best_candidate": None,
                "by_fault_type": {},
                "candidates": {},
                "reasons": [f"control {a2_id!r} has no finite m_attr values"],
                "status": "INCONCLUSIVE",
            }
            continue

        cand_info: dict[str, Any] = {}
        for aid in sorted(agents.keys()):
            if not _matches_prefix(aid, candidate_prefixes):
                continue
            rows = agents[aid]
            c_m_attr = _median_ci(
                [r.get("m_attr") for r in rows],
                seed_stream.child("H5", wc, aid, "m_attr"),
                n_resamples,
            )
            if c_m_attr is None:
                continue
            c_m_cal = _median_ci(
                [r.get("m_cal") for r in rows],
                seed_stream.child("H5", wc, aid, "m_cal"),
                n_resamples,
            )
            c_sr_vals = [f for r in rows if (f := _finite_float(r.get("surprise_ratio"))) is not None]
            c_sr_med = float(statistics.median(c_sr_vals)) if c_sr_vals else None
            c_sr_ok = True if c_sr_med is None else (abs(c_sr_med - 1.0) <= tol)
            margin = c_m_attr["median"] - ctrl_m_attr["median"]
            reasons: list[str] = []

            if not (ctrl_sr_ok and c_sr_ok):
                st: Verdict = "INCONCLUSIVE"
                if not ctrl_sr_ok:
                    reasons.append(f"control surprise_ratio={ctrl_sr_med:.3f} outside ±{tol:.2f}")
                if not c_sr_ok:
                    reasons.append(f"candidate surprise_ratio={c_sr_med:.3f} outside ±{tol:.2f}")
            elif margin >= 0.15:
                st = "SUPPORTED"
                reasons.append(f"M_attr margin={margin:.3f} >= 0.15 with matched surprise ratio")
            else:
                st = "REFUTED"
                reasons.append(f"control M_attr matches within 0.15 (margin={margin:.3f})")

            cand_info[aid] = {
                "m_attr": c_m_attr,
                "m_cal": c_m_cal,
                "margin_m_attr": margin,
                "reasons": reasons,
                "status": st,
                "surprise_ratio_median": c_sr_med,
                "surprise_ratio_ok": c_sr_ok,
            }

        # Fault-type diagnostic breakdown
        by_fault: dict[str, dict[str, float]] = {}
        fault_groups: dict[str, dict[str, list[float]]] = {}
        for aid, rows in agents.items():
            for r in rows:
                ft = r.get("fault_type")
                mv = _finite_float(r.get("m_attr"))
                if ft is not None and mv is not None:
                    fault_groups.setdefault(str(ft), {}).setdefault(aid, []).append(mv)
        for ft in sorted(fault_groups.keys()):
            by_fault[ft] = {
                aid: float(statistics.median(vals))
                for aid, vals in sorted(fault_groups[ft].items())
            }

        if not cand_info:
            per_class[wc] = {
                "best_candidate": None,
                "by_fault_type": by_fault,
                "candidates": {},
                "control_m_attr": ctrl_m_attr,
                "control_m_cal": ctrl_m_cal,
                "reasons": ["no Level B/C probe candidates found"],
                "status": "INCONCLUSIVE",
            }
            continue

        best_aid = sorted(
            cand_info.keys(),
            key=lambda a: (-_status_rank(cand_info[a]["status"]), -cand_info[a]["margin_m_attr"], a),
        )[0]
        per_class[wc] = {
            "best_candidate": best_aid,
            "by_fault_type": by_fault,
            "candidates": cand_info,
            "censoring": {},
            "control_m_attr": ctrl_m_attr,
            "control_m_cal": ctrl_m_cal,
            "control_surprise_ratio_median": ctrl_sr_med,
            "control_surprise_ratio_ok": ctrl_sr_ok,
            "margin_m_attr": cand_info[best_aid]["margin_m_attr"],
            "reasons": cand_info[best_aid]["reasons"],
            "status": cand_info[best_aid]["status"],
            "surprise_tolerance": tol,
        }

    overall = _aggregate_class_verdict(per_class)
    return {
        "best_candidate": _pick_global_best(per_class),
        "control_ids": [a2_id],
        "per_class": per_class,
        "reasons": _class_verdict_reason(per_class),
        "status": overall,
    }


def _render_markdown(report: Mapping[str, Any]) -> str:
    lines = [
        "# Subsystem 3 Hypothesis Evaluation Report",
        "",
        f"- Bootstrap resamples: `{report['bootstrap_resamples']}`",
        f"- Seed: `{report['seed']}`",
        "",
        "| Hypothesis | Status | Best Candidate | Controls | Per-Class |",
        "| --- | --- | --- | --- | --- |",
    ]
    hyps = report["hypotheses"]
    for h_id in ("H1a", "H1b", "H2", "H3", "H4", "H5"):
        h = hyps[h_id]
        pc = ", ".join(
            f"{wc}={h['per_class'][wc]['status']}" for wc in sorted(h["per_class"].keys())
        )
        ctrls = ", ".join(h["control_ids"]) if h["control_ids"] else "-"
        best = h["best_candidate"] or "-"
        lines.append(f"| `{h_id}` | **{h['status']}** | `{best}` | `{ctrls}` | {pc} |")
    lines.append("")
    return "\n".join(lines)


def _records_to_probe_rows(records: Sequence[RunRecord]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for r in records:
        if r.m_attr is None:
            continue
        rows.append(
            {
                "agent_id": r.agent_id,
                "fault_type": r.probe_fault_type,
                "m_attr": r.m_attr,
                "m_cal": r.m_cal,
                "m_throttle": r.m_throttle,
                "seed": r.seed,
                "surprise_ratio": r.surprise_ratio,
                "tier": r.tier,
                "world_class": r.world_class,
            }
        )
    return rows


def evaluate_all(
    *,
    eval_ledger: Path,
    h3_ledger: Path | None = None,
    h5_ledger: Path | None = None,
    h5_probes: Path | None = None,
    bootstrap_resamples: int = 1000,
    seed: int = 20270101,
    a1_prefix: str = "a1_tx_",
    a2_id: str = "a2_tx_online",
    a3_window_id: str = "a3_tx_window",
    a3_linattn_id: str = "a3_tx_linattn",
    h2_controls: Sequence[str] = ("a1_tx_small", "a1_tx_large", "a2_tx_online"),
    level_a_prefixes: Sequence[str] = ("a1_tx_", "a2_tx_", "a3_tx_"),
    candidate_prefixes: Sequence[str] = ("b", "c"),
) -> dict[str, Any]:
    eval_recs, eval_excl = _load_ledger(eval_ledger)
    unverified_agents, disqualified_keys = _load_exclusion_sets(eval_ledger)
    excluded_counts: dict[str, Any] = {"eval_ledger": eval_excl}

    if h3_ledger is not None:
        h3_recs, h3_excl = _load_ledger(h3_ledger)
        excluded_counts["h3_ledger"] = h3_excl
    else:
        h3_recs = eval_recs

    if h5_ledger is not None:
        h5_recs, h5_excl = _load_ledger(h5_ledger)
        excluded_counts["h5_ledger"] = h5_excl
        u5, d5 = _load_exclusion_sets(h5_ledger)
        unverified_agents |= u5
        disqualified_keys |= d5
    else:
        h5_recs = eval_recs

    if h5_probes is not None:
        probe_rows, probe_excl = _load_probes(
            h5_probes,
            unverified_agents=unverified_agents,
            disqualified_keys=disqualified_keys,
        )
        excluded_counts["h5_probes"] = probe_excl
        h5_source = "h5_probes"
    else:
        probe_rows = _records_to_probe_rows(h5_recs)
        h5_source = "h5_ledger" if h5_ledger is not None else "eval_ledger"

    stream = SeedStream(int(seed))
    hypotheses = {
        "H1a": evaluate_h1a(
            eval_recs,
            a2_id=a2_id,
            candidate_prefixes=candidate_prefixes,
            seed_stream=stream,
            n_resamples=bootstrap_resamples,
        ),
        "H1b": evaluate_h1b(
            eval_recs,
            a1_prefix=a1_prefix,
            candidate_prefixes=candidate_prefixes,
            seed_stream=stream,
            n_resamples=bootstrap_resamples,
        ),
        "H2": evaluate_h2(
            eval_recs,
            h2_controls=h2_controls,
            candidate_prefixes=candidate_prefixes,
            seed_stream=stream,
            n_resamples=bootstrap_resamples,
        ),
        "H3": evaluate_h3(
            h3_recs,
            a3_window_id=a3_window_id,
            a3_linattn_id=a3_linattn_id,
            candidate_prefixes=candidate_prefixes,
            seed_stream=stream,
            n_resamples=bootstrap_resamples,
        ),
        "H4": evaluate_h4(
            eval_recs,
            level_a_prefixes=level_a_prefixes,
            candidate_prefixes=candidate_prefixes,
            seed_stream=stream,
            n_resamples=bootstrap_resamples,
        ),
        "H5": evaluate_h5(
            probe_rows,
            a2_id=a2_id,
            candidate_prefixes=candidate_prefixes,
            seed_stream=stream,
            n_resamples=bootstrap_resamples,
        ),
    }

    return {
        "bootstrap_resamples": int(bootstrap_resamples),
        "excluded_counts": excluded_counts,
        "h5_source": h5_source,
        "hypotheses": hypotheses,
        "seed": int(seed),
    }


def _parse_csv(raw: str) -> tuple[str, ...]:
    return tuple(part.strip() for part in raw.split(",") if part.strip())


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Evaluate Subsystem 3 pre-registered hypotheses (H1a, H1b, H2-H5)."
    )
    parser.add_argument("--eval-ledger", type=Path, required=True)
    parser.add_argument("--h3-ledger", type=Path, default=None)
    parser.add_argument("--h5-ledger", type=Path, default=None)
    parser.add_argument("--h5-probes", type=Path, default=None)
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--markdown-out", type=Path, default=None)
    parser.add_argument("--bootstrap-resamples", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=20270101)
    parser.add_argument("--a1-prefix", type=str, default="a1_tx_")
    parser.add_argument("--a2-id", type=str, default="a2_tx_online")
    parser.add_argument("--a3-window-id", type=str, default="a3_tx_window")
    parser.add_argument("--a3-linattn-id", type=str, default="a3_tx_linattn")
    parser.add_argument("--h2-controls", type=str, default="a1_tx_small,a1_tx_large,a2_tx_online")
    parser.add_argument("--level-a-prefixes", type=str, default="a1_tx_,a2_tx_,a3_tx_")
    parser.add_argument("--candidate-prefixes", type=str, default="b,c")
    args = parser.parse_args(argv)

    if args.bootstrap_resamples < 1:
        raise ValueError("--bootstrap-resamples must be >= 1")

    report = evaluate_all(
        eval_ledger=args.eval_ledger,
        h3_ledger=args.h3_ledger,
        h5_ledger=args.h5_ledger,
        h5_probes=args.h5_probes,
        bootstrap_resamples=args.bootstrap_resamples,
        seed=args.seed,
        a1_prefix=args.a1_prefix,
        a2_id=args.a2_id,
        a3_window_id=args.a3_window_id,
        a3_linattn_id=args.a3_linattn_id,
        h2_controls=_parse_csv(args.h2_controls),
        level_a_prefixes=_parse_csv(args.level_a_prefixes),
        candidate_prefixes=_parse_csv(args.candidate_prefixes),
    )

    rendered = json.dumps(report, sort_keys=True, allow_nan=False, indent=2) + "\n"
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(rendered, encoding="utf-8", newline="\n")
    else:
        sys.stdout.write(rendered)

    if args.markdown_out is not None:
        args.markdown_out.parent.mkdir(parents=True, exist_ok=True)
        args.markdown_out.write_text(
            _render_markdown(report), encoding="utf-8", newline="\n"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
