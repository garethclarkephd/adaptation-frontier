---
project: general-intelligence
subsystem: 3
spec: docs/specs/2026-12-23-subsystem-3-architectures-design.md
audit: docs/audits/2026-12-06-anti-circularity-audit.md
---

# Subsystem 3 Testbed Prep Plan (Minimal Pre-Wave 2 Patches)

## Goal

Close the exact Subsystem 2 testbed gaps identified in the Wave 1 contract audit so Wave 2 Level A, B, and C agents
can load cleanly from `agents/`, unpack binary weights safely under `AR-4`, run multi-seed / multi-fault probes (`H5`),
run disjoint `calibration` vs. `held_out` splits (`AC-4`), and emit full hypothesis-ready statistics — **without**
changing world generator distributions, channel transforms, or breaking any of the 39 existing tests.

- **Design Spec:** `docs/specs/2026-12-23-subsystem-3-architectures-design.md`
- **Verify commands:**
  - `py -m pytest -q`
  - `py -m testbed.cli --config configs/smoke.json --out runs/smoke` (confirm byte-identical replay on `ledger.jsonl` and `pareto.json`, zero regressions on `AR-1`–`AR-8`)

---

### Task 1: External `agents/` Bundle Loader in `testbed/cli.py`

**Depends on:** none  
**Files:**
- Modify: `testbed/cli.py` (around lines 641-645, 720-750, 1391-1425)
- Test: `tests/test_cli_agent_loader.py`

Today `testbed/cli.py:723` hardcodes `[get_reference_agent(aid) for aid in agent_ids]`. Add:
- Optional `--agents-dir <path>` CLI flag and optional `"agents_dir"` / `"external_agents"` config entries.
- Helper `_load_agent_bundle(agent_dir: Path) -> ReferenceAgentBundle` that reads `manifest.json` (`AgentManifest`), packs `*.py` + `*.bin` (excluding `train.py` and `__pycache__`) via `S0Archive.pack(...)` (or loads a pre-packed `s0.tar` when present so `manifest.s0_sha256` matches byte-for-byte!), verifies SHA-256 via `PriorVerifier`, and runs `ASTImportGuard.validate_archive(...)`.
- Preserve existing behavior for reference agents (`ref_random`, `ref_static`, `ref_markov_1step`).

- [ ] Write failing test loading a minimal dummy agent directory (with `agent.py` + `manifest.json` + optional `weights.bin`) via `run_suite(...)` and confirming SHA-256 verification and sandboxed execution.
- [ ] Implement `_load_agent_bundle` and CLI `--agents-dir` / config support.
- [ ] Verify `tests/test_cli_agent_loader.py` passes and `configs/smoke.json` stays unchanged.

---

### Task 2: Minimal Safe Read-Only Codec & NumPy Facade Additions (`AR-4`)

**Depends on:** none  
**Files:**
- Modify: `testbed/sandbox.py` (`APPROVED_STDLIB_MODULES`, `SANCTIONED_NUMPY_EXPORTS`, facade wiring around lines 51-71, 148-246, 801-835)
- Test: `tests/test_ledger_and_sandbox.py`

Pretrained Level A/B agents cannot decode `weights.bin` without boilerplate bit-twiddling today because `struct` and
`np.frombuffer` are blocked, and several standard elementwise/comparison helpers are missing from the facade.
- Expose a **read-only** `struct` facade (`unpack`, `unpack_from`, `iter_unpack`, `calcsize` only — no `pack`/buffers/file I/O).
- Add safe read-only `frombuffer` (copying to immutable-backed/metered `MeteredArrayProxy`, no writable alias to raw bytes) and missing safe exports to `SANCTIONED_NUMPY_EXPORTS`: `argpartition`, `median`, `isnan`, `isfinite`, `isinf`, `nan_to_num`, `equal`, `not_equal`, `less`, `greater`, `less_equal`, `greater_equal`, `remainder`, `negative`, `positive`, `logical_and`, `logical_or`, `logical_not`, `tanh`, `sinh`, `cosh`, `arctan2`, `einsum_path` (no `linalg` solvers, no `torch`, no `io`, no `pickle`, no `open`!).
- Ensure `_run_ar4_negative_ast_probes()` continues rejecting `numpy.linalg.solve`, `importlib`, `exec`, `open`, `socket`, `torch.autograd`, `torch.nn`, `testbed.worlds`.

- [ ] Write failing tests verifying read-only `struct.unpack` + `np.frombuffer` weight decoding inside the sandbox while confirming `struct.Struct` bypasses, `np.load`, `open`, `pickle`, and `linalg` stay blocked.
- [ ] Update `testbed/sandbox.py` facade and `SANCTIONED_NUMPY_EXPORTS`.
- [ ] Run `py -m pytest tests/test_ledger_and_sandbox.py -q`.

---

### Task 3: Disembodied Tagging, `AR-5` Segregation, and `init()` Watchdog Classification

**Depends on:** none  
**Files:**
- Modify: `testbed/types.py` (`RunRecord`, lines 287-328), `testbed/cli.py` (lines 344-351, 986-1017, 1132-1161), `testbed/ledger.py` (lines 749-850)
- Test: `tests/test_e2e_audit_gates.py`

Fix three silent correctness bugs before multi-agent Subsystem 3 evaluations:
1. Add optional `disembodied: bool = False`, `provenance: ProvenanceTag = "verified_in_repo"`, and `split: str = "unspecified"` (plus optional `probe_fault_type: str | None = None`) fields to `RunRecord` (keep defaults so old JSONL parsers stay compatible).
2. Exclude `r.disembodied == True` records from embodied Class R `per_class_summaries` and `ParetoFrontier`, emitting them under a dedicated `"R_disembodied"` summary key instead.
3. Separate **segregated `unverified_external` agents** from `AR-5` failure: `AR-5` verifies every agent's SHA-256 integrity and confirms `unverified_external` agents are excluded from primary Pareto frontiers (rather than forcing `exit 1` when an audit explicitly tests an external checkpoint).
4. In `cli.py:344-351`, mirror `step()`'s classification (`cli.py:362-370`): set `disqualified=True` only when `init_res.disqualified` is True (sandbox/audit/prior violations), not when `init()` hits a budget/timeout/memory watchdog cap.

- [ ] Write failing tests covering: disembodied Class R isolation in `pareto.json`, `unverified_external` segregation with `AR-5` passing, and `init()` budget kill setting `terminated_by_watchdog` without falsely setting `disqualified=True`.
- [ ] Implement edits in `types.py`, `cli.py`, and `ledger.py`.
- [ ] Run `py -m pytest tests/test_e2e_audit_gates.py -q`.

---

### Task 4: Disjoint Seed Splits (`AC-4`) and Multi-Seed / Multi-Fault Probes (`H5`)

**Depends on:** T3  
**Files:**
- Modify: `testbed/cli.py` (config parsing lines 648-721, probe gating lines 854-860)
- Test: `tests/test_cli_splits_and_probes.py`

- Add optional config fields:
  - `"split": "calibration" | "held_out" | "smoke"` (recorded on every `RunRecord` and in `pareto.json`).
  - `"disjoint_from_seeds": [int, ...]` — `run_suite` raises `ValueError` if `seed` matches any forbidden root seed (enforcing `pretrain_seed != calibration_seed != held_out_seed`).
  - `probes.all_slots: bool = false` (removes hardcoded `slot.slot_idx == 0` when `true` so `H5` runs across all seeds).
  - `probes.fault_types: list[FaultType]` (optional; runs every listed fault type across every probed class/slot rather than one fault type per class).
  - Optional `"world_schedule": {"mode": "random" | "recurrent", "revert_after_shifts": int}` hook (strictly for `configs/subsystem3_h3.json` so `H3` tests regime recurrence across gaps $> W_{\text{ctx}}$ without changing default `random` shift worlds).

- [ ] Write failing tests for: seed-overlap rejection, `all_slots=True` running probes on `slot_idx >= 1`, multi-fault `probes.fault_types`, and recurrent-shift schedule check.
- [ ] Implement config parsing and loop wiring in `testbed/cli.py`.
- [ ] Verify all new tests and existing `tests/test_self_model_probe.py` pass.

---

### Task 5: Full-Metric Bootstrap Summaries & `scripts/evaluate_hypotheses.py`

**Depends on:** T3, T4  
**Files:**
- Modify: `testbed/ledger.py` (`_build_track_class_summaries`, lines 749-850)
- Create: `scripts/evaluate_hypotheses.py`
- Test: `tests/test_evaluate_hypotheses.py`

Extend `_build_track_class_summaries()` to emit 95% bootstrap CIs (per class **and** per tier!) for `e_raw`, `e_zstd`,
`e_post_shift` (with censored count / `any_censored` flag), `t_rec` (with censored count), `g_ood_ret`, `m_attr`,
`m_cal`, `m_throttle`, `peak_state_bits`, and `prior_bits` alongside existing `g_via`, `d_b`, `array_flops`, `py_ops`.

Create `scripts/evaluate_hypotheses.py` (deterministic CLI reading `--eval-ledger`, optional `--h3-ledger`, optional
`--h5-ledger`, `--out <report.json|md>`) that evaluates `H1a`, `H1b`, `H2`, `H3`, `H4`, `H5` strictly against the
pre-registered thresholds in `docs/specs/2026-12-23-subsystem-3-architectures-design.md` §4 using
`compare_censored_medians` (`testbed/ledger.py:32-55`), outputting `SUPPORTED`, `REFUTED`, or `INCONCLUSIVE` with
exact numerical margins and 95% CIs.

- [ ] Write failing unit test with synthetic `ledger.jsonl` fixtures testing `SUPPORTED`, `REFUTED`, and right-censored `INCONCLUSIVE` verdicts for `H1a`, `H1b`, `H2`, `H3`, `H4`, and `H5`.
- [ ] Implement expanded summaries in `testbed/ledger.py` and `scripts/evaluate_hypotheses.py`.
- [ ] Run `py -m pytest tests/test_evaluate_hypotheses.py -q`.

---

### Task 6: Per-Tick `PeakStateMeter` Performance Optimization (Optional Fast-Path)

**Depends on:** none (can run in parallel with T1–T5 if needed, or after profiling `a1_tx_small` on calibration seeds)  
**Files:**
- Modify: `testbed/metering.py` (lines 940-995)
- Test: `tests/test_ledger_and_sandbox.py`

Today `PeakStateMeter.end_window()` calls `canonical_serialized_state_bytes(state)` on **every single tick**, which will
slow persistent-weight Level A/B agents dramatically at `T = 460–512`.
- Add a byte-exact fast estimator cache or skip re-serializing unchanged immutable byte/array buffers (keyed strictly by object identity **within a single step** only when the buffer is read-only `writeable == False`, falling back to full canonical CBOR serialization whenever mutable or changed).
- Must produce **byte-identical** `peak_state_bits` compared to the uncached baseline on every test case!

- [ ] Write failing equivalence test asserting identical `peak_state_bits` with fast-path vs. reference CBOR walk on both static read-only weights and mutated arrays.
- [ ] Implement read-only buffer caching in `testbed/metering.py`.
- [ ] Benchmark wall-time improvement on `py scripts/calibration_sweep.py` or a 512-tick synthetic agent.

---

### Verification Gate (Before Launching Wave 2)

- [ ] `py -m pytest -q` passes with zero warnings.
- [ ] `py -m testbed.cli --config configs/smoke.json --out runs/smoke_a` and `--out runs/smoke_b` produce byte-identical `ledger.jsonl` and `pareto.json` with `AR-1`–`AR-8` all `passed: true`.
- [ ] One smoke test loads a dummy external agent from disk via `--agents-dir`, decodes a `weights.bin` buffer via `struct.unpack`/`np.frombuffer`, and runs `scripts/evaluate_hypotheses.py` cleanly.
