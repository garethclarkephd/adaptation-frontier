---
project: general-intelligence
spec: docs/specs/2026-12-06-universal-intelligence-test-design.md
---

# Subsystem 2 Implementation Plan: Non-Anthropocentric Testbed

## Goal

Build the deterministic Python testbed under `testbed/` implementing `ChannelProtocol`, orthogonal world generators
(Classes D, C, and R), automated solvability filtering, `SelfModelProbe`, `ResourceLedger`, and sandboxed agent
execution, satisfying all eight binding audit requirements (`AR-1` through `AR-8`).

- **Specification:** `docs/specs/2026-12-06-universal-intelligence-test-design.md`
- **Anti-Circularity Audit:** `docs/audits/2026-12-06-anti-circularity-audit.md`
- **Verify commands:** `py -m pytest -q` and `py -m testbed.cli --config configs/smoke.json --out runs/smoke`

---

### Task 1: Project Packaging, Core Schemas, and Deterministic RNG

**Depends on:** none
**Files:**
- Create: `pyproject.toml`, `testbed/__init__.py`, `testbed/types.py`, `testbed/rng.py`
- Test: `tests/test_types_and_rng.py`

Define base dependencies (`numpy`, `cbor2`, `zstandard`, `pytest`) with `torch` as an optional extra (`[torch]`) in
`pyproject.toml`. Define immutable schemas in `testbed/types.py`: `ChannelSpec`, `TickInput`, `StepBudget`,
`ViabilitySpec`, `CanonicalWorldAST`, `WorldInstance`, external `AgentManifest`, canonical zero-mtime tar `S0Archive`
loader (unpacked to `MappingProxyType[str, bytes]`), deterministic `RunRecord` (`ledger.jsonl`), non-deterministic
`TelemetryRecord` (`telemetry.jsonl` for `wall_ms` and OS RSS), `ParetoPoint`, and `SynchronousTickMetadata` (`AR-1`).
Build `testbed/rng.py:SeedStream` for reproducible, collision-free substreams from a root seed.

- [x] Write failing test `tests/test_types_and_rng.py::test_seed_stream_determinism_and_schema_roundtrip` asserting
  identical substreams across runs, canonical CBOR + pinned zstd (`level=3, threads=1`) $L_g$ encoding, zero-mtime
  tar `S0Archive` unpacking without runtime file reads, and JSON round-trips for `RunRecord` and `TelemetryRecord`.
- [x] Implement `pyproject.toml`, `testbed/__init__.py`, `testbed/types.py`, and `testbed/rng.py`.
- [x] Run `py -m pytest tests/test_types_and_rng.py -q` and confirm all tests pass.

---

### Task 2: Unlabelled Channel Protocol and Masked-Viability Wrapper

**Depends on:** T1
**Files:**
- Create: `testbed/channel.py`
- Test: `tests/test_channel.py`

Implement `testbed/channel.py:ChannelProtocol` wrapping observations and actions. For discrete worlds, apply seeded
bijections $\pi_{\mathcal{O}}$ and $\pi_{\mathcal{A}}$. For continuous worlds, generate a Mezzadri-sign-normalized
Haar-uniform rotation $Q \in O(d)$ (`Q *= sign(diag(R))`, zero signs mapped to `+1`) plus per-channel affine offset
and scale (`AR-2`). Quantize observations to fixed precision $b_{\text{ch}}$ (`AR-6`). Support standard interoceptive
mode and masked-viability mode (`AR-3`), multiplexing `v_t` into `o_t` *before* applying $Q$ or $\pi_{\mathcal{O}}$,
stripping `B` and `k` from `ChannelSpec`, and passing only a 1-bit `in_bounds` scalar in the `v_t` slot. For
Classes D and R, clip each `v_t` coordinate to `ViabilitySpec.v_range`, quantize it to $2^{b_v}$ levels ($b_v = 8$)
as symbols of a reserved sub-alphabet $\mathcal{O}_v$, place them by a seeded per-family position permutation
$\sigma$ (seeded per-tick offsets for variable-length Class R), and apply $\pi_{\mathcal{O}}$ over
$\mathcal{O} \cup \mathcal{O}_v$ (spec Section 2).

- [x] Write failing test `tests/test_channel.py::test_orthogonal_rotation_bijection_and_masked_viability` asserting
  exact discrete inverse recovery, Haar orthogonality $Q^T Q = I$ within $10^{-10}$ with positive diagonal signs on
  `R`, fixed precision $b_{\text{ch}}$, pre-rotation multiplexing with stripped `B`/`k` in masked mode, and for
  discrete masked mode a disjoint $\mathcal{O}_v$, $2^{b_v}$ quantization levels, seeded $\sigma$ placement that
  varies across families, and bit counts of $\lceil \log_2 |\mathcal{O} \cup \mathcal{O}_v| \rceil$ per symbol.
- [x] Implement `testbed/channel.py:ChannelProtocol` and `testbed/channel.py:ChannelCodec`.
- [x] Run `py -m pytest tests/test_channel.py -q` and confirm all tests pass.

---

### Task 3: Class D — Discrete Causal Automata World Generator

**Depends on:** T1
**Files:**
- Create: `testbed/worlds/__init__.py`, `testbed/worlds/base.py`, `testbed/worlds/class_d.py`
- Test: `tests/test_class_d.py`

Define `testbed/worlds/base.py:WorldBase` (including `canonical_ast() -> CanonicalWorldAST` and outside-$B$ initial
state setup) and `LawOracle` (`oracle_action()` and $\epsilon$-smoothed `one_step_log_loss(eps=1e-4)`). Per spec
Section 3, `LawOracle` knows the laws, shift schedule and channel transforms but observes only through the quantized
(optionally masked) channel and filters latent state from it. Implement
`testbed/worlds/class_d.py:DiscreteAutomataFamily` generating finite-state transducers and graph-local boolean
circuits across low, medium, and high $L_g$ tiers (pinned CBOR + zstd bits), with $\lambda$-triggered transition
shifts and homeostatic viability bounds $B$.

- [x] Write failing test `tests/test_class_d.py::test_class_d_determinism_regime_shift_and_oracle` asserting identical
  trajectories per seed, strictly increasing CBOR-zstd $L_g$ across tiers, finite $\epsilon$-smoothed oracle log-loss
  after $\lambda$-shifts, outside-$B$ initialization, and $G_{\text{via}} \ge 0.90$ for `LawOracle`.
- [x] Implement `testbed/worlds/base.py` and `testbed/worlds/class_d.py`.
- [x] Run `py -m pytest tests/test_class_d.py -q` and confirm all tests pass.

---

### Task 4: Class C — Continuous Dynamical Control World Generator

**Depends on:** T1
**Files:**
- Create: `testbed/worlds/class_c.py`
- Test: `tests/test_class_c.py`

Implement `testbed/worlds/class_c.py:ContinuousControlFamily` generating coupled nonlinear difference systems with
inertia, Gaussian noise, mandatory observation-to-action lag $\Delta t \ge 1$ (`AR-1`), destabilizing initial states
outside $B$, $\lambda$-triggered dynamics shifts, and `CanonicalWorldAST` serialization. Provide a stabilizing
`LawOracle` controller driven by a seeded fixed-budget particle filter over channel observations, with
`one_step_log_loss()` computed exactly from the filter's Gaussian-mixture predictive.

- [x] Write failing test `tests/test_class_c.py::test_class_c_lag_viability_and_oracle` asserting nonzero lag response
  ($\Delta t \ge 1$), non-diagonal coupling matrices, bounded trajectories under `LawOracle` ($G_{\text{via}} \ge 0.90$),
  outside-$B$ starts, and divergence under zero control.
- [x] Implement `testbed/worlds/class_c.py`.
- [x] Run `py -m pytest tests/test_class_c.py -q` and confirm all tests pass.

---

### Task 5: Class R — Compositional Relational World Generator

**Depends on:** T1
**Files:**
- Create: `testbed/worlds/class_r.py`
- Test: `tests/test_class_r.py`

Implement `testbed/worlds/class_r.py:RelationalRewriteFamily` generating typed entity-graph rewrite worlds whose
medium and high $L_g$ tiers compose base primitives into unseen combinations at evaluation time, serialized via
`CanonicalWorldAST`. Include a disembodied-limit preset ($k = 1$, formulated as discrete target-action classification
where `v_t` tracks rolling accuracy over $W = 20$ ticks against survival floor $0.75$ under $(\pi_{\mathcal{O}},
\pi_{\mathcal{A}})$), plus `LawOracle` and $\epsilon$-smoothed `one_step_log_loss()`.

- [x] Write failing test `tests/test_class_r.py::test_class_r_composition_tiers_and_oracle` asserting disjoint composed
  rule signatures between calibration and held-out tiers, valid $k = 1$ classification scoring under channel
  permutations, and $G_{\text{via}} \ge 0.90$ for `LawOracle`.
- [x] Implement `testbed/worlds/class_r.py`.
- [x] Run `py -m pytest tests/test_class_r.py -q` and confirm all tests pass.

---

### Task 6: Automated Solvability Gate and Floor Baselines

**Depends on:** T2, T3, T4, T5
**Files:**
- Create: `testbed/gate.py`
- Test: `tests/test_solvability_gate.py`

Implement `testbed/gate.py:SolvabilityGate` running `LawOracle` and three floor baselines *through* `ChannelProtocol`
(including $b_{\text{ch}}$ quantization, $Q$/$\pi$ transforms, and masked mode) with a deterministic cap of
`max_attempts = 500` draws per slot. Implement `UniformRandomPolicy`, `MemorylessStaticPolicy` (best constant action
over a 64-candidate Sobol/grid search for Class C), and `MarkovOneStepBaseline` (tabular for D/R; online ridge/kNN
1-step regression for Class C). Reject instances unless `oracle >= 0.90`, `random <= 0.25`, `static <= 0.25`, and
`markov_1step <= 0.40` on medium and high tiers; log rejection codes and per-tier acceptance rates across all tiers.

- [x] Write failing test `tests/test_solvability_gate.py::test_gate_accepts_nontrivial_and_rejects_trivial_worlds`
  asserting acceptance of valid channel-wrapped worlds across all three classes (standard and masked modes), rejection
  of 1-step Markov-solvable and quantization-broken fixtures, and clean termination at `max_attempts`.
- [x] Implement `testbed/gate.py`.
- [x] Run `py -m pytest tests/test_solvability_gate.py -q` and confirm all tests pass.

---

### Task 7: Operational Self-Modelling Probe and Paired-Control Evaluator

**Depends on:** T2, T3, T4, T5
**Files:**
- Create: `testbed/probes.py`
- Test: `tests/test_self_model_probe.py`

Implement `testbed/probes.py:SelfModelProbe`, `PairedControlEvaluator`, and a separate unmatched `ComputeStressProbe`
(`M_throttle` for `r_t` throttling). Support three surprise-matched boundary faults (sensor noise, partial actuator
permutation, latency shift), tuning external world-shift intensity to match the boundary fault's pre-fault `LawOracle`
10-tick $\epsilon$-smoothed $\Delta \mathcal{L}_{\text{oracle}}$ within $\pm 10\%$ (Class C) or $\pm 25\%$ (Classes
D/R), logging `surprise_ratio`. Compute closed-form $M_{\text{attr}} \in [0, 1]$ from paired `(T_rec, G_post)` ratios
and $M_{\text{cal}} \in [0, 1]$ from `LawOracle` Bayesian information gain over the latent fault variable, logging
optional `report_uncertainty` Brier/ECE separately as `U_ece`.

- [x] Write failing test `tests/test_self_model_probe.py::test_surprise_matched_paired_faults_and_attribution`
  asserting finite $\epsilon$-smoothed $\Delta \mathcal{L}_{\text{oracle}}$ within class tolerance bands,
  $M_{\text{attr}} \approx 0.5$ for fault-blind policies versus $> 0.7$ for boundary-aware diagnostic policies,
  zero reward for random action noise in $M_{\text{cal}}$, and separate `M_throttle` reporting.
- [x] Implement `testbed/probes.py`.
- [x] Run `py -m pytest tests/test_self_model_probe.py -q` and confirm all tests pass.

---

### Task 8: Resource Ledger, Prior Verifier, Metering, and Windows Sandbox

**Depends on:** T1, T2
**Files:**
- Create: `testbed/ledger.py`, `testbed/metering.py`, `testbed/sandbox.py`
- Test: `tests/test_ledger_and_sandbox.py`

Implement `testbed/ledger.py:PriorVerifier` (pinned `ZstdCompressor(level=3, threads=1)` bits $P$ over canonical
zero-mtime tar $S_0$ storing normalized Python ASTs and weights, external `manifest.json` SHA-256 verification per
`AR-5`) and `ResourceLedger` computing closed-form `(G_via, G_ood_ret, T_rec, d_B)`, dual `(E_raw, E_zstd)` gated
strictly to $t \ge W - 1$ ($W = 50$, non-converged $E = +\infty$), and `E_post_shift` right-censored at the next
shift like `T_rec` with a `recovered` flag (`AR-6`). Enforce
`ASTImportGuard` paired with a runtime `sys.meta_path` whitelist, stripped `__builtins__`, approved primitive
facades restricting free imports strictly to elementary array allocation, arithmetic, matmul, FFT, and RNG while
billing `torch.autograd` and high-level `linalg` solvers inside $S_0$ (`AR-4`), and `agents/` vs `testbed/worlds/`
isolation (`AR-7`). Implement `testbed/metering.py` measuring `(array_flops, py_ops, peak_state_bits)` via
ufunc/`TorchDispatchMode` wrappers, `sys.monitoring`/`sys.settrace` bytecode counting, and serialized state +
`tracemalloc` delta + metered array bytes. Implement Windows 11 `SandboxedAgentRunner` using Win32 Job Objects
(`ctypes` `CreateJobObjectW` memory/process-tree caps), worker `sys.addaudithook` (blocking `socket`, post-init
`open`, `subprocess`), pinned `PYTHONHASHSEED=0` and single-threaded BLAS env vars, terminating the episode with
worst-case remaining ticks on watchdog kill.

- [x] Write failing test `tests/test_ledger_and_sandbox.py::test_prior_hash_import_guard_dual_experience_and_watchdogs`
  asserting external manifest digest checks, canonical AST normalization invariance for $P$, runtime bypass blocks
  (`importlib`, `__import__`, `exec`, `torch.autograd`, `numpy.linalg.solve`, `torch.nn` via AST/meta_path without
  requiring `torch` installed, `testbed.worlds`), dual `(array_flops, py_ops)` metering on NumPy and pure-Python
  loops, $t \ge W - 1$ convergence, right-censored `E_post_shift` and `T_rec` with matching `recovered` flags, and Win32 Job Object + audit-hook enforcement ending the
  episode on overrun.
- [x] Implement `testbed/ledger.py`, `testbed/metering.py`, and `testbed/sandbox.py`.
- [x] Run `py -m pytest tests/test_ledger_and_sandbox.py -q` and confirm all tests pass.

---

### Task 9: Production CLI Runner, Smoke Config, and End-to-End Audit Suite

**Depends on:** T6, T7, T8
**Files:**
- Create: `testbed/reference_agents.py`, `testbed/cli.py`, `configs/smoke.json`
- Test: `tests/test_e2e_audit_gates.py`

Wire the production pipeline in `testbed/cli.py:run_suite`: load JSON suite config, sample seeded worlds across all
three classes (masked-viability mode as primary evaluation track plus standard interoceptive diagnostic mode), filter
via `SolvabilityGate`, wrap through `ChannelProtocol`, execute sandboxed reference agents (`testbed/reference_agents.py`)
under `SelfModelProbe` and `ComputeStressProbe`, and emit deterministic `ledger.jsonl` and `pareto.json`
(median-over-seeds 4D projections excluding hardware timing) alongside non-deterministic `telemetry.jsonl` (`wall_ms`,
OS RSS) and `SynchronousTickMetadata`.

- [x] Write failing integration test `tests/test_e2e_audit_gates.py::test_e2e_config_to_pareto_ledger_and_audit_gates`
  invoking `testbed/cli.py:run_suite` twice on `configs/smoke.json` and asserting end-to-end compliance with `AR-1`
  through `AR-8`, byte-identical `ledger.jsonl` and `pareto.json` across both runs, and separate `telemetry.jsonl`.
- [x] Implement `testbed/reference_agents.py`, `testbed/cli.py`, and `configs/smoke.json`.
- [x] Run `py -m pytest -q` and `py -m testbed.cli --config configs/smoke.json --out runs/smoke`, confirming zero
  test failures and clean audit pass output.

---

## Integration Verification and Deferrals

- **Final verification:** Run `py -m pytest -q` across all 9 test modules, run `py -m testbed.cli --config configs/smoke.json --out runs/smoke_a` and `runs/smoke_b` to confirm byte-identical `ledger.jsonl` and `pareto.json` determinism, and update `docs/audits/2026-12-06-anti-circularity-audit.md` status from `CONDITIONAL PASS` to `PASS` once `AR-1` through `AR-8` tests pass.
- **Explicitly deferred to Subsystem 3:** All Level A (causal decoder transformer `A1` and test-time-adapted `A2`),
  Level B (state-space, predictive coding, adaptive-compute, energy-based), and Level C (MDL program synthesis, active
  inference, causal planner) agent implementations under `agents/`, plus pre-registered `H1a`, `H1b`, and `H2`
  through `H5` statistical evaluation scripts under `derivation/`.
