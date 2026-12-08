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

### Task 1: Project Packaging, Core Schemas, Canonical CBOR, and Deterministic RNG

**Depends on:** none
**Files:**
- Create: `pyproject.toml`, `testbed/__init__.py`, `testbed/types.py`, `testbed/cbor.py`, `testbed/rng.py`
- Test: `tests/test_types_and_rng.py`

Define base dependencies (`numpy`, `pytest`, targeting Python 3.14 stdlib `compression.zstd`) with `torch` as an
optional extra (`[torch]`) in `pyproject.toml`. Implement a minimal RFC 8949 canonical CBOR encoder in
`testbed/cbor.py` (zero external CBOR dependency). Define immutable schemas in `testbed/types.py`: `ChannelSpec`,
`TickInput`, `StepBudget`, `ViabilitySpec` (with `bound_type: Literal["interval", "lower_floor"]` and $u_j > l_j$),
`CanonicalWorldAST`, `WorldInstance`, external `AgentManifest`, `S0Archive` (`pack()` emitting canonical executable
UTF-8 `.py` via `ast.unparse` under Python 3.14 into a sorted zero-mtime tar unpacked to
`MappingProxyType[str, bytes]`), strict RFC 8259 (`allow_nan=False`) `RunRecord` (`ledger.jsonl`, JSON `null` for
non-converged `E`/`E_post_shift` and $\lambda = 0$ `T_rec`), `TelemetryRecord` (`telemetry.jsonl`), `ParetoPoint`,
and `SynchronousTickMetadata` (`AR-1`). Build `testbed/rng.py:SeedStream` for reproducible substreams.

- [ ] Write failing test `tests/test_types_and_rng.py::test_seed_stream_determinism_and_schema_roundtrip` asserting
  identical substreams across runs, canonical CBOR + stdlib `compression.zstd` (`level=3`) $L_g$ encoding,
  `S0Archive.pack()` comment-stripped executable `.py` determinism and SHA-256 identity, and strict `allow_nan=False`
  JSON round-trips for `RunRecord` and `TelemetryRecord`.
- [ ] Implement `pyproject.toml`, `testbed/__init__.py`, `testbed/cbor.py`, `testbed/types.py`, and `testbed/rng.py`.
- [ ] Run `py -m pytest tests/test_types_and_rng.py -q` and confirm all tests pass.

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
mode and masked-viability mode (`AR-3`): on discrete Classes D and R, quantize each $v_{t,j}$ into $\mathcal{O}$-symbols,
append to `o_t`, and apply both seeded position permutation $\sigma_{\text{pos}}$ and symbol bijection $\pi_{\mathcal{O}}$;
on continuous Class C, affine-normalize `o_t` and `v_t` *before* applying $Q \in O(d + k)$ so 16-bit quantization
preserves `v_t`; across all classes strip `B` and `k` from `ChannelSpec` and pass only a 1-bit `in_bounds` scalar in
the `v_t` slot (counting $+1$ raw bit per tick in `E`).

- [ ] Write failing test `tests/test_channel.py::test_orthogonal_rotation_bijection_and_masked_viability` asserting
  exact discrete inverse recovery, Haar orthogonality $Q^T Q = I$ within $10^{-10}$ with positive `diag(R)`, fixed
  precision $b_{\text{ch}}$, discrete $\sigma_{\text{pos}}$ + $\pi_{\mathcal{O}}$ masking, continuous pre-$Q$
  affine normalization on `d + k` dims, and stripped `B`/`k` with 1-bit `in_bounds`.
- [ ] Implement `testbed/channel.py:ChannelProtocol` and `testbed/channel.py:ChannelCodec`.
- [ ] Run `py -m pytest tests/test_channel.py -q` and confirm all tests pass.

---

### Task 3: Class D — Discrete Causal Automata World Generator

**Depends on:** T1
**Files:**
- Create: `testbed/worlds/__init__.py`, `testbed/worlds/base.py`, `testbed/worlds/class_d.py`
- Test: `tests/test_class_d.py`

Define `testbed/worlds/base.py:WorldBase` (including `canonical_ast() -> CanonicalWorldAST`, outside-$B$ starts, and
shift scheduling enforcing minimum spacing $\ge 2W$ with zero shifts in the final $2W$ ticks) and `LawOracle`
(`oracle_action()` and $\epsilon$-smoothed `one_step_log_loss(eps=1e-4)` evaluated in raw $d$-dim space). Implement
`testbed/worlds/class_d.py:DiscreteAutomataFamily` generating finite-state transducers and graph-local boolean
circuits across low, medium, and high $L_g$ tiers (pinned CBOR + zstd bits), with $\lambda$-triggered transition
shifts and `interval` viability bounds $B$.

- [ ] Write failing test `tests/test_class_d.py::test_class_d_determinism_regime_shift_and_oracle` asserting identical
  trajectories per seed, strictly increasing CBOR-zstd $L_g$ across tiers, minimum $2W$ shift spacing with quiet final
  $2W$ tail, finite $\epsilon$-smoothed oracle log-loss, outside-$B$ starts, and $G_{\text{via}} \ge 0.90$ for `LawOracle`.
- [ ] Implement `testbed/worlds/base.py` and `testbed/worlds/class_d.py`.
- [ ] Run `py -m pytest tests/test_class_d.py -q` and confirm all tests pass.

---

### Task 4: Class C — Continuous Dynamical Control World Generator

**Depends on:** T1
**Files:**
- Create: `testbed/worlds/class_c.py`
- Test: `tests/test_class_c.py`

Implement `testbed/worlds/class_c.py:ContinuousControlFamily` generating coupled nonlinear difference systems with
inertia, Gaussian noise, mandatory observation-to-action lag $\Delta t \ge 1$ (`AR-1`), destabilizing initial states
outside $B$, $\lambda$-triggered dynamics shifts obeying $2W$ spacing, and `CanonicalWorldAST` serialization. Provide
a stabilizing `LawOracle` controller and exact raw $d$-dim Gaussian `one_step_log_loss()`.

- [ ] Write failing test `tests/test_class_c.py::test_class_c_lag_viability_and_oracle` asserting nonzero lag response
  ($\Delta t \ge 1$), non-diagonal coupling matrices, bounded trajectories under `LawOracle` ($G_{\text{via}} \ge 0.90$),
  outside-$B$ starts, and divergence under zero control.
- [ ] Implement `testbed/worlds/class_c.py`.
- [ ] Run `py -m pytest tests/test_class_c.py -q` and confirm all tests pass.

---

### Task 5: Class R — Compositional Relational World Generator

**Depends on:** T1
**Files:**
- Create: `testbed/worlds/class_r.py`
- Test: `tests/test_class_r.py`

Implement `testbed/worlds/class_r.py:RelationalRewriteFamily` generating typed entity-graph rewrite worlds whose
medium and high $L_g$ tiers compose base primitives into unseen combinations at evaluation time, serialized via
`CanonicalWorldAST` with $2W$ shift spacing. Include a disembodied-limit preset ($k = 1$, `bound_type="lower_floor"`,
$B = [0.75, 1.0]$, formulated as discrete target-action classification where `v_t` tracks rolling accuracy over
$W = 20$ ticks under $(\pi_{\mathcal{O}}, \pi_{\mathcal{A}})$), plus `LawOracle` and $\epsilon$-smoothed
`one_step_log_loss()`.

- [ ] Write failing test `tests/test_class_r.py::test_class_r_composition_tiers_and_oracle` asserting disjoint composed
  rule signatures between calibration and held-out tiers, `lower_floor` $d_B = 1.0$ at 100% accuracy in $k = 1$ mode,
  and $G_{\text{via}} \ge 0.90$ for `LawOracle`.
- [ ] Implement `testbed/worlds/class_r.py`.
- [ ] Run `py -m pytest tests/test_class_r.py -q` and confirm all tests pass.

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

- [ ] Write failing test `tests/test_solvability_gate.py::test_gate_accepts_nontrivial_and_rejects_trivial_worlds`
  asserting acceptance of valid channel-wrapped worlds across all three classes (standard and masked modes), rejection
  of 1-step Markov-solvable and quantization-broken fixtures, and clean termination at `max_attempts`.
- [ ] Implement `testbed/gate.py`.
- [ ] Run `py -m pytest tests/test_solvability_gate.py -q` and confirm all tests pass.

---

### Task 7: Operational Self-Modelling Probe and Paired-Control Evaluator

**Depends on:** T2, T3, T4, T5
**Files:**
- Create: `testbed/probes.py`
- Test: `tests/test_self_model_probe.py`

Implement `testbed/probes.py:SelfModelProbe`, `PairedControlEvaluator`, and a separate unmatched `ComputeStressProbe`
(`M_throttle` for `r_t` throttling). Inject three surprise-matched boundary faults at $t_{\text{fault}}$ (enforcing
$T - t_{\text{fault}} \ge 3W$): raw-`o_t` sensor noise (pre-multiplexing), partial actuator permutation, and latency
shift. Evaluate `LawOracle` log-loss in raw $d$-dim space, tuning external world-shift intensity to match the pre-fault
oracle's 10-tick $\epsilon$-smoothed $\Delta \mathcal{L}_{\text{oracle}}$ within $\pm 10\%$ (Class C) or $\pm 25\%$
(Classes D/R), logging `surprise_ratio`. Compute closed-form $M_{\text{attr}} \in [0, 1]$ over $[t_{\text{fault}}, T-1]$
using zero-floored `T_rec`, `G_post`, and a $W$-tick fault-reversion check `G_rev` gated by
$\mathbb{1}[G_{\text{post}}^{\text{bnd}} \ge 0.50]$. Compute $M_{\text{cal}} \in [0, 1]$ over an explicit finite fault
grid $\mathcal{F}$ with uniform prior using `LawOracle` Bayesian information gain minus baseline
$b = \max(\text{IG}_{\text{unpert}}, \text{IG}_{\text{rand}})$ (skipping $H(F) - b < 0.05$ slots), logging optional
`report_uncertainty` Brier/ECE as `U_ece`.

- [ ] Write failing test `tests/test_self_model_probe.py::test_surprise_matched_paired_faults_and_attribution`
  asserting finite raw-$d$ $\Delta \mathcal{L}_{\text{oracle}}$ within tolerance bands, `M_attr` failing
  external-fragile agents and rewarding boundary-aware + reversion-retaining policies, `M_cal == 0.0` for random action
  noise, and separate `M_throttle` reporting.
- [ ] Implement `testbed/probes.py`.
- [ ] Run `py -m pytest tests/test_self_model_probe.py -q` and confirm all tests pass.

---

### Task 8: Resource Ledger, Prior Verifier, Metering, and Windows Sandbox

**Depends on:** T1, T2
**Files:**
- Create: `testbed/ledger.py`, `testbed/metering.py`, `testbed/sandbox.py`
- Test: `tests/test_ledger_and_sandbox.py`

Implement `testbed/ledger.py:PriorVerifier` (stdlib `compression.zstd` level-3 bits $P$ over `S0Archive.pack()` tar,
external `manifest.json` SHA-256 verification per `AR-5`) and `ResourceLedger` computing `bound_type`-aware `d_B`,
zero-floored `T_rec`, gated `G_ood_ret` (`0.0` when calibration median $< 0.50$, clipped to `[0, 1]`), dual
`(E_raw, E_zstd)` gated to $t \ge W - 1$ ($W = 50$, JSON `null` mapped to $+\infty$ on non-convergence), and median
post-shift `E_post_shift` (`AR-6`). Enforce `ASTImportGuard` plus a pre-imported sanitized `sys.modules["numpy"]`
facade (omitting `.linalg`), purged `numpy.*` entries, runtime `sys.meta_path` whitelist, stripped `__builtins__`,
and `agents/` vs `testbed/worlds/` isolation (`AR-4`, `AR-7`). Implement `testbed/metering.py` with
`MeteredArrayProxy` supporting both `__array_ufunc__` and `__array_function__` (blocking implicit `__array__` unwrap),
`TorchDispatchMode` when `torch` is enabled, `sys.monitoring.set_local_events` scoped strictly to `<S0:...>` code
objects (hooking `PY_START` for dynamic frames), and
`peak_state_bits = 8 * max(serialized_state_bytes, step_tracemalloc_peak_bytes + untracked_tensor_bytes)` reset
strictly around `init`/`step`. Implement Windows 11 `SandboxedAgentRunner` spawning workers `CREATE_SUSPENDED`,
assigning a 64-bit Win32 Job Object (`baseline_commit_headroom + budget_bytes` and `KILL_ON_JOB_CLOSE`) before
`ResumeThread`, pre-importing runner modules before installing prefix-matching `sys.addaudithook` rules (`socket.`,
`subprocess.`, `os.system`, `os.startfile`, `ctypes.dlopen`, `winreg.`, post-init `open`), pinning
`PYTHONHASHSEED=0` and single-threaded BLAS env vars, and ending the episode with worst-case remaining ticks on kill.

- [ ] Write failing test `tests/test_ledger_and_sandbox.py::test_prior_hash_import_guard_dual_experience_and_watchdogs`
  asserting subprocess-isolated sandbox enforcement (blocking `numpy.linalg.solve`, `importlib`, `exec`, `socket`,
  `open`, `torch.autograd`, `torch.nn`, `testbed.worlds`), `MeteredArrayProxy` ufunc + `np.fft`/`np.dot` metering,
  `<S0:...>`-scoped `py_ops`, non-triple-counted `peak_state_bits`, zero-floored `T_rec` + `null` serialization, and
  Win32 Job Object + watchdog episode termination.
- [ ] Implement `testbed/ledger.py`, `testbed/metering.py`, and `testbed/sandbox.py`.
- [ ] Run `py -m pytest tests/test_ledger_and_sandbox.py -q` and confirm all tests pass.

---

### Task 9: Production CLI Runner, Smoke Config, and End-to-End Audit Suite

**Depends on:** T6, T7, T8
**Files:**
- Create: `testbed/reference_agents.py`, `testbed/cli.py`, `configs/smoke.json`
- Test: `tests/test_e2e_audit_gates.py`

Wire the production pipeline in `testbed/cli.py:run_suite`: load JSON suite config, sample seeded worlds across all
three classes (masked-viability mode as primary evaluation track plus standard interoceptive diagnostic mode), filter
via `SolvabilityGate`, wrap through `ChannelProtocol`, execute sandboxed reference agents (`testbed/reference_agents.py`)
under `SelfModelProbe` and `ComputeStressProbe`, and emit strict RFC 8259 deterministic `ledger.jsonl` and
`pareto.json` (median-over-seeds 5D projections keeping `array_flops` and `py_ops` separate) alongside
non-deterministic `telemetry.jsonl` (`wall_ms`, OS RSS) and `SynchronousTickMetadata`.

- [ ] Write failing integration test `tests/test_e2e_audit_gates.py::test_e2e_config_to_pareto_ledger_and_audit_gates`
  invoking `testbed/cli.py:run_suite` twice on `configs/smoke.json` and asserting end-to-end compliance with `AR-1`
  through `AR-8`, byte-identical `ledger.jsonl` and `pareto.json` across both runs, and separate `telemetry.jsonl`.
- [ ] Implement `testbed/reference_agents.py`, `testbed/cli.py`, and `configs/smoke.json`.
- [ ] Run `py -m pytest -q` and `py -m testbed.cli --config configs/smoke.json --out runs/smoke`, confirming zero
  test failures and clean audit pass output.

---

## Integration Verification and Deferrals

- **Final verification:** Run `py -m pytest -q` across all 9 test modules, run `py -m testbed.cli --config configs/smoke.json --out runs/smoke_a` and `runs/smoke_b` to confirm byte-identical `ledger.jsonl` and `pareto.json` determinism, and update `docs/audits/2026-12-06-anti-circularity-audit.md` status from `CONDITIONAL PASS` to `PASS` once `AR-1` through `AR-8` tests pass.
- **Explicitly deferred to Subsystem 3:** All Level A (causal decoder transformer `A1` and test-time-adapted `A2`),
  Level B (state-space, predictive coding, adaptive-compute, energy-based), and Level C (MDL program synthesis, active
  inference, causal planner) agent implementations under `agents/`, plus pre-registered `H1a`, `H1b`, and `H2`
  through `H5` statistical evaluation scripts under `derivation/`.
