---
project: adaptation-frontier
spec: docs/specs/2026-12-06-universal-intelligence-test-design.md
---

# Adversarial Review: Subsystem 1 Specification, Audit, and Subsystem 2 Plan

## Review Scope and Verdict

An independent adversarial review audited three documents against circularity, mathematical completeness,
cross-task contracts, and Windows 11 Python execution feasibility:

- `docs/specs/2026-12-06-universal-intelligence-test-design.md`
- `docs/audits/2026-12-06-anti-circularity-audit.md`
- `docs/plans/2026-12-06-subsystem-2-testbed.md`

Result: **7 BLOCKER, 7 HIGH, 1 MEDIUM** (15 findings). Implementing Subsystem 2 as initially written would have
failed on byte-identical replay determinism (`C1`), `AR-8` surprise matching (`B1`), Windows sandboxing and metering
(`D1`, `D2`), and missing closed-form metric equations (`B2`).

**Disposition:** **ALL 15 RESOLVED** across `docs/specs/2026-12-06-universal-intelligence-test-design.md`,
`docs/audits/2026-12-06-anti-circularity-audit.md`, and `docs/plans/2026-12-06-subsystem-2-testbed.md`. Policy
decisions settled: `A1` bills `torch.autograd` and high-level `linalg` solvers inside $S_0$ ($P$ computed over
canonical ASTs and weights); `A3` requires primary `H1a` through `H5` claims to pass in masked-viability mode with
standard interoceptive mode retained as a secondary diagnostic.

> *Note:* The working implementation plan referenced below (`docs/plans/2026-12-06-subsystem-2-testbed.md`) was
> intentionally excluded from the public repository. All resolved design constraints are captured in
> `docs/specs/2026-12-06-universal-intelligence-test-design.md`,
> `docs/audits/2026-12-06-anti-circularity-audit.md`, and `testbed/`.

## Blocker Findings

### A1 — `AR-4` whitelist introduces autodiff and linear-algebra paradigm bias

- **Location:** `docs/audits/2026-12-06-anti-circularity-audit.md` (`AR-4`); `docs/plans/2026-12-06-subsystem-2-testbed.md` (Task 8)
- **Failure mode:** Excluding low-level array ops from $P$ leaves `torch.autograd` and linear-algebra solvers
  unclassified. Granting free autodiff gives neural baselines zero-bit backpropagation while symbolic and Bayesian
  agents pay full $P$ bits for inference engines; excluding autodiff forces Level A2 and Level B models to bundle
  differentiation code inside $S_0$.
- **Patch:** Publish an exact `AR-4` symbol whitelist that explicitly bills autodiff and high-level `linalg` solvers
  into $P$ (or logs runtime-tier overhead as a separate explicit axis) and compute $P$ over canonical AST and weight
  archives instead of raw source verbosity.

### A2 — H1 refutation condition contradicts between specification and audit

- **Location:** `docs/specs/2026-12-06-universal-intelligence-test-design.md` (Section 7, H1); `docs/audits/2026-12-06-anti-circularity-audit.md` (Section 5, Attack 4B)
- **Failure mode:** Section 7 refutes H1 only if Level A matches low-$E$ recovery at equal or lower
  $(P, P_{\text{train}}, C)$, which offline-pretrained `A1` ($P_{\text{train}} > 0$) can never satisfy against an
  online Level C agent ($P_{\text{train}} = 0$). Audit Section 5 drops $(P, P_{\text{train}}, C)$ from H1's
  refutation cell, letting unbounded pretraining refute H1.
- **Patch:** Split H1 into `H1a` ($P_{\text{train}} = 0$ online-only comparison of `A2` against Level B/C) and `H1b`
  (explicit $(P_{\text{train}}, E)$ Pareto comparison of pretrained `A1` against Level B/C) in both documents.

### B1 — `AR-8` surprise matching ($\pm 10\%$ $\Delta \mathcal{L}_{\text{oracle}}$) is mathematically infeasible across fault types

- **Location:** `docs/audits/2026-12-06-anti-circularity-audit.md` (`AR-8`); `docs/plans/2026-12-06-subsystem-2-testbed.md` (Task 7)
- **Failure mode:** Compute throttling in `r_t` does not alter world transition probabilities, so
  $\Delta \mathcal{L}_{\text{oracle}} = 0$ and cannot match any nonzero world shift. Deterministic Class D/R shifts
  produce $p = 0$ ($\log 0 = -\infty$, yielding `NaN` ratios), discrete actuator/latency faults lack a continuous
  intensity knob to hit $\pm 10\%$, and the 10-tick rollout policy is unspecified.
- **Patch:** Move compute throttling to a separate unmatched compute-stress probe, add fixed $\epsilon$-smoothing to
  `LawOracle` log-loss on deterministic worlds, tune external world-shift intensity to match discrete boundary faults
  (recording achieved $\Delta \mathcal{L}$ ratio with explicit discrete tolerance bands), and fix the 10-tick
  calibration rollout to the pre-fault `LawOracle` policy.

### B2 — Core metrics lack closed-form formulas and 14D Pareto comparison collapses

- **Location:** `docs/specs/2026-12-06-universal-intelligence-test-design.md` (Sections 3–5); `docs/plans/2026-12-06-subsystem-2-testbed.md` (Tasks 7 and 9)
- **Failure mode:** None of $M_{\text{attr}}$, $M_{\text{cal}}$, `G_ood_slope`, $d_B$, or right-censored $T_{\text{rec}}$
  has a closed-form equation. Section 4 requires "preserved external-law predictions" in $M_{\text{attr}}$, yet
  `step(...) -> (a_t, state)` emits no predictions. Evaluating Pareto dominance over 14 raw coordinates (including
  noisy `wall_ms` and uncensored non-converged $E$) leaves nearly all agents non-dominated with no multi-seed
  aggregation rule.
- **Patch:** Add exact equations in Sections 3–5: box-normalized $d_B$, right-censored $T_{\text{rec}} = T - t_{\text{shift}}$,
  non-converged $E = +\infty$, baseline-normalized OOD retention, and recovery-ratio-only $M_{\text{attr}}$ (or an
  explicit prediction hook). Define Pareto dominance over median-across-seeds 4D projections
  `(G_via, P, E_zstd, op_count)` excluding `wall_ms`.

### C1 — Byte-identical replay determinism conflicts with `wall_ms` and OS memory probes

- **Location:** `docs/specs/2026-12-06-universal-intelligence-test-design.md` (Section 5); `docs/plans/2026-12-06-subsystem-2-testbed.md` (Tasks 8, 9, Integration Verification)
- **Failure mode:** `RunRecord` logs `wall_ms` and OS memory probes while Integration Verification demands
  byte-identical ledger files across two CLI runs. OS scheduling jitter and Windows working-set changes produce diffs
  on every run.
- **Patch:** Split deterministic outputs (`ledger.jsonl`, `pareto.json`) from non-deterministic hardware telemetry
  (`telemetry.jsonl` holding `wall_ms` and OS RSS), and assert byte-identical replay strictly on `ledger.jsonl` and
  `pareto.json`.

### D1 — Windows 11 lacks POSIX sandbox primitives and loses agent state on process kill

- **Location:** `docs/specs/2026-12-06-universal-intelligence-test-design.md` (Sections 2 and 8); `docs/plans/2026-12-06-subsystem-2-testbed.md` (Task 8)
- **Failure mode:** Windows 11 has no `resource.setrlimit`, `seccomp`, or `SIGALRM`, so a plain Python subprocess
  retains full filesystem and socket access and cannot be interrupted inside C kernels by Python timers. Killing a
  worker on a single-step watchdog breach destroys in-memory agent `state`, contradicting Section 8's rule to
  terminate only the offending step.
- **Patch:** Enforce Windows memory limits and process-tree kills via Win32 Job Objects (`ctypes` `CreateJobObjectW`
  with `JOB_OBJECT_LIMIT_PROCESS_MEMORY` and `KILL_ON_JOB_CLOSE`) plus a worker `sys.addaudithook` blocking `socket`,
  `open`, and `subprocess`. Update Section 8 so any watchdog kill ends the episode with worst-case viability for all
  remaining ticks.

### D2 — `MeteredArrayProxy` is bypassed by C/ATen kernels and misses pure-Python compute

- **Location:** `docs/specs/2026-12-06-universal-intelligence-test-design.md` (Sections 2 and 5); `docs/plans/2026-12-06-subsystem-2-testbed.md` (Task 8)
- **Failure mode:** `MeteredArrayProxy` is stripped whenever NumPy C routines call `np.asarray()`, cannot intercept
  PyTorch ATen C++ kernels (which require `TorchDispatchMode`), and leaves pure-Python symbolic search at
  `op_count = 0` unless agents self-instrument `StepOpCounter` (violating Section 2's ban on self-reporting).
- **Patch:** Replace scalar `op_count` with an externally metered dual tuple `(array_flops, py_ops)` measured via
  ufunc/`TorchDispatchMode` FLOP formulas (rejecting unproxied C escapes) plus `sys.monitoring` or `sys.settrace`
  bytecode instruction counts for pure-Python execution.

## High-Severity Findings

### A3 — Unpermuted `v_t` leaks control targets and clashes with rotation $Q$ in masked mode

- **Location:** `docs/specs/2026-12-06-universal-intelligence-test-design.md` (Section 2); `docs/audits/2026-12-06-anti-circularity-audit.md` (`AR-2`, `AR-3`); `docs/plans/2026-12-06-subsystem-2-testbed.md` (Task 2)
- **Failure mode:** Standard mode exposes `v_t` and box bounds $B$ unpermuted, letting control policies optimize `v_t`
  directly without decoding `o_t`. In masked mode, multiplexing `v_t` after rotation $Q$ leaves `v_t` axis-aligned,
  while multiplexing before $Q$ leaves unspecified whether `ChannelSpec` still exposes $B$ and $k$.
- **Patch:** In masked mode, multiplex `v_t` into `o_t` before applying $Q$ (Class C) or $\pi_{\mathcal{O}}$ (D/R),
  strip $B$ and $k$ from `ChannelSpec`, expose only a 1-bit `in_bounds` scalar, and require primary H1–H5 claims to
  pass in masked mode.

### A4 — Uncalibrated $L_g$ across classes and circular action-entropy probing in $M_{\text{cal}}$

- **Location:** `docs/specs/2026-12-06-universal-intelligence-test-design.md` (Sections 3 and 4); `docs/plans/2026-12-06-subsystem-2-testbed.md` (Tasks 3–5, 7)
- **Failure mode:** "Canonical bytecode bits" has no shared representation across finite transducers, float difference
  equations, and graph rewrites. Measuring epistemic probing via action-entropy spikes on unlabelled $\mathcal{A}$
  rewards uncalibrated noise while penalizing deterministic discriminating probes.
- **Patch:** Define $L_g$ as single-threaded zstd bit length of a shared canonical CBOR generator AST (indexing OOD
  retention within each class by $\log L_g$). Define $M_{\text{cal}}$ via `LawOracle`-computed Bayesian information
  gain on the latent fault variable, separating optional `report_uncertainty` Brier/ECE scores.

### B3 — Rolling window $E$ breaks for $t < 49$ and ignores mid-episode shifts ($\lambda > 0$)

- **Location:** `docs/specs/2026-12-06-universal-intelligence-test-design.md` (Sections 5 and 7); `docs/plans/2026-12-06-subsystem-2-testbed.md` (Task 8)
- **Failure mode:** Window $W = 50$ references negative tick indices when $t < 49$; truncating lets any agent
  initialized inside $B$ converge at $t = 0$. Stopping $E$ at first convergence ignores post-shift failure when
  $\lambda > 0$, breaking H1's sample-efficiency test.
- **Patch:** Gate initial convergence strictly to $t \ge W - 1$ with episodes initialized outside $B$ (or after a
  destabilizing burn-in), and add `E_post_shift` measuring channel bits from each $\lambda$-shift tick until rolling
  viability returns to $0.75$.

### B4 — `SolvabilityGate` lacks continuous static optimum, continuous Markov baseline, and attempt cap

- **Location:** `docs/specs/2026-12-06-universal-intelligence-test-design.md` (Section 3); `docs/audits/2026-12-06-anti-circularity-audit.md` (`AR-8`); `docs/plans/2026-12-06-subsystem-2-testbed.md` (Task 6)
- **Failure mode:** "Optimal memoryless static policy" is undefined on continuous Class C actions, and a tabular
  1-step Markov baseline collapses to random on 16-bit continuous vectors ($2^{16d}$ states). Gating only medium and
  high $L_g$ tiers creates a distribution discontinuity affecting OOD retention, and omitting `max_attempts` risks
  infinite rejection loops.
- **Patch:** Define `MemorylessStaticPolicy` via fixed-budget search over constant actions, implement
  `MarkovOneStepBaseline` with online ridge/kNN 1-step regression for Class C, log per-tier acceptance rates, and
  enforce a deterministic `max_attempts` cap.

### C2 — Task 6 omits Task 2 (`ChannelProtocol`) dependency

- **Location:** `docs/plans/2026-12-06-subsystem-2-testbed.md` (Task 6); `docs/audits/2026-12-06-anti-circularity-audit.md` (`AR-3`)
- **Failure mode:** Running `SolvabilityGate` on unwrapped float64 worlds misses unsolvability introduced by 16-bit
  quantization (`AR-6`), orthogonal rotation (`AR-2`), or masked viability (`AR-3`).
- **Patch:** Add `T2` to Task 6 dependencies so floor baselines and `LawOracle` run through `ChannelProtocol` inside
  the gate.

### C3 — Missing $S_0$ archive contract, Class R $k=1$ action mapping, and optional `torch` extra

- **Location:** `docs/specs/2026-12-06-universal-intelligence-test-design.md` (Sections 2, 3, 5); `docs/plans/2026-12-06-subsystem-2-testbed.md` (Tasks 1, 5, 8)
- **Failure mode:** `init(S_0, channel_spec)` omits how weights load under zero file reads and risks circular SHA-256
  hashing if `AgentManifest` resides inside $S_0$. Class R's $k=1$ preset omits how $\pi_{\mathcal{A}}$-permuted
  actions represent predictions of $\pi_{\mathcal{O}}$-permuted observations. `pyproject.toml` omits `torch` while
  Task 8 tests `torch.nn` blocking.
- **Patch:** Pass $S_0$ as an in-memory immutable mapping unpacked from a sorted zero-mtime tar with an external
  `manifest.json`, define Class R $k=1$ as discrete target-action classification with explicit rolling window and
  floor, and declare `torch` as an optional extra with AST-only guard tests in base CI.

### D3 — Static `ASTImportGuard` is bypassable and OS RSS cannot measure `peak_state_bits`

- **Location:** `docs/specs/2026-12-06-universal-intelligence-test-design.md` (Section 5); `docs/audits/2026-12-06-anti-circularity-audit.md` (`AR-4`, `AR-7`); `docs/plans/2026-12-06-subsystem-2-testbed.md` (Task 8)
- **Failure mode:** Static AST checks miss `importlib.import_module`, `__import__`, `exec`, and `import torch; torch.nn`.
  Windows OS RSS includes nondeterministic Python/DLL arena memory unrelated to agent state.
- **Patch:** Pair `ASTImportGuard` with a runtime `sys.meta_path` whitelist, stripped `__builtins__`, and approved
  primitive facades. Compute `peak_state_bits` deterministically from canonical serialized state bytes plus
  `tracemalloc` peak delta and metered array bytes, moving OS RSS to `telemetry.jsonl`.

## Medium Finding

### D4 — QR Haar bias, BLAS sign drift, and unpinned zstd/hash seeds

- **Location:** `docs/audits/2026-12-06-anti-circularity-audit.md` (`AR-2`); `docs/plans/2026-12-06-subsystem-2-testbed.md` (Tasks 2 and 8)
- **Failure mode:** Raw `np.linalg.qr(G)` is not Haar-uniform on $O(d)$ and flips column signs across BLAS builds;
  unpinned `zstandard` threads/levels and random `PYTHONHASHSEED` break Windows replay determinism.
- **Patch:** Apply Mezzadri sign normalization (`Q *= sign(diag(R))`), pin `ZstdCompressor(level=3, threads=1)`, and
  launch workers with `PYTHONHASHSEED=0` and `OMP_NUM_THREADS=OPENBLAS_NUM_THREADS=MKL_NUM_THREADS=1`.

## Second-Pass Re-Review (`R1` through `R9`) — All 9 Resolved

A fresh second-pass reviewer verified the 15 patches directly against Windows 11, Python 3.14.2, and NumPy 2.4.2,
catching 4 blockers (`R1`–`R4`), 4 highs (`R5`–`R8`), and 1 medium (`R9`). Every finding was patched across the spec,
audit, and Subsystem 2 plan before Task 1 began:

- **`R1` (`T_rec` sign and shift spacing):** Enforced $\ge 2W$ shift spacing with a quiet final $2W$ tail,
  zero-floored relative latency `t* - t_shift - (W - 1)` inside `[t_shift + W - 1, t_next)`, and `null` for
  $\lambda = 0$.
- **`R2` (`M_cal` and `M_attr`):** Defined `M_cal` over an explicit finite fault grid $\mathcal{F}$ subtracting
  $b = \max(\text{IG}_{\text{unpert}}, \text{IG}_{\text{rand}})$; gated `M_attr` over $[t_{\text{fault}}, T - 1]$
  with $T - t_{\text{fault}} \ge 3W$, a $W$-tick fault-reversion check `G_rev`, and $\mathbb{1}[G_{\text{post}}^{\text{bnd}} \ge 0.50]$.
- **`R3` (`AR-3` masked typing and probe alignment):** Added discrete quantization plus $\sigma_{\text{pos}}$ and
  $\pi_{\mathcal{O}}$, continuous pre-$Q$ affine normalization on $d + k$ dims, pre-multiplexing sensor noise with
  raw-$d$ oracle log-loss, and explicit $+1$-bit `in_bounds` accounting.
- **`R4` (`numpy.linalg` init and `__array_function__`):** Replaced post-import blocking with a pre-imported
  sanitized `sys.modules["numpy"]` facade (omitting `.linalg`), purged `numpy.*`, and added `__array_function__`
  metering with blocked implicit `__array__` unwrap.
- **`R5` (`tracemalloc` triple-counting):** Defined `peak_state_bits = 8 * max(serialized_state_bytes,
  step_tracemalloc_peak_bytes + untracked_tensor_bytes)` reset strictly around `init`/`step`.
- **`R6` (Windows 11 runtime traps):** Specified `CREATE_SUSPENDED` spawn with 64-bit Win32 Job Object assignment
  using `baseline_commit_headroom + budget_bytes` before `ResumeThread`, pre-imported runner modules before
  prefix-matching audit hooks, and `sys.monitoring.set_local_events` scoped strictly to `<S0:...>` code objects.
- **`R7` (`d_B` floor bounds, `G_ood_ret` gating, `H3`/`H4` sync):** Added `bound_type` (`interval` vs
  `lower_floor`), gated `G_ood_ret` to `0.0` below calibration median $0.50$ clipped to $[0, 1]$, and synced `H3`/`H4`.
- **`R8` (5D Pareto axes and strict JSON):** Kept `array_flops` and `py_ops` separate in 5D Pareto projections and
  `H2`, defined `E_post_shift` as median post-shift `E_zstd`, and serialized non-convergence as JSON `null`
  (`allow_nan=False`).
- **`R9` (`S0Archive` canonical execution):** Defined `S0Archive.pack()` to emit canonical `ast.unparse` UTF-8 `.py`
  prior to sorted zero-mtime tar hashing so $P$, SHA-256 manifests, and runtime `exec` operate on identical bytes.
