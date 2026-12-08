---
project: general-intelligence
spec: docs/specs/2026-12-06-universal-intelligence-test-design.md
---

# Anti-Circularity Audit: Universal Intelligence Test Specification

## 1. Audit Scope and Status

This audit challenges `docs/specs/2026-12-06-universal-intelligence-test-design.md` against checks AC-1 through AC-4
before any Subsystem 2 testbed code is planned or written. Each section attempts to break the specification by
identifying hidden modality assumptions, resource-accounting loopholes, generator biases, or strawman comparisons.

Current verdict: **PASS**. Eleven loopholes surfaced during the paper-stage audit across AC-1 through AC-4, closing
into eight binding requirements (`AR-1` through `AR-8`) plus nine second-pass refinements (`R1` through `R9`). All
eight requirements are now implemented in Subsystem 2 (`testbed/`) and verified end-to-end by `py -m pytest -q`
(30 passed) and byte-identical `py -m testbed.cli --config configs/smoke.json` replays.

## 2. AC-1 Audit: Modality Neutrality

### Attack 1A: Synchronous discrete ticks favour turn-based digital models

Fixed discrete ticks $t \in \{0, \dots, T-1\}$ freeze environment dynamics while a subject computes its next action.
That pause implicitly favours step-by-step digital inference over asynchronous or continuous-time physical agents.

**Resolution (`AR-1`):** Declare synchronous discrete ticks explicitly as a v1 simulation boundary condition in test
reports, and add explicit observation-to-action lag $\Delta t \ge 1$ inside Class C dynamics alongside compute-budget
throttling in `SelfModelProbe`.

### Attack 1B: Coordinate permutation alone leaks axis-aligned continuous structure

Permuting coordinates of continuous observations in Class C preserves axis-aligned sparsity and independent
marginals. If a continuous generator uses diagonal state matrices, coordinate permutation alone leaves factorized
structure exposed.

**Resolution (`AR-2`):** Require `ChannelProtocol` on continuous channels to apply a Mezzadri-sign-normalized
Haar-uniform orthogonal rotation $Q \in O(d)$ (`Q *= sign(diag(R))`) combined with per-channel affine offset and
scale, paired with a property test confirming invariance across resampled $(Q, \pi_{\mathcal{A}})$ and across BLAS
builds.

### Attack 1C: Dedicated viability channels pre-label what matters

Delivering $v_t$ as a separate labelled argument pre-identifies survival-critical variables. An agent could hardcode
special handling for `v_t` without ever discovering which observations track persistence.

**Resolution (`AR-3`):** Add a mandatory **masked-viability mode** in Subsystem 2 that: on discrete Classes D and R,
quantizes each $v_{t,j}$ into $\mathcal{O}$-symbols, appends to `o_t`, and applies both a seeded position permutation
$\sigma_{\text{pos}}$ and symbol bijection $\pi_{\mathcal{O}}$; on continuous Class C, affine-normalizes `o_t` and
`v_t` *before* applying $Q \in O(d + k)$ so 16-bit quantization preserves `v_t` resolution. Across all classes,
strip `B` and `k` from `ChannelSpec` and expose only a 1-bit `in_bounds` scalar in the `v_t` slot (adding 1 raw bit
per tick to $E$). Primary `H1a` through `H5` claims must pass in masked-viability mode, while standard interoceptive
mode remains a secondary diagnostic track.

## 3. AC-2 Audit: Prior Transparency

### Attack 2A: Excluding high-level libraries lets neural or symbolic agents smuggle free priors

Excluding full Python ML packages from prior bits $P$ lets a transformer import prebuilt attention blocks or
optimizers at zero bit cost, while a custom symbolic or predictive-coding implementation pays full source bits.

**Resolution (`AR-4`):** Enforce both static AST inspection and runtime `sys.meta_path` whitelisting with stripped
`__builtins__` (`exec`, `eval`, `compile`, `__import__` removed). Because `import numpy` loads `numpy.linalg`
during package initialization, the worker pre-imports real `numpy`, installs a sanitized facade module at
`sys.modules["numpy"]` (omitting `.linalg`), purges `numpy.*` from `sys.modules`, and then registers `sys.meta_path`.
The free runtime facade covers strictly elementary array allocation, elementwise arithmetic, matrix multiplication,
FFT, and seeded RNG. Automatic differentiation (`torch.autograd`), high-level `linalg` solvers (`solve`, `svd`,
`eigh`, `qr`), and architectural modules (`torch.nn.Transformer`, external SAT/SMT solvers, prebuilt RL libraries)
must be bundled inside canonical archive $S_0$ (packed by `S0Archive.pack()` into canonical executable UTF-8 `.py`
via `ast.unparse` under Python 3.14 alongside weight buffers) and billed into $P$.

### Attack 2B: Self-declared pretraining provenance is unenforceable on external weights

Allowing an agent to self-report $P_{\text{train}}$ permits under-reporting offline dataset size or training FLOPs.

**Resolution (`AR-5`):** Every Subsystem 3 baseline checkpoint must be produced by an in-repo training script that
writes exact `train_bits`, `train_flops`, and a SHA-256 weight digest directly into its artifact manifest. Any
externally pretrained checkpoint is tagged `provenance = unverified_external` and segregated from primary Pareto
dominance claims.

### Attack 2C: Raw float64 bit counts distort experience $E$ between discrete and continuous worlds

Counting 64 bits per scalar in Class C inflates $E$ relative to compact discrete symbols in Class D, even when
continuous channels contain fewer than 12 bits of signal above noise.

**Resolution (`AR-6`):** Encode all channel observations at declared fixed precision $b_{\text{ch}}$ (16-bit
quantized scalars for Class C; $\lceil \log_2 |\mathcal{O}| \rceil$ bits per symbol for Classes D and R) and record
both raw channel bits $E_{\text{raw}}$ and single-threaded zstd (level 3) compressed stream bits $E_{\text{zstd}}$ in
`ledger.jsonl`, gated strictly to $t \ge W - 1$ ($W = 50$) with `E_post_shift` logged for $\lambda > 0$.

## 4. AC-3 Audit: Cross-Paradigm Generator Balance

### Attack 3A: Sharing a Python DSL grammar between generator and synthesizer rigs the test

If Class D or Class R worlds are sampled from a compact Python DSL and a Level C program synthesizer searches over
that same primitive set, the synthesizer inherits the generator's inductive bias and wins by construction.

**Resolution (`AR-7`):** Enforce strict grammar isolation between `testbed/worlds/` and `agents/`. Level C agents may
never import generator primitive tables or AST schemas, and generator encodings must span distinct mathematical forms
(state-transition tables and boolean circuits in Class D, coupled nonlinear state-space equations in Class C, and
typed graph rewrites in Class R).

### Attack 3B: Random and memoryless baselines fail on trivial 1-step Markov tasks

Passing `oracle >= 0.90` and `random, memoryless <= 0.25` still admits trivial reactive worlds solvable by a single-step
tabular lookup with zero structural induction.

**Resolution (`AR-8`):** Extend the automated solvability gate (running through `ChannelProtocol` with
`max_attempts = 500`) with a third baseline floor: an online 1-step Markov reactive learner (tabular for Classes D
and R; online ridge/kNN 1-step regression for Class C) must score $G_{\text{via}} \le 0.40$ on medium and high $L_g$
tiers, while logging per-tier acceptance rates across all tiers. Separate compute throttling into an unmatched
compute-stress probe (`M_throttle`), and match paired external world shifts to boundary faults using the pre-fault
`LawOracle` policy's 10-tick $\epsilon$-smoothed ($\epsilon = 10^{-4}$) log-loss jump $\Delta \mathcal{L}_{\text{oracle}}$
within $\pm 10\%$ for Class C and $\pm 25\%$ for discrete Classes D and R, recording the achieved `surprise_ratio`.

## 5. AC-4 Audit: Falsifiability of Architectural Claims

### Attack 4A: A weak fixed-weight transformer creates a strawman control

Comparing sophisticated Level B or Level C algorithms against an under-tuned, static-weight small transformer would
confirm H1 through H5 without testing modern transformer capabilities.

**Resolution:** Level A in Subsystem 3 must include both an offline-trained causal decoder with in-context adaptation
(`A1`, $P_{\text{train}} > 0$) and an online test-time-adapted variant (`A2`, $P_{\text{train}} = 0$), tuned on
dedicated calibration seeds strictly disjoint from held-out evaluation seeds.

### Attack 4B: Qualitative wording in H1 through H5 allows post-hoc goal shifting

Phrases such as "substantially higher $E$" lack numeric refutation bounds. Before Subsystem 3 evaluation seeds run,
each hypothesis binds to a pre-registered quantitative threshold across at least two of the three world classes (with
95% bootstrap confidence intervals over seed medians):

| Hypothesis | Support Threshold (relative to Level A control) | Refutation Condition |
| --- | --- | --- |
| H1a (Online $P_{\text{train}} = 0$) | Median `E_post_shift` $\ge 2\times$ lower than `A2` at $\le (P, \text{array\_flops}, \text{py\_ops})$ | `A2` stays within $2\times$ median `E_post_shift` at matched $(P, C)$ |
| H1b (Pretrained $P_{\text{train}} > 0$) | `A1` fails to dominate online Level B/C on $(P_{\text{train}}, E_{\text{post\_shift}})$ frontier | `A1` achieves lower total $(P_{\text{train}} + E_{\text{post\_shift}})$ bits at matched $G_{\text{via}}$ |
| H2 (Adaptive $C$) | Strict `(G_via, array_flops, py_ops)` Pareto dominance across low and high $L_g$ | Fixed-depth Level A stays Pareto-undominated across both tiers |
| H3 (Continual state) | $\ge 0.15$ higher $G_{\text{via}}$ at $T \ge 4 W_{\text{ctx}}$ or $\ge 5\times$ lower `(array_flops, py_ops)` | Windowed or linear-attention Level A matches both metrics |
| H4 (Low-$P$ composition) | At least $1.5\times$ higher Class R `G_ood_ret` (or $\le 0.5\times$ drop) at matched $P$ | Parameter-matched Level A matches Class R `G_ood_ret` |
| H5 (Self-world boundary) | $\ge 0.15$ higher $M_{\text{attr}}$ on paired boundary-vs-world fault seeds | Joint-sequence Level A matches $M_{\text{attr}}$ within $0.15$ |

## 6. Binding Requirements Summary for Subsystem 2

| ID | Audit Check | Mandatory Subsystem 2 Deliverable | Automated Verification Gate |
| --- | --- | --- | --- |
| `AR-1` | AC-1 | Synchronous-tick declaration plus lag $\Delta t \ge 1$ in Class C | Class C lag unit test and report schema field |
| `AR-2` | AC-1 | Mezzadri-normalized orthogonal rotation $Q \in O(d)$ plus affine transform | Property test checking Haar orthogonality and invariance across $Q$ |
| `AR-3` | AC-1 | Masked-viability mode (primary for `H1a`–`H5`) multiplexing `v_t` before $Q$/$\pi_{\mathcal{O}}$ | Masked-channel test confirming oracle solvability and stripped $B, k$ |
| `AR-4` | AC-2 | AST + runtime `sys.meta_path` guard; autograd and `linalg` solvers billed inside $P$ | Import-bypass test blocking `importlib`, `exec`, `torch.autograd`, `linalg`, `torch.nn` |
| `AR-5` | AC-2 | External `manifest.json` binding `train_bits`, `train_flops`, and $S_0$ SHA-256 | Manifest verifier rejecting mismatched digests or missing fields |
| `AR-6` | AC-2 | Fixed precision $b_{\text{ch}}$, pinned zstd, $t \ge W - 1$ gating, `E_post_shift` | Deterministic bit-count and convergence test across Classes D, C, and R |
| `AR-7` | AC-3 | Strict module boundary separating `testbed/worlds/` from `agents/` | AST + runtime import-boundary test blocking cross-imports |
| `AR-8` | AC-3 | Channel-wrapped Markov floor ($\le 0.40$), `max_attempts`, $\epsilon$-smoothed $\Delta \mathcal{L}_{\text{oracle}}$ | Gate acceptance test, Class C ridge/kNN floor test, paired-fault test |
