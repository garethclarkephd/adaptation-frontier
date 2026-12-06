---
project: general-intelligence
spec: docs/specs/2026-12-06-universal-intelligence-test-design.md
---

# Anti-Circularity Audit: Universal Intelligence Test Specification

## 1. Audit Scope and Status

This audit challenges `docs/specs/2026-12-06-universal-intelligence-test-design.md` against checks AC-1 through AC-4
before any Subsystem 2 testbed code is planned or written. Each section attempts to break the specification by
identifying hidden modality assumptions, resource-accounting loopholes, generator biases, or strawman comparisons.

Current paper-stage verdict: **CONDITIONAL PASS**. Eleven concrete loopholes surfaced across AC-1 through AC-4. None
invalidates the core architecture, and all eleven close via eight binding requirements (`AR-1` through `AR-8`)
incorporated into the Subsystem 2 implementation plan. Final `PASS` status requires automated test verification of
`AR-1` through `AR-8` in Subsystem 2.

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

**Resolution (`AR-2`):** Require `ChannelProtocol` on continuous channels to apply a full seeded dense orthogonal
rotation $Q \in O(d)$ combined with per-channel affine offset and scale, paired with a property test confirming
invariance across resampled $(Q, \pi_{\mathcal{A}})$.

### Attack 1C: Dedicated viability channels pre-label what matters

Delivering $v_t$ as a separate labelled argument pre-identifies survival-critical variables. An agent could hardcode
special handling for `v_t` without ever discovering which observations track persistence.

**Resolution (`AR-3`):** Retain explicit `v_t` as the standard interoceptive mode (analogous to biological internal
sensors) and add a mandatory **masked-viability mode** in Subsystem 2 where `v_t` coordinates are multiplexed into
unlabelled indices of `o_t` and only a scalar binary boundary-violation indicator is exposed.

## 3. AC-2 Audit: Prior Transparency

### Attack 2A: Excluding high-level libraries lets neural or symbolic agents smuggle free priors

Excluding full Python ML packages from prior bits $P$ lets a transformer import prebuilt attention blocks or
optimizers at zero bit cost, while a custom symbolic or predictive-coding implementation pays full source bits.

**Resolution (`AR-4`):** Restrict the excluded shared runtime tier strictly to low-level numerical array primitives
(array allocation, elementwise arithmetic, matrix multiplication, FFT, and seeded RNG). High-level architectural
layers (`torch.nn.Transformer`, external SAT/SMT solvers, prebuilt RL algorithms, and domain libraries) must be
bundled inside $S_0$ or add their compressed module size to $P$.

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
both raw channel bits $E_{\text{raw}}$ and lossless zstd-compressed stream bits $E_{\text{zstd}}$ in `ResourceLedger`.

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

**Resolution (`AR-8`):** Extend the automated solvability gate with a third baseline floor: an online 1-step Markov
reactive learner must score $G_{\text{via}} \le 0.40$ on medium and high $L_g$ tiers. Also define paired surprise
matching in `SelfModelProbe` strictly through the law-oracle's one-step predictive log-loss jump
$\Delta \mathcal{L}_{\text{oracle}}$ over the 10 ticks after fault onset, matched within $\pm 10\%$.

## 5. AC-4 Audit: Falsifiability of Architectural Claims

### Attack 4A: A weak fixed-weight transformer creates a strawman control

Comparing sophisticated Level B or Level C algorithms against an under-tuned, static-weight small transformer would
confirm H1 through H5 without testing modern transformer capabilities.

**Resolution:** Level A in Subsystem 3 must include both an offline-trained causal decoder with in-context adaptation
(`A1`) and an online test-time-adapted variant (`A2`), tuned on dedicated calibration seeds strictly disjoint from
held-out evaluation seeds.

### Attack 4B: Qualitative wording in H1 through H5 allows post-hoc goal shifting

Phrases such as "substantially higher $E$" lack numeric refutation bounds. Before Subsystem 3 evaluation seeds run,
each hypothesis binds to a pre-registered quantitative threshold across at least two of the three world classes (with
95% bootstrap confidence intervals over seeds):

| Hypothesis | Support Threshold (relative to best Level A control) | Refutation Condition |
| --- | --- | --- |
| H1 (Low-$E$ induction) | Median $E$ at least $2\times$ lower at matched or lower $(P, P_{\text{train}}, C)$ | Best Level A variant within $2\times$ of median $E$ |
| H2 (Adaptive $C$) | Strict $(G_{\text{via}}, \text{op\_count})$ Pareto dominance across low and high $L_g$ | Fixed-depth Level A stays Pareto-undominated across both tiers |
| H3 (Continual state) | $\ge 0.15$ higher $G_{\text{via}}$ at $T \ge 4 W_{\text{ctx}}$ or $\ge 5\times$ lower `op_count` | Windowed or linear-attention Level A matches both metrics |
| H4 (Low-$P$ composition) | At most $0.5\times$ degradation in Class R `G_ood_slope` at matched $P$ | Parameter-matched Level A matches Class R `G_ood_slope` |
| H5 (Self-world boundary) | $\ge 0.15$ higher $M_{\text{attr}}$ on paired boundary-vs-world fault seeds | Joint-sequence Level A matches $M_{\text{attr}}$ within $0.15$ |

## 6. Binding Requirements Summary for Subsystem 2

| ID | Audit Check | Mandatory Subsystem 2 Deliverable | Automated Verification Gate |
| --- | --- | --- | --- |
| `AR-1` | AC-1 | Synchronous-tick declaration plus lag $\Delta t \ge 1$ in Class C | Class C lag unit test and report schema field |
| `AR-2` | AC-1 | Dense orthogonal rotation $Q \in O(d)$ plus affine transform on continuous channels | Property test checking invariance across resampled $Q$ |
| `AR-3` | AC-1 | Masked-viability mode multiplexing `v_t` into `o_t` | Masked-channel test confirming oracle solvability and no leaked index |
| `AR-4` | AC-2 | Shared runtime whitelist limited to low-level tensor/array ops | AST import guard failing undeclared high-level modules outside $S_0$ |
| `AR-5` | AC-2 | Manifest schema binding `train_bits`, `train_flops`, and SHA-256 weight hash | Manifest verifier rejecting mismatched digests or missing fields |
| `AR-6` | AC-2 | Fixed channel precision $b_{\text{ch}}$ plus dual $(E_{\text{raw}}, E_{\text{zstd}})$ logging | Deterministic bit-count accounting test across Classes D, C, and R |
| `AR-7` | AC-3 | Strict module boundary separating world generators from agent DSLs | Import-boundary test blocking `agents/` from importing `testbed/worlds/` |
| `AR-8` | AC-3 | 1-step Markov baseline gate ($\le 0.40$) plus $\pm 10\%$ $\Delta \mathcal{L}_{\text{oracle}}$ fault matching | Generator acceptance test and paired-fault surprise tolerance test |
