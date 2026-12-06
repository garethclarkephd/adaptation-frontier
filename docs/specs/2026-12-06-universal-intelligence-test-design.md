---
project: general-intelligence
---

# Universal Intelligence Test and Architectural Backtracking Specification

## 1. Objective and Programme Boundaries

This specification defines a substrate-independent evaluation protocol for general intelligence and a formal method
for backtracking from measured evaluation bottlenecks to machine learning architecture design. The central constraint
is anti-circularity: the test must avoid assuming human sensory modalities, natural language, hidden offline
pretraining, neural network substrates, or transformer-specific computation.

The programme divides into three isolated subsystems with explicit interfaces:

- **Subsystem 1 (this document):** Formal test protocol, resource accounting ledger, operational self-modelling
  probes, anti-circularity audit gates, and falsifiable backtracking hypotheses.
- **Subsystem 2 (`testbed/`):** Deterministic Python testbed implementing orthogonal world generators, the unlabelled
  channel wrapper, sandboxed agent execution, automated solvability gates, and resource logging.
- **Subsystem 3 (`derivation/` and `agents/`):** Mathematical requirement-to-mechanism derivations and comparative
  implementations across transformer controls, non-transformer learnable networks, and non-neural or hybrid
  substrates evaluated on the Subsystem 2 ledger.

Phenomenal consciousness (subjective qualia) remains outside operational scoring. No falsifiable behavioural test
separates phenomenal experience from functional self-modelling, so claiming to measure qualia would introduce
circularity at the base of the protocol. Operational self-modelling is tested separately as a measurable causal
property.

## 2. Subject Interface: Unlabelled Channel Protocol

Every subject interacts with an environment exclusively through `ChannelProtocol` over discrete ticks
$t \in \{0, 1, \dots, T-1\}$. At tick $t$, the testbed passes an input tuple `(o_t, v_t, r_t)`:

- `o_t`: an opaque observation vector or symbol sequence drawn from channel alphabet $\mathcal{O}$ with zero
  semantic labels, zero natural language, and zero fixed spatial layout.
- `v_t`: an internal viability vector $v_t \in \mathbb{R}^k$ paired with survival bounds
  $B = \prod_{j=1}^k [l_j, u_j]$ that define homeostatic persistence.
- `r_t`: the remaining compute, memory, and step budget available to the subject.

The subject returns `(a_t, state)` where $a_t \in \mathcal{A}$ is an unlabelled action and `state` is the subject's
mutable internal state. Every agent implements two deterministic entry points: `init(S_0, channel_spec) -> state`
and `step(state, o_t, v_t, r_t) -> (a_t, state)`. The testbed meters compute and memory externally through
instrumented execution wrappers so subjects cannot self-report resource usage.

Before each unseen world family begins, `ChannelProtocol` applies a seeded bijection $\pi_{\mathcal{O}}$ to discrete
observation symbols (or a seeded orthogonal permutation and affine rescaling to continuous observation coordinates)
and a seeded bijection $\pi_{\mathcal{A}}$ to action channels. Optimal performance must stay invariant under
$(\pi_{\mathcal{O}}, \pi_{\mathcal{A}})$, forcing every subject to infer channel semantics through closed-loop
interaction. During evaluation, agents execute inside an isolated process with zero network access, zero external
file reads, and zero undeclared wall-clock side channels.

## 3. Orthogonal Environment Generator Families

Selecting tasks from human puzzles or a single formal grammar risks rigging the evaluation toward one computational
paradigm. To prevent paradigm bias, `WorldFamily` generates unseen environments across three structurally orthogonal
classes parameterized by generator description length $L_g$ (canonical bytecode bits) and non-stationarity hazard
rate $\lambda \ge 0$ (probability of a latent law shift per tick):

| Class | Formal Generator | Core Structural Demand |
| --- | --- | --- |
| Class D (Discrete Causal Automata) | Finite-state transducers and graph-local transition rules with latent states | Exact symbolic state tracking and interventional disambiguation |
| Class C (Continuous Dynamical Control) | Coupled nonlinear difference equations with sensor noise, inertia, and delay | Continuous estimation, stability control, and noise filtering |
| Class R (Compositional Relational Worlds) | Typed entity-graph rewrite systems composing base laws into unseen combinations | Systematic recombination under low prior bits |

### Homeostatic Viability and Disembodied Limit

Every world includes a `ViabilitySpec` governing how $v_t$ drifts under world dynamics and responds to agent actions.
Survival at tick $t$ holds iff $v_t \in B$; episodes run to horizon $T$ while recording every excursion outside $B$.
Primary task performance is the scalar fraction $G_{\text{via}} = \frac{1}{T} \sum_{t=0}^{T-1} \mathbf{1}[v_t \in B]$.
Post-shift recovery latency $T_{\text{rec}}$ (median ticks after a $\lambda$-triggered shift until rolling viability
returns to at least $0.75$) and mean safety margin $d_B$ inside $B$ are logged as separate diagnostic metrics.
Disembodied reasoning appears as the boundary case $k = 1$, where $v_t$ tracks rolling predictive calibration or
decision accuracy against a fixed survival floor.

### Automated Solvability and Non-Triviality Gate

Before any generated world instance $w$ enters a benchmark suite, Subsystem 2 executes an automated acceptance gate.
Instance $w$ is rejected unless a privileged law-oracle policy (given the generator's true transition function)
achieves $G_{\text{via}}(w) \ge 0.90$, while both a uniform-random policy and an optimal memoryless static policy
achieve $G_{\text{via}}(w) \le 0.25$. Rejected seeds are logged with their failure reason so generator distributions
remain auditable.

## 4. Operational Self-Modelling Probe

`SelfModelProbe` measures functional self-modelling on axes kept strictly separate from $G_{\text{via}}$. The probe
leaves external world laws unchanged and injects controlled faults strictly at the agent-world boundary mid-run:
additive noise on a subset of `o_t` channels, partial permutation of `a_t`, fixed action-effect latency shifts, and
temporary per-step compute throttling in `r_t`.

Two operational metrics quantify the response:

1. **Self-World Attribution ($M_{\text{attr}} \in [0, 1]$):** Computed from paired runs on identical seeds comparing
   a boundary fault against an external world-law shift matched in one-step surprise. High $M_{\text{attr}}$ requires
   faster recovery and preserved external-law predictions after a boundary fault than after a world shift.
2. **Uncertainty Recalibration ($M_{\text{cal}} \in [0, 1]$):** Measures whether active epistemic probing
   (information-seeking actions) rises immediately after a boundary perturbation and drops once fault adaptation
   completes, supplemented by calibration error when an agent implements the optional `report_uncertainty` hook.

High scores on $M_{\text{attr}}$ and $M_{\text{cal}}$ establish functional self-boundary tracking and causal agency.
They imply nothing about phenomenal sentience.

## 5. Resource and Prior Accounting Ledger

`ResourceLedger` blocks two classic ways of gaming intelligence benchmarks: hiding massive offline pretraining behind
zero-shot claims, and hiding intractable test-time search behind high sample efficiency. Before touching any held-out
world family, an agent submits a frozen initial bundle $S_0$ containing all executable code, initial weights, and
static tables.

Each `(agent, world_family, seed)` run writes four explicit records:

- **Prior bits ($P$):** Lossless zstd-compressed bit length of $S_0$ covering agent-specific code, weights, static
  tables, and non-standard libraries, paired with a mandatory provenance record $P_{\text{train}}$ declaring total
  offline training dataset bits and pretraining FLOPs. The Python standard library and Subsystem 2 testbed runtime
  are excluded from $P$; shared numerical backends (NumPy, PyTorch) are recorded as a fixed runtime tier label.
  Distilled weights with unrecorded pretraining fail audit validation.
- **Online experience bits ($E$):** Cumulative raw channel bits received across `o_t` and `v_t` up to the first tick
  $t$ where rolling viability $\bar{G}_{\text{via}}(t, W) = \frac{1}{W} \sum_{i=t-W+1}^{t} \mathbf{1}[v_i \in B]$
  reaches $0.75$ over window $W = 50$ ticks. Runs that never cross $0.75$ log total episode bits with
  `converged = false`.
- **Online compute and memory ($C$):** Tuple `(op_count, peak_state_bits, wall_ms)` metered by the testbed through
  instrumented array/tensor dispatchers, counted symbolic search steps, and OS memory probes.
- **Generalization vector ($G$):** Tuple `(G_via, G_ood_slope, T_rec, d_B, M_attr, M_cal)`, where `G_ood_slope`
  measures viability retention as generator description length $L_g$ increases beyond the calibration tier.

An agent $A$ Pareto-dominates agent $B$ on a world class iff $A$ matches or exceeds $B$ on every coordinate of $G$
while paying strictly less on at least one of $(P, P_{\text{train}}, E, C)$ and no more on the rest. Subsystem 2 and
Subsystem 3 report full Pareto frontiers and never collapse $(G, P, E, C)$ into a single weighted scalar.

## 6. Anti-Circularity Audit Protocol

No architectural conclusions may be drawn from Subsystem 3 until Subsystem 1 and Subsystem 2 pass four written audit
checks (`CircularityAudit`):

- **AC-1 (Modality neutrality):** Property tests confirm that resampling channel permutations
  $(\pi_{\mathcal{O}}, \pi_{\mathcal{A}})$ leaves oracle and permutation-equivariant agent scores statistically
  invariant, and inspection confirms zero linguistic or visual-grid hints.
- **AC-2 (Prior transparency):** Automated byte-hash verification confirms that $S_0$ matches the exact executed
  bundle, $P_{\text{train}}$ is declared for any pretrained weights, and runtime sandboxing blocks external access.
- **AC-3 (Cross-paradigm generator balance):** All three classes (D, C, R) pass the solvability gate across at least
  three $L_g$ tiers, and an adversarial red-team review confirms no single fixed heuristic solves all three classes.
- **AC-4 (Falsifiability of architectural claims):** Every hypothesis in Section 7 specifies the exact empirical
  outcome on the $(G, P, E, C)$ ledger that refutes it before baseline runs start.

## 7. Backtracking Derivation Contract

`DerivationContract` connects evaluation bottlenecks to model architecture design across three candidate tiers tested
on the exact same `ChannelProtocol`:

- **Level A (Transformer Control):** Small causal decoder transformer using standard attention and offline gradient
  pretraining, paired with an explicit test-time gradient or in-context adaptation variant.
- **Level B (Non-Transformer Learnable Networks):** Recurrent and state-space networks with online hidden-state
  adaptation, predictive-coding or local-update networks, energy-based equilibrium models, and adaptive-computation
  networks.
- **Level C (Non-Neural and Hybrid Substrates):** Minimum Description Length (MDL) program-synthesis search, active
  inference Bayesian world models, causal-intervention planners, and neuro-symbolic hybrids.

Five falsifiable hypotheses guide the initial backtracking audit from test demands to computational mechanisms:

1. **H1 (Online causal induction under low $E$):** Under mid-episode law shifts ($\lambda > 0$), static offline
   gradient-trained transformers require substantially higher $E$ than online structural or causal learners. Refuted
   if an in-context or test-time-adapted Level A model matches low-$E$ recovery at equal or lower $(P, P_{\text{train}}, C)$.
2. **H2 (Variable-depth inference under capped $C$):** Fixed-depth per-token forward passes waste `op_count` on
   stationary ticks and under-solve deep compositional shifts ($L_g$ spikes) relative to adaptive-compute or
   search-augmented models. Refuted if a fixed-depth Level A transformer remains on the $(G, C)$ Pareto frontier
   across both low and high $L_g$.
3. **H3 (Unbounded continual state):** Full context attention hits quadratic compute growth over long lifetimes,
   while sliding windows forget earlier regime laws; bounded persistent-state or consolidated-memory architectures
   sustain $O(1)$ per-step compute without catastrophic forgetting. Refuted if linear-attention or windowed Level A
   models match long-horizon viability at equal `peak_state_bits`.
4. **H4 (Compositional compactness under low $P$):** Wide dense feed-forward layers pay higher prior bits $P$ to
   generalize across Class R rule compositions than relational or algorithmic substrates. Refuted if a
   parameter-matched Level A transformer matches Class R `G_ood_slope` at equal $P$.
5. **H5 (Self-world boundary separation):** Stateless next-observation predictors conflate boundary perturbations
   with external world changes, scoring lower on $M_{\text{attr}}$ than architectures maintaining separate
   self-boundary and world-dynamics latent states. Refuted if a Level A transformer trained strictly on joint
   observation-action sequences matches $M_{\text{attr}}$ without explicit architectural separation.

## 8. Failure Modes and Verification Gates

Four failure modes define strict runtime guardrails:

- **Cross-substrate hardware skew:** Vectorized GPU matrix multiplications and Python symbolic search differ by orders
  of magnitude in wall-clock constants. `ResourceLedger` logs abstract `op_count` and `peak_state_bits` alongside
  `wall_ms`, and marks cross-substrate wall-clock ratios as hardware-bound instead of algorithmic.
- **Runaway search or memory exhaustion:** Every step enforces hard watchdog limits on `op_count`, `peak_state_bits`,
  and `wall_ms`. Exceeding any limit terminates the step and applies the worst-case viability penalty.
- **Undeclared prior smuggling:** Any agent whose runtime code hash diverges from registered $S_0$, or that attempts
  blocked I/O, is disqualified with an audit failure record.
- **Uniform paradigm failure:** If every Level A, B, and C agent fails a world class, Subsystem 2 runs a bounded
  information-theoretic reference solver to distinguish insufficient experience $E$ from insufficient compute $C$.

Completion gates govern transitions between subsystems. Subsystem 1 finishes once this specification passes inline
self-review, satisfies the prose scan gate, and receives design sign-off. Subsystem 2 finishes once deterministic
pytest suites verify `ChannelProtocol` permutation invariance, automated solvability filtering, exact
`ResourceLedger` accounting, and `SelfModelProbe` injection across Classes D, C, and R. Subsystem 3 finishes once
each hypothesis H1 through H5 has reproducible ablation evidence across Level A, B, and C baselines recorded on the
$(G, P, E, C)$ Pareto frontier.
