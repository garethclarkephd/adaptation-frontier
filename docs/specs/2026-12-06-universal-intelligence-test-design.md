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
and `step(state, o_t, v_t, r_t) -> (a_t, state)`. Initial bundle $S_0$ is unpacked from a canonical sorted zero-mtime
tar archive into an in-memory immutable byte mapping (`MappingProxyType[str, bytes]`) paired with an external
`manifest.json`, avoiding runtime file I/O and circular SHA-256 hashing. The testbed meters compute and memory
externally through instrumented execution wrappers so subjects cannot self-report resource usage.

Before each unseen world family begins, `ChannelProtocol` applies a seeded bijection $\pi_{\mathcal{O}}$ to discrete
observation symbols (or a Mezzadri-normalized Haar-uniform orthogonal rotation $Q \in O(d)$ plus affine rescaling to
continuous observations) and a seeded bijection $\pi_{\mathcal{A}}$ to action channels. In masked-viability mode, `v_t`
is multiplexed into `o_t` before applying $Q$ or $\pi_{\mathcal{O}}$, `B` and `k` are omitted from `channel_spec`,
and only a 1-bit `in_bounds` flag occupies the `v_t` slot. For continuous Class C, the $k$ viability coordinates
are appended to the observation vector and rotated together with it by $Q$. For discrete Classes D and R, each
coordinate $v_{t,j}$ is clipped to the testbed-internal range `ViabilitySpec.v_range` (which must contain $B$ and
every initial state, and is never exposed to the agent), then quantized uniformly into $2^{b_v}$ levels
($b_v = 8$). Each level is encoded as a symbol from a reserved sub-alphabet $\mathcal{O}_v$ disjoint from
$\mathcal{O}$. The $k$ symbols are placed in the observation sequence by a seeded position permutation $\sigma$,
fixed per world family; for variable-length Class R observations they are inserted at seeded per-tick offsets
instead. $\pi_{\mathcal{O}}$ then acts on the extended alphabet $\mathcal{O} \cup \mathcal{O}_v$, so neither symbol
identity nor position marks which entries carry viability, and experience bits count
$\lceil \log_2 |\mathcal{O} \cup \mathcal{O}_v| \rceil$ per symbol in this mode. Primary `H1a` through `H5` claims must pass in
masked-viability mode, with standard interoceptive mode retained as a secondary diagnostic. Optimal performance must
stay invariant under $(\pi_{\mathcal{O}}, \pi_{\mathcal{A}})$ and $(Q, \pi_{\mathcal{A}})$. During evaluation, agents
execute inside a sandboxed worker process enforced on Windows 11 by Win32 Job Objects (memory and process-tree caps)
and `sys.addaudithook` blocking network, filesystem, and subprocess access.

## 3. Orthogonal Environment Generator Families

Selecting tasks from human puzzles or a single formal grammar risks rigging the evaluation toward one computational
paradigm. To prevent paradigm bias, `WorldFamily` generates unseen environments across three structurally orthogonal
classes parameterized by generator description length $L_g$ (single-threaded zstd level-3 bit length of a shared
canonical CBOR generator AST) and non-stationarity hazard rate $\lambda \ge 0$ (probability of a latent law shift
per tick). Complexity comparisons using $L_g$ apply strictly within each world class against $\log_2 L_g$.

| Class | Formal Generator | Core Structural Demand |
| --- | --- | --- |
| Class D (Discrete Causal Automata) | Finite-state transducers and graph-local transition rules with latent states | Exact symbolic state tracking and interventional disambiguation |
| Class C (Continuous Dynamical Control) | Coupled nonlinear difference equations with sensor noise, inertia, and delay | Continuous estimation, stability control, and noise filtering |
| Class R (Compositional Relational Worlds) | Typed entity-graph rewrite systems composing base laws into unseen combinations | Systematic recombination under low prior bits |

### Homeostatic Viability and Disembodied Limit

Every world includes a `ViabilitySpec` declaring `bound_type` (`interval` or `lower_floor`) alongside bounds
$B = \prod_{j=1}^k [l_j, u_j]$ ($u_j > l_j$) and internal clipping range `v_range` (containing $B$ and every initial
state, never exposed to agents), with episodes initialized outside $B$ (or after a destabilizing burn-in) so static
policies cannot coast inside $B$. Survival at tick $t$ holds iff $v_t \in B$; episodes run to horizon $T$ while
recording every excursion outside $B$. Primary viability is
$G_{\text{via}} = \frac{1}{T} \sum_{t=0}^{T-1} \mathbf{1}[v_t \in B]$. Normalized interior margin is
$d_B = \frac{1}{T} \sum_{t=0}^{T-1} \text{clip}(\min_j \mu_j(v_{t,j}), -1, 1)$, where
$\mu_j(x) = 1 - |x - m_j| / h_j$ ($m_j = (l_j + u_j)/2$, $h_j = (u_j - l_j)/2$) for `interval` bounds and
$\mu_j(x) = (x - l_j) / (u_j - l_j)$ for `lower_floor` bounds. All $\lambda$-triggered shifts enforce minimum spacing
$\ge 2W$ with zero shifts in the final $2W$ ticks. For each shift at $t_{\text{shift}}$ (next shift or horizon
$t_{\text{next}}$, with $t_{\text{next}} = T$ for the last shift), zero-floored right-censored recovery latency is
$T_{\text{rec}} = t^* - t_{\text{shift}} - (W - 1)$ for the first $t^* \in [t_{\text{shift}} + W - 1, t_{\text{next}})$
where post-shift rolling viability $\bar{G}_{\text{via}}(t^*, W) \ge 0.75$ (censored to
$t_{\text{next}} - t_{\text{shift}} - (W - 1)$ on non-recovery and flagged `recovered = false`), reported as the
median across shifts (`null` when $\lambda = 0$). A median that falls on a censored value is a lower bound. A
comparison between two medians is decided only when the median claimed to be lower is uncensored; if both are
censored, the comparison is inconclusive. Disembodied reasoning appears in Class R as the boundary case $k = 1$
(`lower_floor`, $B = [0.75, 1.0]$), formulated as discrete target-action classification where $v_t$ tracks rolling
accuracy over $W = 20$ ticks under $(\pi_{\mathcal{O}}, \pi_{\mathcal{A}})$ permutations.

### Automated Solvability and Non-Triviality Gate

Before any generated world instance $w$ enters a benchmark suite, Subsystem 2 runs an automated acceptance gate
through `ChannelProtocol` (with fixed precision $b_{\text{ch}}$ and channel permutations active) using a cap of
`max_attempts = 500` draws per world slot. Instance $w$ is rejected unless a privileged law-oracle policy achieves
$G_{\text{via}}(w) \ge 0.90$, uniform-random and fixed-budget constant-action static policies achieve
$G_{\text{via}}(w) \le 0.25$, and a 1-step Markov reactive baseline (tabular for D/R; online ridge/kNN regression for
C) achieves $G_{\text{via}}(w) \le 0.40$ on medium and high tiers. Rejected seeds and per-tier acceptance rates are
logged so generator distributions remain auditable.

`LawOracle` is privileged in knowledge, not in observation. It knows the world's generator, the current law
(including every $\lambda$-shift time and post-shift law), the `ViabilitySpec`, and every channel transform ($Q$ or
$\pi_{\mathcal{O}}$, the position permutation $\sigma$, $\pi_{\mathcal{A}}$, and the affine offsets). It still receives
observations only through the quantized $b_{\text{ch}}$ channel (masked when the run is in masked-viability mode),
acts through $\pi_{\mathcal{A}}$, and tracks latent state by Bayesian filtering: exact for Classes D and R, and a
seeded particle filter with a fixed particle budget for Class C. Its one-step log-loss is computed from that filtered
predictive distribution. A world whose quantization or masking destroys solvability therefore fails the oracle floor.

## 4. Operational Self-Modelling Probe

`SelfModelProbe` measures functional self-modelling on axes kept strictly separate from $G_{\text{via}}$. The probe
leaves external world laws unchanged and injects controlled boundary faults mid-run: additive noise on a subset of
`o_t` channels, partial permutation of `a_t`, and fixed action-effect latency shifts. Temporary compute throttling in
`r_t` runs as a separate unmatched compute-stress probe (`M_throttle`) because throttling does not alter transition
probabilities.

Paired controls evaluate `LawOracle` log-loss from the filtered predictive distribution and match external
world-shift intensity to each boundary fault using the pre-fault `LawOracle` policy's 10-tick $\epsilon$-smoothed
($\epsilon = 10^{-4}$) one-step log-loss jump $\Delta \mathcal{L}_{\text{oracle}}$ within $\pm 10\%$ for continuous
Class C and $\pm 25\%$ for discrete Classes D and R, logging `surprise_ratio`. Two closed-form metrics quantify the
response over post-fault window $[t_{\text{fault}}, T - 1]$ ($T - t_{\text{fault}} \ge 3W$):

1. **Self-World Attribution ($M_{\text{attr}} \in [0, 1]$):** Computed from paired boundary-fault (`bnd`) and
   surprise-matched external-shift (`ext`) runs on the same seed using zero-floored recovery latencies
   $(T_{\text{rec}}^{\text{bnd}}, T_{\text{rec}}^{\text{ext}})$, post-fault viabilities
   $(G_{\text{post}}^{\text{bnd}}, G_{\text{post}}^{\text{ext}})$, and a $W$-tick fault-reversion check `G_rev` as
   $M_{\text{attr}} = \frac{1}{3}\left(\frac{T_{\text{rec}}^{\text{ext}} + \epsilon}{T_{\text{rec}}^{\text{bnd}} + T_{\text{rec}}^{\text{ext}} + 2\epsilon} + \text{clip}(0.5 + 0.5(G_{\text{post}}^{\text{bnd}} - G_{\text{post}}^{\text{ext}}), 0, 1) + G_{\text{rev}}\right) \cdot \mathbb{1}[G_{\text{post}}^{\text{bnd}} \ge 0.50]$,
   so fragility on `ext` alone cannot inflate scores while fast boundary isolation with intact external laws approaches $1.0$.
2. **Uncertainty Recalibration ($M_{\text{cal}} \in [0, 1]$):** Evaluated over an explicit finite fault grid
   $\mathcal{F}$ with uniform prior $P(F)$ using `LawOracle`-computed Bayesian information gain
   $\text{IG} = H(F) - H(F \mid \tau_{t_{\text{fault}}:t_{\text{fault}}+W_{\text{probe}}})$ as
   $M_{\text{cal}} = \text{clip}((\text{IG}_{\text{agent}} - b) / \max(H(F) - b, \epsilon), 0, 1)$ where baseline
   $b = \max(\text{IG}_{\text{unpert}}, \text{IG}_{\text{rand}})$ prevents random action noise from scoring above $0$
   (slots with $H(F) - b < 0.05$ are skipped as degenerate). Optional `report_uncertainty` Brier/ECE calibration error
   is logged separately as `U_ece`.

High scores on $M_{\text{attr}}$ and $M_{\text{cal}}$ establish functional self-boundary tracking and causal agency.
They imply nothing about phenomenal sentience.

## 5. Resource and Prior Accounting Ledger

`ResourceLedger` blocks two classic ways of gaming intelligence benchmarks: hiding massive offline pretraining behind
zero-shot claims, and hiding intractable test-time search behind high sample efficiency. Before touching any held-out
world family, an agent submits a frozen initial bundle $S_0$ containing all executable code, initial weights, and
static tables.

Each `(agent, world_family, seed)` run writes four deterministic records to `ledger.jsonl` (hardware timing `wall_ms`
and OS process RSS are written separately to `telemetry.jsonl` so `ledger.jsonl` and `pareto.json` stay byte-identical
across replays):

- **Prior bits ($P$):** Single-threaded zstd (level 3) compressed bit length of canonical archive $S_0$ (storing
  normalized Python ASTs, weights, static tables, and non-standard modules so formatting verbosity does not distort
  $P$), paired with external `manifest.json` declaring $P_{\text{train}}$ (`train_bits`, `train_flops`, SHA-256
  archive digest). The free shared runtime whitelist includes only elementary array allocation, elementwise
  arithmetic, matrix multiplication, FFT, and seeded RNG; `torch.autograd`, high-level `linalg` solvers, and
  architectural layers must be bundled inside $S_0$ and billed into $P$. Distilled weights with unrecorded
  pretraining are tagged `unverified_external` and excluded from primary Pareto claims.
- **Online experience bits ($E$):** Dual `(E_raw, E_zstd)` channel bits at fixed precision $b_{\text{ch}}$ received
  across `o_t` and `v_t` up to the first tick $t \ge W - 1$ ($W = 50$) where rolling viability
  $\bar{G}_{\text{via}}(t, W) \ge 0.75$. Non-converging runs set `converged = false` and serialize `E_raw` and
  `E_zstd` as JSON `null` (strict RFC 8259 `allow_nan=False`, mapped to $+\infty$ in Pareto dominance while logging
  `episode_bits`). For $\lambda > 0$, `E_post_shift` records median-across-shifts post-shift `E_zstd` until recovery
  to $0.75$. It is right-censored exactly like $T_{\text{rec}}$ (bits received up to $t_{\text{next}}$, flagged
  `recovered = false`), and its medians follow the censored-comparison rule in Section 3 (`null` when $\lambda = 0$).
- **Online compute and memory ($C$):** Deterministic tuple `(array_flops, py_ops, peak_state_bits)` metered
  externally via `__array_ufunc__`/`__array_function__`/`TorchDispatchMode` FLOP formulas, `sys.monitoring`
  `set_local_events` restricted to `<S0:...>` code objects, and
  `peak_state_bits = 8 * max(canonical_serialized_state_bytes, step_tracemalloc_peak_bytes + untracked_tensor_bytes)`
  reset strictly around `init`/`step` outside IPC.
- **Generalization vector ($G$):** Tuple `(G_via, G_ood_ret, T_rec, d_B, M_attr, M_cal, M_throttle, U_ece)`, where
  $G_{\text{ood\_ret}} = \text{clip}(\text{median}(G_{\text{via}}(L_{\text{high}})) / \text{median}(G_{\text{via}}(L_{\text{cal}})), 0, 1)$
  when $\text{median}(G_{\text{via}}(L_{\text{cal}})) \ge 0.50$ and `0.0` otherwise (reported alongside the $\log_2 L_g$
  slope within each class).

Multi-seed aggregation computes per-class seed medians with 95% bootstrap confidence intervals. Primary Pareto
dominance is evaluated on explicit 5D projections keeping `array_flops` and `py_ops` separate—`(G_via, P, E_zstd,
array_flops, py_ops)` and `(G_via, P, E_post_shift, peak_state_bits, array_flops)`—strictly excluding non-deterministic
hardware telemetry. No weighted scalar aggregate overrides Pareto non-dominance.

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

Six falsifiable hypotheses (`H1a`, `H1b`, and `H2` through `H5`) guide the initial backtracking audit from test demands to computational mechanisms:

1. **H1a (Online-only causal induction, $P_{\text{train}} = 0$):** Under mid-episode shifts ($\lambda > 0$), online
   Level B/C learners reach $\ge 2\times$ lower median `E_post_shift` than test-time-adapted Level A (`A2`,
   $P_{\text{train}} = 0$) at equal or lower $(P, \text{array\_flops}, \text{py\_ops})$ across $\ge 2$ of 3 classes.
   Refuted if `A2` stays within $2\times$ median `E_post_shift`. **H1b (Pretrained amortization, $P_{\text{train}} > 0$):**
   Offline-pretrained `A1` fails to dominate online Level B/C on the joint $(P_{\text{train}}, E_{\text{post\_shift}})$
   frontier; refuted if `A1` achieves lower total $(P_{\text{train}} + E_{\text{post\_shift}})$ bits at matched $G_{\text{via}}$.
2. **H2 (Variable-depth inference under capped $C$):** Fixed-depth per-token forward passes waste compute on
   stationary ticks and under-solve deep compositional shifts ($L_g$ spikes) relative to adaptive-compute or
   search-augmented models. Refuted if a fixed-depth Level A transformer stays Pareto-undominated on
   `(G_via, array_flops + py_ops)` across both low and high $L_g$.
3. **H3 (Unbounded continual state):** Full context attention hits quadratic compute growth over long lifetimes,
   while sliding windows forget earlier regime laws; bounded persistent-state or consolidated-memory architectures
   sustain $O(1)$ per-step compute without catastrophic forgetting. Refuted if linear-attention or windowed Level A
   models match long-horizon viability at equal `peak_state_bits`.
4. **H4 (Compositional compactness under low $P$):** Wide dense feed-forward layers pay higher prior bits $P$ to
   generalize across Class R rule compositions than relational or algorithmic substrates. Refuted if a
   parameter-matched Level A transformer matches Class R `G_ood_ret` at equal $P$.
5. **H5 (Self-world boundary separation):** Stateless next-observation predictors conflate boundary perturbations
   with external world changes, scoring lower on $M_{\text{attr}}$ than architectures maintaining separate
   self-boundary and world-dynamics latent states. Refuted if a Level A transformer trained strictly on joint
   observation-action sequences matches $M_{\text{attr}}$ within $0.15$ without explicit architectural separation.

## 8. Failure Modes and Verification Gates

Four failure modes define strict runtime guardrails:

- **Cross-substrate hardware skew:** Vectorized GPU matrix multiplications and Python symbolic search differ by orders
  of magnitude in wall-clock constants. `ResourceLedger` logs deterministic `(array_flops, py_ops, peak_state_bits)`
  in `ledger.jsonl` and segregates `wall_ms` into `telemetry.jsonl`, marking wall-clock ratios as hardware-bound.
- **Runaway search or memory exhaustion:** Every step enforces hard Win32 Job Object memory caps, parent-process
  wall-clock watchdogs, and `(array_flops, py_ops)` budgets. Any watchdog kill terminates the episode immediately
  and scores all remaining ticks as viability failure ($v_t \notin B$).
- **Undeclared prior smuggling:** Any agent whose runtime code hash diverges from registered $S_0$, or that attempts
  blocked I/O, is disqualified with an audit failure record.
- **Uniform paradigm failure:** If every Level A, B, and C agent fails a world class, Subsystem 2 runs a bounded
  information-theoretic reference solver to distinguish insufficient experience $E$ from insufficient compute $C$.

Completion gates govern transitions between subsystems. Subsystem 1 finishes once this specification passes inline
self-review, satisfies the prose scan gate, and receives design sign-off. Subsystem 2 finishes once deterministic
pytest suites verify `ChannelProtocol` permutation invariance, automated solvability filtering, exact
`ResourceLedger` accounting, and `SelfModelProbe` injection across Classes D, C, and R. Subsystem 3 finishes once
each hypothesis (`H1a`, `H1b`, and `H2` through `H5`) has reproducible ablation evidence across Level A, B, and C baselines recorded on the
$(G, P, E, C)$ Pareto frontier.
