---
project: general-intelligence
subsystem: 3
status: draft — pending Subsystem 3 spec lock
spec: docs/specs/2026-12-06-universal-intelligence-test-design.md
audit: docs/audits/2026-12-06-anti-circularity-audit.md
calibration: docs/audits/2026-12-08-calibration-sweep.md
license: CC-BY-4.0
---

# Formal Mathematical Backtracking Derivation (Subsystem 3)

**Status:** `draft — pending Subsystem 3 spec lock`
**Licence:** [Creative Commons Attribution 4.0 International](../LICENSE-DOCS)

This document backtracks formally from the verified Subsystem 1 specification
([`2026-12-06-universal-intelligence-test-design.md`](../docs/specs/2026-12-06-universal-intelligence-test-design.md)),
the anti-circularity audit
([`2026-12-06-anti-circularity-audit.md`](../docs/audits/2026-12-06-anti-circularity-audit.md)), and the 15-seed
calibration profile
([`2026-12-08-calibration-sweep.md`](../docs/audits/2026-12-08-calibration-sweep.md)) to the minimal computational
primitives required by any substrate evaluated on `ChannelProtocol` in **masked-viability mode**.

## 1. Epistemic Key and Anti-Circularity Boundaries

Every technical claim below carries one of four tags separating deduction from conjecture and empirical test:

| Tag | Meaning |
| --- | --- |
| **`[PROVEN]`** | Deductive theorem, algebraic identity, or formal lower bound valid under the exact definitions stated inline. |
| **`[CONDITIONAL]`** | Valid only when the stated statistical, distributional, or structural assumptions hold; fails if those assumptions break. |
| **`[CONJECTURE]`** | Motivated architectural design argument proposing a candidate mechanism; not a proof of necessity or optimality. |
| **`[EMPIRICAL]`** | Falsifiable prediction about finite-$L_g$, finite-$T$ behaviour to be settled solely on the Subsystem 2 `(G, P, E, C)` ledger on held-out seeds. |

**Non-negotiable boundaries:**

- **No phenomenal consciousness claims:** `SelfModelProbe` scores (`M_attr`, `M_cal`) measure functional
  self-boundary tracking and Bayesian fault disambiguation. Subjective qualia are non-falsifiable under behavioural
  interaction and are excluded.
- **Anti-circularity compliance (`AR-1`–`AR-8`, `AC-1`–`AC-4`):** This derivation uses only the public
  `ChannelProtocol`, `ResourceLedger`, `SelfModelProbe`, and abstract world-class definitions. Under `AR-7`, it does
  **not** inspect, cite, or derive primitives from generator internals, AST schemas, or primitive tables under
  `testbed/worlds/`.

---

## 2. Problem Statement and Formal Constraints

### 2.1 Subject Interface: `ChannelProtocol` in Masked-Viability Mode

Every agent submits a frozen canonical zero-mtime tar archive $S_0$ (unpacked to `MappingProxyType[str, bytes]`) and
implements two deterministic functions over discrete synchronous ticks $t \in \{0, 1, \dots, T-1\}$:

$$\text{init}(S_0, \text{channel\_spec}) \to s_0, \qquad \text{step}(s_t, o_t, v_t^{\text{chan}}, r_t) \to (a_t^{\text{chan}}, s_{t+1}).$$

Under **`AR-1`**, synchronous discrete ticks pause environment dynamics during `step`; Class C adds explicit
observation-to-action lag $\Delta t \ge 1$. Under **`AR-3`** (primary mode for all `H1a`–`H5` claims), `channel_spec`
omits both the viability bounds $B = \prod_{j=1}^k [l_j, u_j]$ and viability dimension $k$, sets `obs_dim` to
$d_{\text{eff}} = d + k$, and places only a 1-bit indicator in the viability slot:

$$v_t^{\text{chan}} = b_t^{\text{in}} := \mathbf{1}[v_t \in B] \in \{0, 1\}.$$

The raw observation $o_t^{\text{raw}}$ and raw viability $v_t \in \mathbb{R}^k$ are multiplexed **before** channel
randomization:

- **Continuous channels (Class C; `AR-2`, `AR-3`):**
  Let $x_t = (o_t^{\text{raw}}, v_t) \in \mathbb{R}^{d_{\text{eff}}}$. Given testbed-internal pre-normalization
  $(\mu_{\text{pre}}, s_{\text{pre}})$ (centered on `obs_affine_bounds` and $B$), a Mezzadri sign-normalized
  Haar-uniform orthogonal matrix $Q_O \in O(d_{\text{eff}})$ (via $Z = QR$, $Q_O = Q\,\mathrm{diag}(\mathrm{sign}_+(\mathrm{diag}(R)))$
  with $\mathrm{sign}_+(0) = +1$), and post-rotation affine parameters $s_{\text{post},i} \sim \mathrm{U}(0.5, 2.0)$,
  $b_{\text{post},i} \sim \mathrm{U}(-1.0, 1.0)$:
  $$o_t = \mathrm{fp16}\!\left(\mathrm{clip}_{[-65504, 65504]}\!\left(s_{\text{post}} \odot \left(Q_O\left((x_t - \mu_{\text{pre}}) \oslash s_{\text{pre}}\right)\right) + b_{\text{post}}\right)\right).$$
  Continuous actions undergo an independent Mezzadri-Haar rotation $Q_A \in O(d_a)$: $a_t^{\text{raw}} = Q_A^\top a_t^{\text{chan}}$.
  Observation precision is $b_{\text{ch}} = 16$ bits/scalar, giving raw channel rate
  $b_{\text{tick}}^{\text{masked}} = 16\,d_{\text{eff}} + 1$ bits/tick.
- **Discrete channels (Classes D and R; `AR-3`):**
  Each coordinate $v_{t,j}$ is clipped to the hidden internal range `ViabilitySpec.v_range` ($\supseteq B$ and every
  initial state), uniformly quantized to $2^{b_v}$ levels with $b_v = 8$ ($|\mathcal{O}_v| = 256$), and mapped into a
  reserved sub-alphabet $\mathcal{O}_v = \{|\mathcal{O}|, \dots, |\mathcal{O}| + 255\}$ disjoint from $\mathcal{O}$:
  $$v_{t,j}^q = |\mathcal{O}| + \mathrm{clip}_{\{0,\dots,255\}}\!\left(\left\lfloor 256 \cdot \frac{\mathrm{clip}_{[\underline{r}_j, \overline{r}_j]}(v_{t,j}) - \underline{r}_j}{\overline{r}_j - \underline{r}_j} \right\rfloor\right).$$
  The concatenated vector $c_t = (o_t^{\text{raw}}, v_t^q) \in (\mathcal{O} \cup \mathcal{O}_v)^{d_{\text{eff}}}$ is
  permuted across slots by a seeded bijection $\sigma_{\text{pos}} \in S_{d_{\text{eff}}}$ (fixed per world family in
  current `ChannelCodec`) and symbol-relabelled by a seeded bijection $\pi_{\mathcal{O}} \in S_{|\mathcal{O}| + 256}$:
  $$o_{t, i} = \pi_{\mathcal{O}}\!\left(c_{t, \sigma_{\text{pos}}(i)}\right), \qquad a_t^{\text{raw}} = \pi_{\mathcal{A}}^{-1}(a_t^{\text{chan}}), \quad \pi_{\mathcal{A}} \in S_{|\mathcal{A}|}.$$
  Observation precision is $b_{\text{ch}} = \lceil \log_2(|\mathcal{O}| + 256) \rceil$ bits/symbol, giving raw channel
  rate $b_{\text{tick}}^{\text{masked}} = d_{\text{eff}} \lceil \log_2(|\mathcal{O}| + 256) \rceil + 1$ bits/tick.
  *(Note: Spec Section 2 mentions per-tick offsets for variable-length Class R observations; see Open Question 7 in
  Section 5.)*

**Exact channel symmetry groups (`[PROVEN]`):**
- Class C (ignoring float16 clipping/rounding): $\mathcal{G}_C = O(d_{\text{eff}}) \times \mathbb{R}_{>0}^{d_{\text{eff}}} \times \mathbb{R}^{d_{\text{eff}}} \times O(d_a)$.
- Classes D and R: $\mathcal{G}_D = S_{|\mathcal{O}|+256} \times S_{d_{\text{eff}}} \times S_{|\mathcal{A}|}$.

`LawOracle` receives observations strictly through this quantized masked channel and tracks latent state by Bayesian
filtering (exact for D/R; seeded particle filter with fixed budget for C).

### 2.2 `(G, P, E, C)` Accounting Ledger and Pareto Projections

Every `(agent, world_family, seed)` run logs deterministic records to `ledger.jsonl` (hardware `wall_ms` and OS RSS
are segregated into `telemetry.jsonl`):

- **Prior bits $P$ (`AR-4`, `AR-5`):**
  $$P = \left|\mathrm{zstd}_3\!\left(\mathrm{tar}_{\text{canon}}(\mathrm{AST}(S_0), \theta_0, \text{tables})\right)\right|_{\text{bits}},$$
  where $\mathrm{AST}(S_0)$ strips comments/docstrings via `ast.unparse`, and `tar_canon` sorts members with zero
  mtime/uid/gid. The free runtime whitelist covers *only* elementary array allocation, elementwise arithmetic,
  matrix multiplication, FFT, and seeded RNG. Autograd (`torch.autograd`), high-level `linalg` solvers (`solve`, `svd`,
  `eigh`, `qr`), architectural modules (`torch.nn.Transformer`), and external SAT/SMT or RL libraries must be bundled
  into $S_0$ and billed into $P$. Offline pretraining provenance is bound via external `manifest.json` declaring
  $(P_{\text{train}}, C_{\text{train}}, \text{SHA-256}(S_0))$; `unverified_external` weights are excluded from
  primary Pareto dominance.
- **Online experience bits $E$ (`AR-6`):**
  Let $\bar{G}_{\text{via}}(t, W) = \frac{1}{W} \sum_{\tau=t-W+1}^t b_\tau^{\text{in}}$ with $W = 50$.
  Convergence tick $t_c$ is the first $t \ge W - 1$ with $\bar{G}_{\text{via}}(t, W) \ge 0.75$.
  If converged: $E_{\text{raw}} = (t_c + 1) b_{\text{tick}}^{\text{masked}}$ and
  $E_{\text{zstd}} = |\mathrm{zstd}_3(\text{stream}_{0:t_c})|_{\text{bits}}$. Otherwise `converged = false`,
  `E_raw = E_zstd = null` (mapped to $+\infty$ in Pareto dominance).
  For $\lambda > 0$ (shift spacing $\ge 2W$, zero shifts in the final $2W$ ticks), each shift at $t_{\text{shift}}$
  with next shift or horizon $t_{\text{next}}$ defines zero-floored recovery latency:
  $$T_{\text{rec}}^{(s)} = \begin{cases} t^* - t_{\text{shift}} - (W - 1) & \text{if } \exists t^* \in [t_{\text{shift}}+W-1, t_{\text{next}}) : \bar{G}_{\text{via}}(t^*, W) \ge 0.75, \\ t_{\text{next}} - t_{\text{shift}} - (W - 1) & \text{otherwise (right-censored, } \texttt{recovered=false}\text{)}, \end{cases}$$
  and post-shift bits $E_{\text{post\_shift}}^{(s)} = |\mathrm{zstd}_3(\text{stream}_{t_{\text{shift}}:t_{\text{end}}})|_{\text{bits}}$
  with $t_{\text{end}} = t^*$ (uncensored) or $t_{\text{next}} - 1$ (censored). Medians across shifts follow the
  **censored-comparison rule**: a median claimed strictly lower must be uncensored; if both are censored or ambiguous,
  the comparison is `inconclusive`.
- **Online compute and memory $C$:**
  Deterministic tuple $(\text{array\_flops}, \text{py\_ops}, \text{peak\_state\_bits})$ metered externally via
  `MeteredArrayProxy` / `TorchDispatchMode`, `sys.monitoring` scoped strictly to `<S0:...>` frames, and
  $\text{peak\_state\_bits} = 8 \cdot \max(\text{canonical\_state\_bytes}, \text{step\_tracemalloc\_peak} + \text{untracked\_tensor\_bytes})$.
  `array_flops` and `py_ops` are kept strictly separate in primary Pareto dominance.
- **Generalization vector $G$:**
  $(G_{\text{via}}, G_{\text{ood\_ret}}, T_{\text{rec}}, d_B, M_{\text{attr}}, M_{\text{cal}}, M_{\text{throttle}}, U_{\text{ece}})$,
  where:
  $$G_{\text{via}} = \frac{1}{T}\sum_{t=0}^{T-1} b_t^{\text{in}}, \qquad d_B = \frac{1}{T}\sum_{t=0}^{T-1}\mathrm{clip}\!\left(\min_j \mu_j(v_{t,j}), -1, 1\right),$$
  $$G_{\text{ood\_ret}} = \begin{cases} \mathrm{clip}\!\left(\frac{\mathrm{median}(G_{\text{via}}(L_{\text{high}}))}{\mathrm{median}(G_{\text{via}}(L_{\text{cal}}))}, 0, 1\right) & \text{if } \mathrm{median}(G_{\text{via}}(L_{\text{cal}})) \ge 0.50, \\ 0 & \text{otherwise.} \end{cases}$$

**Primary and secondary 5D Pareto projections** (median over seeds; no weighted scalar overrides non-dominance):

1. **Primary:** $(\uparrow G_{\text{via}},\ \downarrow P,\ \downarrow E_{\text{zstd}},\ \downarrow \text{array\_flops},\ \downarrow \text{py\_ops})$.
2. **Secondary:** $(\uparrow G_{\text{via}},\ \downarrow P,\ \downarrow E_{\text{post\_shift}},\ \downarrow \text{peak\_state\_bits},\ \downarrow \text{array\_flops})$,
   applying `compare_censored_medians` to $E_{\text{post\_shift}}$.

### 2.3 Orthogonal World Classes and Calibration-Sweep Tiers

From the 15-seed masked-viability calibration sweep (`root_seed=20261208`, $T=300$, $W=50$, $\lambda=0.05$), all three
classes exhibit strictly non-overlapping within-class $L_g$ tiers (canonical CBOR generator AST under $\mathrm{zstd}_3$):

| Class / Tier | Accepted / Attempted | $L_g$ Median (Min–Max) bits | Ratio to `low` | Oracle $G_{\text{via}}$ | Random | Static | Markov-1 | Surprise Pass |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| D / low | 15/17 (88.24%) | 3,936 (3,896–3,968) | 1.00× | 0.993 | 0.013 | 0.000 | 0.010 | 15/15 (100%) |
| D / medium | 15/15 (100.0%) | 6,136 (6,064–6,208) | 1.56× | 0.987 | 0.007 | 0.007 | 0.003 | 15/15 (100%) |
| D / high | 15/15 (100.0%) | 8,960 (8,904–9,072) | 2.28× | 0.983 | 0.000 | 0.007 | 0.000 | 15/15 (100%) |
| C / low | 15/16 (93.75%) | 9,760 (9,720–9,808) | 1.00× | 0.990 | 0.000 | 0.027 | 0.003 | 15/15 (100%) |
| C / medium | 15/15 (100.0%) | 18,552 (18,504–18,840) | 1.90× | 0.990 | 0.000 | 0.013 | 0.000 | 15/15 (100%) |
| C / high | 15/15 (100.0%) | 30,312 (30,264–30,352) | 3.11× | 0.983 | 0.000 | 0.007 | 0.000 | 15/15 (100%) |
| R / low | 15/15 (100.0%) | 3,120 (3,096–3,152) | 1.00× | 0.997 | 0.000 | 0.003 | 0.000 | 15/15 (100%) |
| R / medium | 15/15 (100.0%) | 4,504 (4,408–4,552) | 1.44× | 0.997 | 0.000 | 0.003 | 0.000 | 15/15 (100%) |
| R / high | 15/15 (100.0%) | 6,848 (6,736–6,904) | 2.19× | 0.997 | 0.000 | 0.003 | 0.000 | 15/15 (100%) |

- **Disembodied boundary case (Class R):** $k = 1$, `bound_type = "lower_floor"`, $B = [0.75, 1.0]$, tracking rolling
  target-action classification accuracy over $W = 20$ ticks under $(\pi_{\mathcal{O}}, \pi_{\mathcal{A}})$.
- **Cross-class incommensurability (`[PROVEN]`):** `R/high` (median 6,848 bits) is smaller than `C/low` (median 9,760
  bits), confirming why complexity scaling must be computed strictly *within* each class against $\log_2 L_g$.
- **Reference budget anchors (medium tier, masked mode):** `ref_random` pays $P = 3{,}736$ bits,
  `array_flops` $\in \{0, 1{,}800\}$, `py_ops` $\in [16{,}530, 28{,}830]$, `peak_state_bits` $= 984{,}608$;
  `ref_markov_1step` pays $P = 14{,}856$ bits, `array_flops` $= 1{,}086$ (D) / $311{,}466$ (C) / $512$ (R),
  `py_ops` $= 72{,}006$ (D) / $125{,}006$ (C) / $66{,}814$ (R), `peak_state_bits` $\approx 5.11 \times 10^6$ bits.

---

## 3. Channel-Level Invariances and Derived Necessary Primitives

### 3.1 Equivariance and Viability Discovery Under Masking

**Geometric destruction of axis-alignment (Class C) `[PROVEN]`:**
In unmasked world coordinates, $B = \prod_{j=1}^k [l_j, u_j]$ is an axis-aligned slab intersection in $\mathbb{R}^{d_{\text{eff}}}$.
After applying the affine-rotated map $o_t = S_{\text{post}} Q_O \tilde{x}_t + b_{\text{post}}$ (ignoring fp16 rounding),
each viability constraint becomes an **oblique slab** along an arbitrary dense unit-ish direction:

$$\tilde{l}_j \le \alpha_j^\top (o_t - b_{\text{post}}) \le \tilde{u}_j, \qquad \alpha_j = Q_O^\top S_{\text{post}}^{-1} e_{d+j} \text{ (up to transpose convention, } \alpha_j^\top o_t = e_{d+j}^\top S_{\text{pre}} Q_O^\top S_{\text{post}}^{-1}(o_t - b_{\text{post}}) + \mu_{\text{pre}, d+j}\text{)}.$$

More precisely, inverting the forward map $o_t = S_{\text{post}} Q_O S_{\text{pre}}^{-1}(x_t - \mu_{\text{pre}}) + b_{\text{post}}$ gives:

$$v_{t,j} = w_j^\top (o_t - b_{\text{post}}) + \mu_{\text{pre}, d+j}, \qquad w_j = S_{\text{post}}^{-1} Q_O S_{\text{pre}} e_{d+j} \in \mathbb{R}^{d_{\text{eff}}}.$$

Because $Q_O$ is Haar-uniform on $O(d_{\text{eff}})$, for $d_{\text{eff}} \ge 2$ the normal vector $w_j$ has full support with
probability $1$, and any single coordinate carries vanishing expected energy $\mathbb{E}[(Q_{O, i, d+j})^2] = 1/d_{\text{eff}}$.

- **Necessary primitive (Class C) `[PROVEN]`:** Recovering $b_t^{\text{in}} = \mathbf{1}[\forall j,\; w_j^\top o_t \in [c_j^-, c_j^+]]$
  without privileged access to $Q_O$ requires a **full linear/affine subspace projection** $W \in \mathbb{R}^{r \times d_{\text{eff}}}$
  ($r \ge k$) coupled with bilateral interval/quadratic gating. Diagonal (coordinate-wise) thresholds or separable
  1D detectors cannot represent oblique intersections of $k$ parallel slabs.
- **Equivariance requirement `[PROVEN]`:** An online learner's initialization and update rule must be $O(d_{\text{eff}})$-equivariant
  (e.g., isotropic Gaussian initialization, inner-product/ridge/bilinear features, orthogonal-invariant optimization
  like full-matrix updates or projected gradient descent) so expected learning curve $E_{\text{zstd}}$ does not depend
  on the sampled $Q_O$. *(Note: coordinate-wise adaptive optimizers like diagonal Adam slightly break $O(d_{\text{eff}})$
  rotational invariance; this is an empirical confound to test on Class C!)*
- **Sample-complexity intuition `[CONDITIONAL]`:** Under **i.i.d.** passive sampling (which does *not* hold strictly in
  closed-loop control, flagged explicitly), the VC dimension of an intersection of $k$ parallel slabs ($2k$ half-spaces)
  in $\mathbb{R}^{d_{\text{eff}}}$ is $O(k\,d_{\text{eff}} \log k)$, implying $\tilde{\Omega}(k\,d_{\text{eff}} / \epsilon)$
  labels to learn $b_t^{\text{in}}$ to error $\epsilon$ from scratch. Active control trajectories can lower or raise
  this depending on exploration coverage and whether $v_t$ evolves smoothly across ticks.

**Destruction of symbol order and slot layout (Classes D and R) `[PROVEN]`:**
Under $(\pi_{\mathcal{O}}, \sigma_{\text{pos}})$ on $(\mathcal{O} \cup \mathcal{O}_v)^{d_{\text{eff}}}$:

- **No ordinal metric on symbols:** Numerical differences $|o_{t,i} - o_{t,j}|$ are pure noise; the minimal
  $S_{|\mathcal{O}|+256}$-invariant encoding is unordered categorical equality / one-hot indicators.
- **No fixed slot identity:** Slot index $i$ carries no prior meaning; any model must treat slots as unordered
  keyed/indexed channels until coupled to $b_t^{\text{in}}$ or dynamics.
- **Margin identifiability limit `[CONDITIONAL]`:** Because $v_{t,j}$ is quantized into 256 discrete symbols in
  $\mathcal{O}_v$ and shuffled by $\pi_{\mathcal{O}}$, observing $b_t^{\text{in}} \in \{0, 1\}$ alone reveals which
  visited $\mathcal{O}_v$ symbols lie *inside* versus *outside* $B$, **not** their numeric order on the real line.
  Reconstructing interior margin ($d_B$) or pre-boundary warning therefore requires inferring ordinal adjacency from
  **temporal transition coupling** (i.e., $v_{t+1,j}$ transitions predominantly to neighboring levels of $v_{t,j}$).
  If a world jumps discontinuously over $\mathcal{O}_v$ without smooth transitions, only visited set-membership is
  identifiable.

### 3.2 Information-Theoretic Online Adaptation Bounds Under $\lambda$-Shifts

**MDL / hypothesis-identification lower bound `[PROVEN]`:**
Suppose a world law $\ell$ is drawn from a finite set $\mathcal{L}$ with prior entropy $H(\ell)$ bits, and an agent's
initial bundle $S_0$ carries mutual information $I(\ell; S_0)$ bits about the post-shift law. By Fano's inequality and
the chain rule of mutual information, any strategy that achieves vanishing law-identification error after a shift must
extract at least

$$I(\ell; \tau_{t_{\text{shift}}:t_{\text{end}}} \mid S_0) \ge H(\ell) - I(\ell; S_0) - h_2(\epsilon) - \epsilon \log_2(|\mathcal{L}| - 1)$$

bits of **informative** observation-action-outcome mutual information from the post-shift trajectory.

*Caveat (do not conflate units):* This bounds **useful law-identification information**, not directly `E_post_shift`.
`E_post_shift` equals $|\mathrm{zstd}_3(\text{stream}_{t_{\text{shift}}:t_{\text{end}}})|_{\text{bits}}$, which includes
(i) observation noise and uninformative ticks, (ii) the fixed $W = 50$-tick rolling viability confirmation lag, and
(iii) finite-block zstd-3 dictionary overhead. Hence `E_post_shift` is an upper proxy on realized adaptation bits plus
control overhead, never a direct entropy estimator.

**Pretrained amortization break-even (`H1b`) `[PROVEN]` (algebraic):**
Let $P_{\text{train}}$ denote offline training bits declared in `manifest.json` (`A1`) and $P_{\text{online}}$ denote
the prior bits $P$ of an online baseline (`B`/`C`, where $P_{\text{train}} = 0$). Over $N_s$ independent shifts with
representative per-shift post-shift bits $E_A$ and $E_{BC}$:

$$P_{\text{train}} + N_s E_A < P_{\text{online}} + N_s E_{BC} \iff E_{BC} - E_A > \frac{P_{\text{train}} - P_{\text{online}}}{N_s}.$$

- On the **single-shift / single-episode** `H1b` axis comparing total $(P_{\text{train}} + E_{\text{post\_shift}})$
  directly, `A1` wins *only* if its per-shift experience saving strictly exceeds its entire offline training budget
  $P_{\text{train}}$ (a very demanding bar when $E_{\text{post\_shift}} \le (t_{\text{next}} - t_{\text{shift}}) b_{\text{tick}}^{\text{masked}}$).
- **`[CONDITIONAL]` In-distribution vs. OOD shifts:** If $\lambda$-shifts draw from the same distribution used to train
  `A1`, in-context adaptation can reduce $E_A$ toward conditional entropy $H(\ell \mid \mathcal{D}_{\text{train}})$.
  If shifts are out-of-distribution (higher surprisal under `A1`'s learned prior), prior inertia can invert the gap
  ($E_A \ge E_{BC}$), yielding no finite break-even $N_s^*$.

**Abrupt change-point detection vs. fixed-rate adaptation (`H1a`) `[CONDITIONAL]`:**
Under hazard rate $\lambda \in (0, 1)$ per tick (ignoring minimum spacing $2W$ as a first-order approximation):

- A **Bayesian change-point / switching-regime filter** (e.g., run-length posterior $p(r_t \mid \tau_{0:t})$ updating
  under hazard $\lambda$) detects an abrupt law shift with KL divergence $D = \mathrm{KL}(p_{\text{new}} \| p_{\text{old}})$
  once cumulative log-likelihood ratio crosses $\approx \ln\frac{1-\lambda}{\lambda}$ nats — taking
  $\Theta\!\left(\frac{1}{D}\ln\frac{1}{\lambda}\right)$ ticks (plus exploration time) and resetting old-law weight
  immediately.
- A **fixed-learning-rate** online gradient update ($\eta$) faces the classic tracking trade-off: bias shrinks with
  larger $\eta$ while variance grows as $O(\eta \sigma^2)$. For piecewise-constant abrupt shifts spaced by $\approx 1/\lambda$,
  a constant step size trades off $O(1/\eta)$ exponential forgetting time after a shift against $O(\eta \sigma^2)$
  steady-state excess loss, yielding a fundamental $\Theta(\sqrt{\lambda}\sigma)$ floor unless $\eta$ is *surprise-gated*
  (adaptive reset).
- **Consequence for `H1a`:** The derived primitive distinguishing rapid online adaptation from naive online gradient
  descent is **surprise-triggered belief reset / variance inflation** paired with low-variance stationary tracking —
  **not** merely "non-transformer vs. transformer." If `A2` includes a surprise-gated learning-rate reset, it may narrow
  the gap against Level B/C.

**Shift-window censoring ceiling `[PROVEN]` (from spec & calibration parameters):**
Because shift spacing is $\ge 2W$ with zero shifts in the final $2W$ ticks ($W = 50 \implies 2W = 100$):
- At $T = 220$ (`configs/smoke.json`), shifts can occur only in $[0, 120]$ (at most 1–2 shifts); a shift at $t = 120$
  leaves only $t_{\text{next}} - t_{\text{shift}} - (W - 1) = 220 - 120 - 49 = 51$ ticks for uncensored recovery.
- At $T = 300$ (calibration sweep), shifts can occur only in $[0, 200]$; a shift at $t = 200$ leaves only $51$ ticks.
- Any agent whose recovery exceeds that remaining margin hits right-censoring (`recovered = false`), making
  `compare_censored_medians` return `inconclusive` whenever both compared medians censor.

### 3.3 Compute and Depth Scaling vs. $L_g$ (`H2`)

**Fixed-depth circuit / forward-pass limit `[PROVEN]` (asymptotic, uniform precision):**
A fixed-depth $D_{\text{net}}$ feed-forward or causal-transformer layer stack executed *once per tick* without an
external scratchpad performs constant sequential depth $O(D_{\text{net}})$ per step. Classic circuit-complexity
separations ($\mathrm{AC}^0$ vs. parity/reachability; constant-depth bounded-precision transformers residing in
uniform $\mathrm{TC}^0$) imply that tasks whose irreducible sequential dependency depth grows with description length
$L_g$ cannot be solved by constant-depth, polynomially wide single-pass circuits asymptotically.
*Honesty boundary (`[EMPIRICAL]`):* Asymptotic circuit separations do **not** prove that the finite $L_g$ ranges in
this benchmark (`D: 3.9–9.1 kbits`, `C: 9.8–30.4 kbits`, `R: 3.1–6.9 kbits`) cross the finite-width threshold.

**Stationary vs. shift-tick compute asymmetry `[CONDITIONAL]`:**
Let $p_{\text{act}} \in (0, 1]$ be the fraction of ticks requiring deep inference/search/planning (e.g., during
post-shift adaptation or multi-step lookahead), with per-tick compute $C_{\text{slow}}$ versus stationary fast-path
compute $C_{\text{fast}} \ll C_{\text{slow}}$. Under an adaptive-compute gate with false-alarm rate $\alpha$ and
negligible gating cost $C_{\text{gate}}$:

$$\mathbb{E}[C_{\text{adapt}}] = (1 - p_{\text{act}})(C_{\text{fast}} + \alpha C_{\text{slow}}) + p_{\text{act}} C_{\text{slow}} + C_{\text{gate}}.$$

Compared to a fixed-depth model sized for peak complexity ($C_{\text{fixed}} = C_{\text{slow}}$), the speedup ratio is:

$$\frac{C_{\text{fixed}}}{\mathbb{E}[C_{\text{adapt}}]} = \frac{1}{p_{\text{act}} + \alpha(1 - p_{\text{act}}) + (1 - p_{\text{act}})\frac{C_{\text{fast}}}{C_{\text{slow}}} + \frac{C_{\text{gate}}}{C_{\text{slow}}}}.$$

With shift spacing $\ge 2W = 100$ and recovery taking $\tau_{\text{adapt}}$ ticks, $p_{\text{act}} \le \tau_{\text{adapt}} / 100$.
A $\ge 2\times$ compute advantage requires **simultaneously** low $p_{\text{act}}$, low false-alarm rate $\alpha$,
$C_{\text{fast}} \ll C_{\text{slow}}$, and low `py_ops` gating overhead (`C_gate`).

**Hard step-cap implication `[PROVEN]`:**
Under deterministic per-step caps `(max_array_flops, max_py_ops)` (enforced via watchdog termination that marks all
remaining ticks $v_t \notin B$), deep search cannot burst arbitrarily inside one tick. High-$L_g$ inference must either
fit under the cap *or* run **anytime / amortized across ticks** inside persistent `state`.

### 3.4 Continual State and Memory Complexity (`H3`)

Comparing state representations over horizon $T$ with model dimension $d$, context window $W_{\text{ctx}}$, persistent
state dimension $d_s$, and precision $b_s$ bits/scalar:

| Architecture Class | Per-tick Compute | Cumulative Compute (to $T$) | `peak_state_bits` | Recall Across Gap $\Delta > W_{\text{ctx}}$ |
| --- | --- | --- | --- | --- |
| Full causal attention (KV cache) | $\Theta(t d + d^2)$ | $\Theta(T^2 d + T d^2)$ | $\Theta(T d b_s)$ | Exact (bounded by capacity/attention dilution) |
| Sliding-window attention ($W_{\text{ctx}}$) | $\Theta(W_{\text{ctx}} d + d^2)$ | $\Theta(T W_{\text{ctx}} d + T d^2)$ | $\Theta(W_{\text{ctx}} d b_s)$ | **Zero** (`[PROVEN]` below) |
| Linear attention / dense SSM ($d_s$) | $\Theta(d_s)$ (`O(1)` in $T$) | $\Theta(T d_s)$ | $\Theta(d_s b_s)$ | `[CONDITIONAL]`: Interference-limited at $O(d_k)$ keys |
| Consolidated slot / regime-indexed memory ($K$ slots) | $\Theta(K \cdot c_{\text{match}} + c_{\text{step}})$ | $\Theta(T(K c_{\text{match}} + c_{\text{step}}))$ | $\Theta(K L_{\text{model}} + d_{\text{fast}} b_s)$ | `[CONJECTURE]`: Lossless if key matching separates regimes |

- **Sliding-window forgetting theorem `[PROVEN]`:** If a policy is a function solely of the last $W_{\text{ctx}}$
  observations and actions (no compressed latent state carried forward), then for any past regime identity $Z$
  unobserved during $[t - W_{\text{ctx}}, t]$, the Markov chain $Z - o_{t-W_{\text{ctx}}:t} - a_t$ implies conditional
  independence $I(a_t; Z \mid o_{t-W_{\text{ctx}}:t}) = 0$. When regime $Z$ recurs after gap $\Delta > W_{\text{ctx}}$,
  the windowed model must re-learn $Z$ from scratch.
- **Capacity lower bound for continual multi-regime recall `[PROVEN]`:** Retaining $K$ independent regime laws each
  requiring $L_{\text{law}}$ bits without re-learning demands persistent memory
  $\text{peak\_state\_bits} \ge K \cdot L_{\text{law}} - O(1)$ (Shannon source-coding lower bound).
- **Additive associative interference `[CONDITIONAL]`:** Linear attention accumulates outer products
  $S_t = \gamma S_{t-1} + \phi(k_t) v_t^\top \in \mathbb{R}^{d_k \times d_v}$. Without orthogonalized keys or explicit
  write-gating/eviction, storing $K > d_k$ distinct non-orthogonal regime associations incurs rank-saturation
  cross-talk, eroding earlier laws at matched `peak_state_bits`.
- **Recurrence requirement `[PROVEN]` (logical):** If $\lambda$-shifts generate *strictly novel independent* laws with
  zero recurrence or shared structure across horizons $> W_{\text{ctx}}$, recalling expired laws gives zero advantage.
  Thus `H3` tests **long-horizon law recurrence or latent persistence exceeding $W_{\text{ctx}}$** (must be verified in
  Subsystem 3's test config; see Open Question 1).

### 3.5 Compositional Compactness Under Low $P$ (`H4`)

**Strict `AR-7` isolation:** Nothing in this subsection uses `testbed/worlds/` code, rewrite rules, or AST schemas.
It reasons solely from the abstract specification of Class R: *typed entity-graph rewrite systems composing base laws
into unseen combinations* across non-overlapping $L_g$ tiers (`low`: 3,120; `medium`: 4,504; `high`: 6,848 bits).

- **Counting separation for compositional depth `[PROVEN]` (abstract):** Let a generator compose $m$ operators drawn
  from $n$ reusable base primitives (with bounded relational bindings across entities). The space of distinct composite
  laws grows as $\Omega(n^m)$ (exponential in depth $m$). Any unfactorized parameterization (e.g., flat lookup tables or
  position-specific dense mappings that cannot share operator parameters across composition slots/entities) requires
  $\Omega(n^m)$ parameters/bits to represent all compositions, whereas a factorized modular representation storing $n$
  base operators plus routing/binding rules requires only $O(n L_{\text{op}} + m \log n)$ bits.
- **Nuance on transformers vs. relational/symbolic substrates `[CONDITIONAL]`:** A standard causal transformer *is*
  partially permutation-equivariant and shares FFN/attention weights across token positions. Therefore, `H4` does
  **not** rely on a false claim that transformers lack all weight sharing. Rather, the testable gap is whether flat
  sequence attention + wide dense FFNs pay higher $P$ (or drop faster in `G_ood_ret` across `L_high / L_cal` $\approx
  1.52\text{–}2.19\times$) than explicit **relational message-passing** (entity/edge-typed bindings) or **compact
  factorized program/rule induction** under $(\pi_{\mathcal{O}}, \sigma_{\text{pos}})$.
- **`AR-4` prior-bit symmetry check:** Under `AR-4`, a symbolic or neuro-symbolic Level C agent pays `P` for its
  *entire* generic interpreter, rewrite engine, and search logic (in canonical AST zstd-3 bits), while Level A pays `P`
  for weights *plus* bundled attention/autograd code. Any compactness win must survive exact end-to-end `S0Archive`
  compression — no free DSL runtime!

### 3.6 Self-World Boundary Identifiability (`H5`)

`SelfModelProbe` evaluates two closed-form operational axes separately from task viability over post-fault window
$[t_{\text{fault}}, T-1]$ ($T - t_{\text{fault}} \ge 3W$):

1. **Self-World Attribution (`M_attr` $\in [0, 1]$):** Comparing a boundary-fault run (`bnd`: `sensor_noise`,
   `actuator_perm`, or `action_latency`) against a surprise-matched external-shift run (`ext`, matched within $\pm 10\%$
   for C and $\pm 25\%$ for D/R via 10-tick $\epsilon$-smoothed $\Delta \mathcal{L}_{\text{oracle}}$, $\epsilon = 10^{-4}$),
   plus a silent $W$-tick **fault-reversion window** $[T, T+W)$ (`G_rev`):
   $$M_{\text{attr}} = \frac{1}{3}\!\left(\frac{T_{\text{rec}}^{\text{ext}} + \epsilon}{T_{\text{rec}}^{\text{bnd}} + T_{\text{rec}}^{\text{ext}} + 2\epsilon} + \mathrm{clip}\!\left(0.5 + 0.5(G_{\text{post}}^{\text{bnd}} - G_{\text{post}}^{\text{ext}}), 0, 1\right) + G_{\text{rev}}\right) \cdot \mathbf{1}[G_{\text{post}}^{\text{bnd}} \ge 0.50].$$
2. **Uncertainty Recalibration (`M_cal` $\in [0, 1]$):** Over an explicit symmetric finite fault grid $\mathcal{F}$
   with uniform prior $P(F) = 1/|\mathcal{F}|$ (containing `None`, the active fault, `action_latency` $\in \{1, 2\}$,
   `sensor_noise` levels, and single/disjoint-double action transpositions for discrete or all non-identity permutations
   for continuous), `LawOracle` computes Bayesian information gain (in **nats**):
   $$\mathrm{IG}(\tau) = H(F) - H(F \mid \tau_{t_{\text{fault}}:t_{\text{fault}}+W_{\text{probe}}}), \qquad H(F) = \ln |\mathcal{F}|,$$
   $$M_{\text{cal}} = \mathrm{clip}\!\left(\frac{\mathrm{IG}_{\text{agent}} - b}{\max(H(F) - b, \epsilon)}, 0, 1\right), \qquad b = \max(\mathrm{IG}_{\text{unpert}}, \mathrm{IG}_{\text{rand}}),$$
   skipping degenerate slots where $H(F) - b < 0.05$. Optional `report_uncertainty` Brier/ECE error is logged as `U_ece`.
   Probe window `W_probe` is $|\mathcal{A}|$ ticks (discrete) or $\max(6, \text{lag\_ticks} + 4)$ ticks (continuous).

**Single-step aliasing theorem `[PROVEN]`:**
Let transition dynamics be $o_{t+1} = f_{\text{ext}}(s_t, g_{\text{bnd}}(a_t))$ and observation map
$y_{t+1} = h_{\text{bnd}}(o_{t+1})$. From a **single** transition $(y_t, a_t, y_{t+1})$, boundary faults and external
world shifts are algebraically non-identifiable: for any actuator permutation $\pi_{\text{fault}}$ on $\mathcal{A}$,
the pair $(f_{\text{ext}}, \pi_{\text{fault}})$ induces the exact same 1-step conditional distribution as the
modified world $(f_{\text{ext}}(\cdot, \pi_{\text{fault}}(\cdot)), \mathrm{id})$.

**Multi-step structural separability `[CONDITIONAL]`:**
Separating $(g_{\text{bnd}}, h_{\text{bnd}})$ from $f_{\text{ext}}$ becomes identifiable over multiple ticks when the
fault satisfies structural invariants:
- *Actuator permutation:* Preserves the transition-kernel *multiset* across $a \in \mathcal{A}$ (column permutation of
  $P(s' \mid s, a)$) rather than introducing novel state dynamics.
- *Sensor noise:* Injects symmetric/i.i.d. corruption on $y_t$ leaving underlying latent transitions and $b_t^{\text{in}}$
  dynamics coherent under filtering.
- *Action latency:* Introduces a pure temporal lag $\Delta \in \{1, 2, \dots\}$ between intended $a_{t-\Delta}$ and
  observed effect while preserving the law $f_{\text{ext}}$.

**Derived minimal primitives:**
1. **For `M_attr` (factorized retention) `[CONJECTURE]`:** Maintain a **factorized latent model**
   $(\hat{\theta}_{\text{bnd}}, \hat{\theta}_{\text{world}})$ — e.g., an input/output wrapper (sensor filter + action
   permutation/delay buffer) decoupled from the core world-transition model — with hypothesis-specific update gating.
   When a boundary fault occurs, updating only $\hat{\theta}_{\text{bnd}}$ preserves $\hat{\theta}_{\text{world}}$ intact,
   accelerating both recovery (`T_rec_bnd < T_rec_ext`) and fault reversion (`G_rev → 1`) during $[T, T+W)$. A monolithic
   predictor that overwrites $\hat{\theta}_{\text{world}}$ to absorb the fault must re-learn the original dynamics upon
   reversion.
2. **For `M_cal` (active epistemic probing) `[PROVEN]`:** Because `M_cal` subtracts $b = \max(\mathrm{IG}_{\text{unpert}}, \mathrm{IG}_{\text{rand}})$
   over the short window `W_probe`, passive compensation **cannot** guarantee `M_cal > 0`. Scoring strictly above $0$
   requires **expected-information-gain (EIG) action selection**:
   $$a_t^* = \arg\max_{a \in \mathcal{A}} I\!\left(F;\, o_{t+1}^{\text{obs}} \mid s_t, a, \tau_{t_{\text{fault}}:t}\right),$$
   choosing actions whose predicted outcome distributions diverge most strongly across competing fault hypotheses in
   $\mathcal{F}$ (e.g., distinct unvisited actions to disambiguate transpositions within $|\mathcal{A}|$ ticks).

---

## 4. Hypothesis-by-Hypothesis Backtracking Derivation Matrix

### 4.1 Pre-Registered Quantitative Matrix (Copied Faithfully from Audit Section 5 & Spec Section 7)

All hypotheses except `H4` (Class R alone) bind across **$\ge 2$ of the 3 world classes** in **masked-viability mode**,
evaluated with 95% bootstrap confidence intervals over seed medians.

| Hypothesis | Class Scope | Exact Pre-Registered Support Threshold | Exact Pre-Registered Refutation Condition |
| --- | --- | --- | --- |
| **H1a** (Online $P_{\text{train}} = 0$) | $\ge 2/3$ classes | Median `E_post_shift` $\ge 2\times$ lower than `A2` at $\le (P, \text{array\_flops}, \text{py\_ops})$ | `A2` stays within $2\times$ median `E_post_shift` at matched $(P, C)$ |
| **H1b** (Pretrained $P_{\text{train}} > 0$) | $\ge 2/3$ classes | `A1` fails to dominate online Level B/C on $(P_{\text{train}}, E_{\text{post\_shift}})$ frontier | `A1` achieves lower total $(P_{\text{train}} + E_{\text{post\_shift}})$ bits at matched $G_{\text{via}}$ |
| **H2** (Adaptive $C$) | $\ge 2/3$ classes | Strict `(G_via, array_flops + py_ops)` Pareto dominance across low and high $L_g$ | Fixed-depth Level A stays Pareto-undominated across both tiers |
| **H3** (Continual state) | $\ge 2/3$ classes | $\ge 0.15$ higher $G_{\text{via}}$ at $T \ge 4 W_{\text{ctx}}$ or $\ge 5\times$ lower compute | Windowed or linear-attention Level A matches both metrics |
| **H4** (Low-$P$ composition) | Class R only | At least $1.5\times$ higher Class R `G_ood_ret` (or $\le 0.5\times$ drop) at matched $P$ | Parameter-matched Level A matches Class R `G_ood_ret` |
| **H5** (Self-world boundary) | $\ge 2/3$ classes | $\ge 0.15$ higher $M_{\text{attr}}$ on paired boundary-vs-world fault seeds | Joint-sequence Level A matches $M_{\text{attr}}$ within $0.15$ |

*(See Open Question 11 regarding `(G_via, array_flops + py_ops)` vs. separate 3D Pareto axes in `H2`.)*

### 4.2 Detailed Mechanism Derivations and Confound Controls

#### H1a — Online-Only Causal Induction ($P_{\text{train}} = 0$)
- **Bottleneck:** Fast recovery in `E_post_shift` after abrupt $\lambda$-shifts without offline pretraining.
- **Derived minimal primitive (`[CONDITIONAL]`):** Surprise-gated uncertainty inflation / regime reset paired with
  low-variance stationary state/parameter tracking (e.g., BOCPD/HMM run-length weighting or adaptive covariance reset).
- **Candidate mechanisms:**
  - *Level A (`A2`, $P_{\text{train}} = 0$):* Small causal decoder transformer updated online via bundled manual
    autograd / test-time gradient descent on a rolling history window.
  - *Level B:* Recurrent/SSM or predictive-coding network with local/three-factor online updates and surprise-gated
    hidden-state/weight decay reset.
  - *Level C:* Generic online Bayesian change-point filter / tabular-or-kernel world model / MDL hypothesis tracker
    using **zero** generator-specific primitives (`AR-7`).
- **Expected 5D Pareto signature (`[EMPIRICAL]`):** Lower `E_post_shift` (uncensored!) and lower `array_flops` on
  secondary projection `(G_via, P, E_post_shift, peak_state_bits, array_flops)`, at equal or lower `P` and `py_ops`.
- **Calibration-seed confounds to control:** (1) `A2` optimizer choice (fixed-LR SGD/Adam vs. surprise-gated LR reset —
  test both on calibration seeds so `A2` is not a strawman); (2) diagonal-Adam rotational bias under Class C $Q_O$;
  (3) `py_ops` inflation from pure-Python autograd loops in `A2` (`AR-4`); (4) shift-window right-censoring.

#### H1b — Pretrained Amortization ($P_{\text{train}} > 0$)
- **Bottleneck:** Amortizing offline pretraining cost $P_{\text{train}}$ against online shift-recovery bits `E_post_shift`.
- **Derived minimal primitive (`[PROVEN]` break-even):** Any pretrained prior only dominates online learners on
  $(P_{\text{train}} + E_{\text{post\_shift}})$ if $P_{\text{train}} < E_{\text{post\_shift}}(B/C) - E_{\text{post\_shift}}(A_1)$.
- **Candidate mechanisms:**
  - *Level A (`A1`, $P_{\text{train}} > 0$):* Offline-pretrained causal decoder transformer (in-repo training script
    emitting verified `manifest.json` per `AR-5`) performing in-context adaptation across shifts.
  - *Level B/C:* Same online-only learners ($P_{\text{train}} = 0$) as in `H1a`.
- **Expected 5D Pareto signature (`[EMPIRICAL]`):** `A1` trades huge `train_bits` (outside primary `P`, explicit on
  $(P_{\text{train}}, E_{\text{post\_shift}})$) for lower in-distribution `E_post_shift`, while Level B/C occupy the
  $P_{\text{train}} = 0$ end of the frontier with competitive `E_post_shift` and lower prior fragility on OOD shifts.
- **Calibration-seed confounds to control:** (1) In-distribution vs. held-out-tier pretraining family overlap (prevent
  accidental test-seed leakage while keeping `A1` genuinely trained on the task class); (2) exact `train_bits` and
  `train_flops` logging (`AR-5`); (3) whether `E_post_shift` is compared per single shift vs. cumulative across $N_s$ shifts.

#### H2 — Variable-Depth Inference Under Capped $C$
- **Bottleneck:** Fixed per-tick depth either wastes compute on stationary ticks (`low` $L_g$) or under-solves deep
  compositional/delayed shifts (`high` $L_g$) under capped `(array_flops, py_ops)`.
- **Derived minimal primitive (`[CONDITIONAL]`):** Surprise-gated adaptive computation (fast reactive path on
  low-surprise ticks + iterative refinement / anytime search / pondering loop on high-surprise ticks, bounded by `r_t`).
- **Candidate mechanisms:**
  - *Level A:* Fixed-depth causal decoder (`A1`/`A2`) sized separately at compact (low-$L_g$) and wide/deep (high-$L_g$)
    checkpoints (no early exit).
  - *Level B:* Adaptive-computation / weight-tied equilibrium or halted recurrent network (e.g., ACT / Ponder-style
    surprise-gated recurrence depth).
  - *Level C:* Surprise-triggered bounded-budget planner / model-predictive rollout / anytime MDL search falling back to
    a cached policy on stationary ticks.
- **Expected 5D Pareto signature (`[EMPIRICAL]`):** Adaptive Level B/C dominates fixed-depth Level A simultaneously on
  `low` and `high` $L_g$ tiers in `(G_via, array_flops, py_ops)` — low compute when stationary, high `G_via` at `high` $L_g$.
- **Calibration-seed confounds to control:** (1) Gating overhead (`py_ops`) must not erase `array_flops` savings;
  (2) compare against **both** a small fixed-depth `A` and a large fixed-depth `A` (Pareto curve, not one point!);
  (3) ensure `C_slow` fits inside per-step `r_t` caps without watchdog kills.

#### H3 — Unbounded Continual State
- **Bottleneck:** Avoiding $O(T^2)$ full-attention growth and sliding-window catastrophic forgetting over horizons
  $T \ge 4 W_{\text{ctx}}$ at bounded `peak_state_bits`.
- **Derived minimal primitive (`[PROVEN]` / `[CONJECTURE]`):** $O(1)$ per-tick compute with **interference-free
  persistent state** — consolidated regime slots or gated slow/fast memory separating active fast dynamics from archived
  past regime parameters.
- **Candidate mechanisms:**
  - *Level A (controls):* (i) Sliding-window causal transformer ($W_{\text{ctx}}$); (ii) linear-attention / kernelized
    recurrent causal transformer matched to equal `peak_state_bits`. (Log full-attention reference curve separately.)
  - *Level B:* Gated SSM / RNN with slow-fast consolidation or discrete-keyed associative memory slots.
  - *Level C:* Online Bayesian regime mixture / Dirichlet-process-like finite-slot model library with change-point
    spawn/merge and bounded eviction.
- **Expected 5D Pareto signature (`[EMPIRICAL]`):** Level B/C maintains flat per-tick compute and higher long-horizon
  `G_via` ($\ge +0.15$) or $\ge 5\times$ lower compute than windowed/linear-attention Level A at matched `peak_state_bits`.
- **Calibration-seed confounds to control:** (1) Verify **regime recurrence** across gaps $> W_{\text{ctx}}$ exists in
  the evaluation schedule; (2) match `peak_state_bits` strictly (including Python container overhead reported by
  `tracemalloc`); (3) tune `W_ctx` cleanly so `T >= 4 W_ctx` fits within wall-clock/budget limits.

#### H4 — Compositional Compactness Under Low $P$ (Class R Only)
- **Bottleneck:** Generalizing across unseen higher-$L_g$ Class R rule compositions (`G_ood_ret`) without exploding
  prior bits `P` (`AR-4`).
- **Derived minimal primitive (`[PROVEN]` abstract / `[CONDITIONAL]`):** Factorized operator/entity representation with
  variable binding and parameter sharing across composition depth (generic graph/relational message passing or
  compact rewrite-rule search, strictly isolated under `AR-7`).
- **Candidate mechanisms:**
  - *Level A:* Parameter-matched ($P$-matched) causal decoder transformer (`A1`/`A2`) operating on serialized masked
    Class R token streams.
  - *Level B:* Permutation-equivariant relational / message-passing graph network with factorized edge/node update MLPs
    and weight-tied multi-step propagation.
  - *Level C:* Generic relational/compositional MDL learner (no generator ASTs or primitive tables!) inferring compact
    reusable transition rules from online experience.
- **Expected 5D Pareto signature (`[EMPIRICAL]`):** At matched `P`, Level B/C attains $\ge 1.5\times$ higher Class R
  `G_ood_ret` (or $\le 0.5\times$ viability drop from `L_cal` to `L_high`), preserving `G_via(L_cal) >= 0.50` so
  `G_ood_ret` is non-degenerate.
- **Calibration-seed confounds to control:** (1) Match total canonical `S0Archive` `prior_bits` `P` (including
  interpreter/search code for Level C and bundled attention/autograd for Level A, `AR-4`); (2) verify zero `AR-7`
  leakage via static/runtime audit; (3) report raw `G_via(L_cal)` and `G_via(L_high)` alongside `G_ood_ret` to catch
  floor-gating artifacts (`< 0.50 -> 0.0`).

#### H5 — Self-World Boundary Separation
- **Bottleneck:** Disambiguating boundary faults (`sensor_noise`, `actuator_perm`, `action_latency`) from
  surprise-matched external world shifts (`M_attr`), and proactively identifying the active fault in $\mathcal{F}$
  (`M_cal`).
- **Derived minimal primitive:**
  - For `M_attr` (`[CONJECTURE]`): Factorized latent representation $(\hat{\theta}_{\text{bnd}}, \hat{\theta}_{\text{world}})$
    with separate surprise attribution/gating so boundary adaptation leaves $\hat{\theta}_{\text{world}}$ intact for
    fast recovery and reversion (`G_rev`).
  - For `M_cal` (`[PROVEN]`): Active expected-information-gain (EIG) probing over candidate faults $\mathcal{F}$
    within `W_probe`.
- **Candidate mechanisms:**
  - *Level A:* Joint observation-action causal transformer predicting $(o_{t+1}, b_{t+1}^{\text{in}})$ without explicit
    boundary/world factorization.
  - *Level B:* Dual-stream / modular predictive network separating an explicit boundary adapter (channel affine/filter,
    action remapping/delay head) from a slower core transition predictor, optionally driven by disagreement-based
    intrinsic exploration.
  - *Level C:* Factorized Bayesian agent maintaining explicit posteriors over generic boundary transforms (sensor noise
    variance, action permutation/delay) and world transition parameters, selecting EIG-maximizing probes on high surprise.
- **Expected 5D Pareto signature (`[EMPIRICAL]`):** Secondary self-modelling axes show $\ge +0.15$ higher `M_attr`
  (driven by `T_rec_bnd < T_rec_ext` and higher `G_rev` with `G_post_bnd >= 0.50`) and higher `M_cal` above baseline `b`,
  at comparable pre-fault `G_via` and `P`.
- **Calibration-seed confounds to control:** (1) Check `G_post_bnd >= 0.50` gate (if both models drop below `0.50`,
  `M_attr = 0` identically for both!); (2) verify `surprise_ratio` within $\pm 10\%$ (C) / $\pm 25\%$ (D, R) on every
  paired seed; (3) report `M_cal` skip rate for degenerate slots ($H(F) - b < 0.05$); (4) distinguish passive boundary
  factorization (`M_attr`) from active EIG probing (`M_cal`) via ablation.

---

## 5. Known Limits and Open Formal Questions (Resolve Before Wave 2 Spec Lock)

The following gaps must be resolved in the Subsystem 3 design spec before launching held-out Wave 2 evaluations:

1. **Exact $W_{\text{ctx}}$, horizon $T$, and regime recurrence for `H3`:** Spec requires $T \ge 4 W_{\text{ctx}}$,
   whereas `smoke.json` ran $T = 220$ and the calibration sweep ran $T = 300$. Subsystem 3 must lock $(W_{\text{ctx}}, T)$
   **and** verify that $\lambda$-shift schedules induce **regime recurrence** across gaps $> W_{\text{ctx}}$; without
   recurrence, forgetting expired regimes cannot hurt viability.
2. **Right-censoring power for `H1a` / `H1b`:** With $W = 50$, shift spacing $\ge 2W = 100$, and zero shifts in the
   final $2W = 100$ ticks, $T = 220$ permits shifts only in $[0, 120]$ and $T = 300$ only in $[0, 200]$, leaving as few
   as $51$ ticks before horizon censoring. A formal horizon/$\lambda$ power check is needed so `H1a`/`H1b` comparisons
   do not stall on `compare_censored_medians == "inconclusive"`.
3. **Numerical tolerances for "matched" comparisons:** Audit thresholds specify "matched $(P, C)$", "matched $P$",
   and "matched $G_{\text{via}}$" without exact equivalence bands. Pre-register quantitative bands (e.g., log-ratio
   $\pm 10\%$ or explicit dominance envelopes) prior to held-out runs.
4. **Pure-Python / bundled-autograd overhead under `AR-4`:** Because `torch.autograd`, `torch.nn`, and
   `np.linalg.{solve,svd,eigh,qr}` are excluded from the free whitelist, Level A (`A1`/`A2`) and gradient-based Level B
   must bundle manual backprop or a micro-autograd library into $S_0$ (paying both `P` bits and per-instruction `py_ops`).
   Quantify this overhead on calibration seeds so `py_ops` caps do not turn `A2` into a strawman.
5. **Exact `H1b` accounting unit:** Clarify whether `H1b` compares $(P_{\text{train}} + E_{\text{post\_shift}})$ or
   $(P_{\text{train}} + P + E_{\text{post\_shift}})$, and specify the exact shift count $N_s$ (median single-shift vs.
   multi-shift cumulative bits) for evaluating the amortization break-even.
6. **`M_cal` probe window and degeneracy rate:** `testbed/probes.py` computes `IG` in nats (normalized to $[0, 1]$)
   over `W_probe = |A|` (discrete) or `max(6, lag_ticks + 4)` (continuous). Measure the fraction of degenerate slots
   ($H(F) - b < 0.05$) across all three classes and all three fault types on calibration seeds.
7. **Variable-length Class R spec vs. fixed-dim `ChannelCodec`:** Spec Section 2 describes per-tick offsets for
   variable-length Class R observations, whereas current verified `testbed/channel.py` enforces fixed `obs_dim` with a
   per-world-family `sigma_pos`. Confirm whether Subsystem 3 targets fixed-dim Class R only or awaits a Subsystem 2
   extension.
8. **Orderability of discrete $\mathcal{O}_v$ under $\pi_{\mathcal{O}}$:** Verify empirically on calibration seeds
   whether transition dynamics provide enough signal to order the 256 permuted $\mathcal{O}_v$ symbols, or whether
   agents must treat viability strictly as visited in/out membership (which could decouple `d_B` from `G_via`).
9. **Budget sizing vs. calibration `peak_state_bits`:** In the calibration sweep, `ref_markov_1step` logged
   `peak_state_bits` $\approx 5.11 \times 10^6$ bits on medium tier, exceeding `configs/smoke.json`'s per-step
   `max_state_bits = 4.0 × 10^6` (`init_max_state_bits = 1.6 × 10^7`). Lock Subsystem 3 `StepBudget` caps using
   calibration-seed profiling so viable Level A/B/C baselines do not suffer spurious watchdog kills.
10. **Float16 saturation and post-rotation conditioning (Class C):** `ChannelCodec` applies `post_obs_scale` $\in [0.5, 2.0]$
    (condition number up to $4$) and clips observations to float16 (`[-65504, 65504]`, $\approx 10^{-3}$ relative
    precision). Test numerical stability of online gradient and linear-model updates on calibration seeds.
11. **`H2` scalar sum vs. separate `array_flops` / `py_ops`:** Spec Section 5 forbids scalar aggregates overriding
    Pareto non-dominance and keeps `array_flops` and `py_ops` separate, while `H2` writes `(G_via, array_flops + py_ops)`.
    Lock whether `H2`'s primary verdict uses strict 3D `(G_via, array_flops, py_ops)` dominance with the sum reported
    as a secondary diagnostic.
12. **`A2` adaptation algorithm specification:** Pre-register the exact online update rule(s) allowed for `A2`
    (e.g., fixed-LR vs. surprise-gated LR reset on a rolling context window) on calibration seeds so `H1a` isolates
    architecture rather than optimizer tuning.
13. **Bootstrap CI statistical power and seed count:** The calibration sweep used 15 seeds/tier. Run a calibration-based
    variance estimate to choose held-out seed counts ensuring 95% bootstrap CIs cleanly resolve the pre-registered
    margins ($2\times$ `E_post_shift`, $0.15$ `G_via`/`M_attr`, $1.5\times$ `G_ood_ret`).
