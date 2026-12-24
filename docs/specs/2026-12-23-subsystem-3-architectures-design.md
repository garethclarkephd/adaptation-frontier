---
project: adaptation-frontier
subsystem: 3
status: proposed — pending sign-off
spec: docs/specs/2026-12-06-universal-intelligence-test-design.md
audit: docs/audits/2026-12-06-anti-circularity-audit.md
derivation: derivation/2026-12-23-backtracking-derivation.md
license: CC-BY-4.0
---

# Subsystem 3 Design Specification: Comparative Architectures and Hypothesis Suites

**Status:** `proposed — pending sign-off`  
**Licence:** [Creative Commons Attribution 4.0 International](../../LICENSE-DOCS)

This specification locks the shared architecture roster, packaging contract, budget/horizon profiles, disjoint seed
splits, and pre-registered statistical rules for Subsystem 3 (`agents/` and evaluation suites) before Wave 2 coding
begins. It builds on:

- [`docs/specs/2026-12-06-universal-intelligence-test-design.md`](2026-12-06-universal-intelligence-test-design.md)
- [`docs/audits/2026-12-06-anti-circularity-audit.md`](../audits/2026-12-06-anti-circularity-audit.md)
- [`derivation/2026-12-23-backtracking-derivation.md`](../../derivation/2026-12-23-backtracking-derivation.md)

No phenomenal consciousness or subjective-qualia claims are made. All primary hypothesis claims (`H1a`, `H1b`, and
`H2`–`H5`) run strictly in **masked-viability mode** (`AR-3`).

---

## 1. Shared Agent Interface and `agents/` Packaging Contract

Every Subsystem 3 baseline lives in `agents/<agent_id>/` and executes exclusively inside the Subsystem 2 sandbox:

```text
agents/
  shared/                     # Optional pure-NumPy helper modules copied into S0 at pack time (billed into P!)
  <agent_id>/
    agent.py                  # Required entry module defining init(s0, channel_spec) and step(state, o_t, v_t, r_t)
    manifest.json             # External AgentManifest (agent_id, s0_sha256, train_bits, train_flops, provenance)
    train.py                  # Required for P_train > 0 (AR-5): deterministic in-repo trainer producing weights + manifest
    weights.bin               # Optional packed float32/float16 weight buffer (included in S0Archive -> P)
```

Binding rules:

1. **No free shared library (`AR-4`):** Helpers under `agents/shared/` are copied into each agent's `S0Archive` when
   packed, so every line of reusable neural/autograd/inference code is billed into that agent's `prior_bits` (`P`).
2. **Pure sanitized NumPy runtime:** All Level A, B, and C agents execute on the `testbed/sandbox.py` NumPy facade
   (no `torch`, no `scipy`, no `numpy.linalg.{solve,svd,eigh,qr}`). Gradient-based agents bundle explicit backward
   passes or a compact micro-autograd inside `S0`.
3. **Strict `AR-7` isolation:** No file under `agents/` may import `testbed.worlds` or embed generator AST schemas,
   primitive tables, or exact generator equations. Static AST checks and runtime `sys.meta_path` guards enforce this.
4. **In-repo pretraining provenance (`AR-5`):** Any agent with `train_bits > 0` or `train_flops > 0` is produced by
   `agents/<agent_id>/train.py` using pretraining seeds strictly disjoint from both calibration and held-out suites,
   recording exact `train_bits`, `train_flops`, and `s0_sha256` into `manifest.json` (`provenance = "verified_in_repo"`).
5. **No peeking at `ChannelSpec` internals:** In masked-viability mode, `channel_spec.viability_bounds` and
   `viability_dim` are `None`; `v_t` is `(0.0,)` or `(1.0,)`. Agents must discover survival-relevant dimensions from
   `o_t` and `v_t` alone.

---

## 2. Candidate Architecture Roster (Level A / B / C)

To satisfy `AC-4` (no strawman transformer controls) while staying practical under the current `timebox_until: 2026-12-27`
and single-threaded sanitized NumPy execution, Subsystem 3 ships a focused, minimal-complete roster:

### Level A — Transformer Controls

| ID | Role | $P_{\text{train}}$ | Key Mechanism | Hypotheses |
| --- | --- | --- | --- | --- |
| `a1_tx_small` | Offline-pretrained causal decoder (compact) | $> 0$ | Standard multi-head causal attention + MLP, context `W_ctx = 64`, in-context adaptation | `H1b`, `H2` (low-$L_g$), `H4` ($P$-matched) |
| `a1_tx_large` | Offline-pretrained causal decoder (wide/deep) | $> 0$ | Higher depth/width fixed-depth decoder, context `W_ctx = 64` | `H2` (high-$L_g$) |
| `a2_tx_online` | Online test-time-adapted causal decoder | $0$ | Same causal decoder architecture updated online from scratch on rolling window `W_ctx = 64` with **fixed pre-registered optimizer rule** (SGD/Adam with constant LR tuned on calibration seeds; ablation flag logs surprise-gated LR reset separately) | `H1a`, `H2`, `H4`, `H5` |
| `a3_tx_window` | Sliding-window causal transformer | $0$ (or $>0$ twin) | Hard truncation at `W_ctx = 64` | `H3` |
| `a3_tx_linattn` | Linear-attention causal transformer | $0$ (or $>0$ twin) | Kernelized positive-feature associative state matched to Level B/C `peak_state_bits` | `H3` |

### Level B — Non-Transformer Learnable Networks

| ID | Role | $P_{\text{train}}$ | Key Mechanism | Hypotheses |
| --- | --- | --- | --- | --- |
| `b1_ssm_consolidate` | Online gated SSM / RNN with slow-fast consolidation | $0$ | Diagonal/gated recurrence with $O(1)$ per-tick compute, surprise-gated plasticity reset, and bounded slow-fast memory slots | `H1a`, `H1b`, `H3` |
| `b2_adaptive_rnn` | Surprise-gated adaptive-depth recurrent network | $0$ | Fast 1-step path when one-step surprise is low; weight-tied iterative halting loop (up to `K_max` steps, bounded by `r_t`) on high surprise | `H2`, `H1a` |
| `b3_rel_mpnn` | Permutation-equivariant relational message-passing network | $0$ | Shared node/edge update weights applied iteratively across entity-slot embeddings (variable binding via shared weights under low `P`) | `H4`, `H1a` |
| `b4_dual_boundary` | Dual-stream boundary/world predictive network | $0$ | Separate fast boundary adapter (channel affine/filter, action remapping/delay head) and slower world-dynamics predictor, gated by prediction error Attribution | `H5`, `H1a` |

### Level C — Non-Neural and Hybrid Substrates

| ID | Role | $P_{\text{train}}$ | Key Mechanism | Hypotheses |
| --- | --- | --- | --- | --- |
| `c1_active_bayes` | Factorized online Bayesian world model + EIG prober | $0$ | Generic discrete transition / continuous linear-plus-residual Kalman-like filter with change-point reset; factorized posterior over generic boundary faults $\mathcal{F}$ with expected-information-gain probing when surprise spikes | `H1a`, `H1b`, `H2`, `H5` |
| `c2_mdl_synth` | Generic MDL rule / table-compression learner | $0$ | Searches compact generic state-transition / relational rewrite hypotheses strictly over channel symbols (zero imports or primitive tables from `testbed/worlds/` per `AR-7`), with surprise-triggered anytime refinement | `H1a`, `H1b`, `H2`, `H4` |
| `c3_regime_mix` | Bounded-slot online Bayesian regime mixture | $0$ | Finite library of $M$ compressed regime parameter slots with change-point spawn, likelihood-based recall, and LRU/evidence eviction (`O(M)` bounded state) | `H3`, `H1a`, `H1b` |

*Note on `H1a` attribution:* Because `b1_ssm_consolidate` and `c1_active_bayes` may include surprise-gated resets while
vanilla `a2_tx_online` uses fixed LR, calibration ablations will also run a surprise-gated-LR variant of `a2_tx_online`
(tagged `a2_tx_online_sg` as a secondary diagnostic control) so `H1a` separates inductive-bias differences from
reset-gating alone (derivation insight).

---

## 3. Resolution of Open Formal Questions (Pre-Wave 2 Spec Lock)

All 13 open questions from [`derivation/2026-12-23-backtracking-derivation.md`](../../derivation/2026-12-23-backtracking-derivation.md)
are resolved below as the baseline contract:

| # | Question | Locked Decision |
| --- | --- | --- |
| 1 | `H3` $(W_{\text{ctx}}, T)$ and regime recurrence | `W_ctx = 64`, `T = 512` ($T = 8 W_{\text{ctx}} \ge 4 W_{\text{ctx}}$). `H3` suite adds an explicit **regime-recurrence** schedule option (`A -> B -> A` with gap $> W_{\text{ctx}}$) implemented via a deterministic post-shift law-revert parameter in the harness (no change to primary random-shift worlds). |
| 2 | Right-censoring power for `H1a`/`H1b` | Primary evaluation suite uses `window = 50`, `horizon = 460`, `lam = 0.05` (shift window $[0, 360]$; at least 100–260 ticks post-shift before final $2W = 100$ margin). Any agent pair whose medians are both censored is recorded `inconclusive` (never forced to pass/fail). |
| 3 | Numerical tolerances for "matched" comparisons | `"matched P"`: relative difference $\le 15\%$ in canonical `prior_bits`. `"matched C"`: candidate's median `array_flops` $\le 1.15\times$ control **and** median `py_ops` $\le 1.15\times$ control (or strict Pareto dominance). `"matched G_via"`: absolute difference $\le 0.05$ on class seed median. |
| 4 | Bundled-autograd / NumPy overhead under `AR-4` | Allow compact pure-NumPy manual backprop inside `S0` (no `torch.autograd`), plus minimal **read-only** binary codec (`struct.unpack` / `iter_unpack` and read-only `np.frombuffer`) in `sandbox.py` so weights don't bloat AST `prior_bits`. Measure exact `py_ops` overhead on calibration seeds before setting final held-out caps. |
| 5 | `H1b` exact accounting unit | Primary `H1b` test compares `total_bits = train_bits + E_post_shift` (per single median shift, $N_s = 1$, matching current `RunRecord` schema); secondary diagnostic reports `train_bits + P + N_s * E_post_shift` and exact break-even $N_s^* = (P_{\text{train}} - P_{\text{online}}) / \max(\Delta E, 1)$. |
| 6 | `M_cal` probe window & degeneracy skip rate | Keep `W_probe` unchanged; log per-(class, fault_type) fraction of skipped degenerate slots ($H(F) - b < 0.05$) on `calibration` and `held_out` suites. |
| 7 | Variable-length Class R spec vs. fixed-dim `ChannelCodec` | Subsystem 3 v1 targets **fixed-dim Class R** (matching verified `testbed/channel.py`). Variable-length per-tick offsets remain a deferred Subsystem 2+ enhancement; note this explicitly in final Subsystem 3 reports. |
| 8 | Orderability of discrete $\mathcal{O}_v$ under $\pi_{\mathcal{O}}$ | Do not alter `ChannelCodec`. Measure empirical correlation between learned interior-margin estimates and true `d_B` on calibration seeds; primary verdicts rely on `G_via`, `E`, `C`, `G_ood_ret`, `M_attr`, `M_cal`. |
| 9 | `StepBudget` sizing (`peak_state_bits` & `py_ops`) | Raise default Subsystem 3 config caps based on calibration-seed profiling so valid Level A/B/C baselines do not trip spurious kills: starting profile `max_array_flops = 2_000_000`, `max_py_ops = 400_000`, `max_state_bits = 64_000_000` (8 MiB), `init_max_state_bits = 128_000_000` (16 MiB), `memory_budget_bytes = 256 MiB`, `step_timeout_s = 10.0`. Every episode logs exact consumed `(array_flops, py_ops, peak_state_bits)` into `ledger.jsonl`. |
| 10 | Class C float16 saturation & conditioning | Keep `ChannelCodec` unchanged; require continuous Level A/B/C agents to include input clipping/layer-norm or Huber/clipped-gradient updates tuned strictly on calibration seeds. |
| 11 | `H2` scalar sum vs. separate `array_flops` / `py_ops` | **Primary verdict:** strict 3D Pareto dominance on `(G_via, array_flops, py_ops)` simultaneously across `low` and `high` $L_g$ tiers. **Secondary diagnostic:** `(G_via, array_flops + py_ops)` scalar-sum plot matching audit Table wording. |
| 12 | `A2` online adaptation rule | Pre-registered default: causal decoder updated online with Adam (or SGD+momentum) on rolling window `W_ctx = 64` predicting $(o_{t+1}, b_{t+1}^{\text{in}})$, fixed LR selected strictly on `calibration` seeds. Optional surprise-gated LR reset logged separately as `a2_tx_online_sg`. |
| 13 | Disjoint seed splits & bootstrap CI power | Three strictly disjoint root seeds: `pretrain_seed = 20261230` (only for `A1` `train.py`), `calibration_seed = 20261231` (`5` seeds/tier for tuning/profiling), and `held_out_seed = 20270101` (`15` seeds/tier for primary `H1a`–`H5` verdicts; 1,000–2,000 bootstrap resamples). `testbed/cli.py` enforces zero seed overlap and records `split` in every `RunRecord`. |

---

## 4. Pre-Registered Evaluation Suites and Hypothesis Verdicts

Four config files under `configs/` drive Subsystem 3 (executed by the `testbed.cli` extensions in the companion prep plan):

| Config | Split | Purpose | Classes / Tiers | Seeds/Slot | Horizon / `lam` | Probes |
| --- | --- | --- | --- | --- | --- | --- |
| `configs/subsystem3_cal.json` | `calibration` | Hyperparameter tuning, budget sizing, `M_cal` degeneracy audit | D, C, R / low, med, high + R-disembodied | `5` | `460` / `0.05` | All 3 faults on all classes, all slots |
| `configs/subsystem3_eval.json` | `held_out` | Primary `H1a`, `H1b`, `H2`, `H4` (Class R) masked-viability runs | D, C, R / low, med, high + R-disembodied | `15` | `460` / `0.05` | Off (dedicated `h5` suite) |
| `configs/subsystem3_h3.json` | `held_out` | Long-horizon `H3` (`T = 512 >= 4 * 64`, regime recurrence) | D, C, R / medium | `10` | `512` / recurrence | Off |
| `configs/subsystem3_h5.json` | `held_out` | Multi-seed, all-fault-type paired boundary-vs-world `H5` | D, C, R / low, medium | `10` | `300` / `0.0` | `sensor_noise`, `actuator_perm`, `action_latency` on every slot |

Every held-out verdict is emitted by a standalone deterministic script `scripts/evaluate_hypotheses.py` reading
`ledger.jsonl` and `pareto.json`, preserving the exact pre-registered thresholds from
[`docs/audits/2026-12-06-anti-circularity-audit.md`](../audits/2026-12-06-anti-circularity-audit.md) §5:

- **`H1a`:** Median `E_post_shift` $\ge 2\times$ lower than `a2_tx_online` at matched/lower $(P, \text{array\_flops}, \text{py\_ops})$ across $\ge 2/3$ classes (decided only when claimed-lower median is uncensored via `compare_censored_medians`). Refuted if `a2_tx_online` stays within $2\times$.
- **`H1b`:** `a1_tx_*` fails to dominate online Level B/C on $(P_{\text{train}}, E_{\text{post\_shift}})$ frontier. Refuted if `a1_tx_*` achieves lower `train_bits + E_post_shift` at matched `G_via` ($\pm 0.05$) across $\ge 2/3$ classes.
- **`H2`:** Strict `(G_via, array_flops, py_ops)` Pareto dominance across **both** `low` and `high` $L_g$ tiers in $\ge 2/3$ classes (secondary diagnostic: `array_flops + py_ops`). Refuted if fixed-depth `a1_tx_small`/`a1_tx_large`/`a2_tx_online` stays Pareto-undominated across both tiers.
- **`H3`:** $\ge +0.15$ higher `G_via` at $T = 512 \ge 4 W_{\text{ctx}}$ OR $\ge 5\times$ lower compute than `a3_tx_window`/`a3_tx_linattn` at matched `peak_state_bits` ($\pm 15\%$) across $\ge 2/3$ classes. Refuted if both controls match both metrics.
- **`H4` (Class R only):** $\ge 1.5\times$ higher Class R `G_ood_ret` (or $\le 0.5\times$ drop `L_cal -> L_high`) at matched `P` ($\pm 15\%$), with `G_via(L_cal) >= 0.50`. Refuted if $P$-matched Level A matches `G_ood_ret`.
- **`H5`:** $\ge +0.15$ higher `M_attr` on paired boundary-vs-world fault seeds across $\ge 2/3$ classes (`surprise_ratio` within $\pm 10\%$ C / $\pm 25\%$ D,R). Refuted if joint-sequence `a2_tx_online` matches `M_attr` within $0.15$.

---

## 5. Rollout Sequence

1. **Prep PR (completed):** Close the concrete `testbed/` blockers (external agent loading, read-only codec/facade, disembodied isolation, disjoint splits, multi-fault probes, full-metric bootstrap CIs, and `PeakStateMeter` read-only cache) while keeping all existing tests passing. (Working implementation plan excluded from the public repository.)
2. **Wave 2 (parallel worktrees once prep merges):**
   - Level A (`a1_tx_small`, `a1_tx_large`, `a2_tx_online`, `a3_tx_window`, `a3_tx_linattn` + `train.py` manifests).
   - Level B (`b1_ssm_consolidate`, `b2_adaptive_rnn`, `b3_rel_mpnn`, `b4_dual_boundary`).
   - Level C (`c1_active_bayes`, `c2_mdl_synth`, `c3_regime_mix`).
   - Configs + `scripts/evaluate_hypotheses.py`.
3. **Calibration run (`subsystem3_cal.json`)** -> lock final LR / budgets (never modify after held-out starts).
4. **Held-out runs (`subsystem3_eval.json`, `subsystem3_h3.json`, `subsystem3_h5.json`)** -> report exact Pareto frontiers, bootstrap CIs, censoring status, and pass/refuted/inconclusive verdicts in `docs/audits/`.
