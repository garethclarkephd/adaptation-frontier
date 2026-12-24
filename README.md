# Adaptation Frontier: Measuring Adaptation Under Metered Prior, Experience, and Compute Budgets

A closed-loop evaluation protocol and deterministic Python testbed that measures how agents adapt across unlabelled discrete, continuous, and relational environments on a shared Pareto frontier of viability, prior bits, online experience bits, compute, and state memory.

![Visual abstract](docs/figures/visual-abstract.svg)

**[Open interactive visual abstract →](https://garethclarkephd.github.io/garethclarkephd/visuals/adaptation-frontier/interactive.html)**

## Background

Defining and measuring general intelligence sits between two unsatisfactory extremes. Standard benchmarks measure skill on fixed linguistic or visual tasks where offline pretraining, prompt engineering, and human priors go unbilled ([Chollet, 2019](https://arxiv.org/abs/1911.01547)). Conversely, formal definitions built on algorithmic information theory (Solomonoff induction and AIXI; [Hutter, 2005](https://doi.org/10.1007/b138233); [Legg & Hutter, 2007](https://arxiv.org/abs/0712.3329)) are uncomputable and provide no operational accounting for finite memory, compute, or online sample efficiency.

This repository bridges that gap with a computable, closed-loop testbed where every channel is opaque and every resource—prior description bits, online experience bits, array FLOPs, Python bytecode ops, and peak state memory—is measured externally.

## Motivation

Claims that a new architecture adapts better than a transformer are hard to test when competing systems carry wildly different pretraining budgets, hidden heuristics, or runtime costs. By packing an agent's code and weights into a canonical archive (`S0Archive`), permuting or rotating observation channels so human labels cannot leak, and plotting outcomes on a multi-objective Pareto frontier, architectural comparisons become falsifiable engineering statements.

## Pre-Registered Hypotheses (Subsystem 3)

The testbed is built to evaluate six pre-registered hypotheses (`H1a`, `H1b`, `H2`–`H5`, defined in the design spec) once Subsystem 3 model runs begin, comparing:

- Transformer baselines (`A1`, `A2`),
- Non-transformer learnable networks (Level B), and
- Non-neural and hybrid substrates (Level C)

across discrete causal automata (Class D), continuous nonlinear control with action lag (Class C), and compositional relational rewrite systems (Class R). **Zero model-vs-model scores exist yet**; Subsystem 3 is in preparation.

## Falsification Strategy

- **Eight anti-circularity requirements (`AR-1`–`AR-8`):** Every testbed change is checked automatically against anti-circularity audit gates documented in [`docs/audits/2026-12-06-anti-circularity-audit.md`](docs/audits/2026-12-06-anti-circularity-audit.md) (all eight `PASS`).
- **Channel masking against shortcutting:** Viability signals are multiplexed inside opaque `o_t` observations before applying seeded discrete bijections (Classes D and R) or Mezzadri-normalised Haar orthogonal rotations (Class C; [Mezzadri, 2007](https://arxiv.org/abs/math-ph/0609050)), leaving only a 1-bit `in_bounds` indicator. Reference oracles (`LawOracle`) filter latent state strictly through this quantised channel (exact Bayesian filtering for Classes D and R; 128-particle filter for Class C).
- **External metering inside OS sandboxes:** Workers run inside Win32 Job Objects with audit hooks, import facades, metered array FLOPs (`array_flops`), and bytecode counts (`py_ops`) scoped strictly to `<S0:...>` frames.
- **Byte-identical reproducibility & separated telemetry:** Deterministic outputs (`ledger.jsonl`, `pareto.json`) pin single-threaded BLAS, `PYTHONHASHSEED=0`, level-3 zstd compression, and strict RFC 8259 JSON, while wall time and OS RSS stay segregated in `telemetry.jsonl`.
- **Pre-registration boundary:** Protocol design and calibration sweeps are frozen prior to comparative architecture runs ([Nosek et al., 2018](https://doi.org/10.1073/pnas.1708274114)).

## Methodology

1. **Channel protocol (`ChannelProtocol`):** Agents receive opaque `o_t`, `v_t`, and remaining step budgets `r_t`.
2. **Solvability gating (`SolvabilityGate`):** Every sampled world is verified solvable by the channel-wrapped oracle and non-trivial relative to random, static, and Markov-1 floors before entering a suite.
3. **Prior-bit accounting (`S0Archive`):** Code and weights are packed into a canonical zero-mtime tar archive paired with an external SHA-256 `manifest.json`.
4. **Operational self-modelling (`SelfModelProbe`):** Measures boundary-fault attribution (`M_attr`) and Bayesian information gain (`M_cal`) separately from task viability, defined operationally in the specification. Subjective experience is outside scope.

## Current Status (Subsystems 1 & 2 Complete, 24 Dec 2026)

- **Subsystem 1 (Spec & anti-circularity audit):** Complete. `AR-1` through `AR-8` all hold `PASS`.
- **Subsystem 2 (Deterministic testbed):** Verified on Windows 11, Python 3.14.2, NumPy 2.4.2 (`py -m pytest -q`: **39 passed, 0 warnings**). Repeated `testbed.cli` runs on `configs/smoke.json` produce byte-identical `ledger.jsonl` and `pareto.json`.
- **15-seed calibration sweep (135 gated masked-viability worlds):** Full tables in [`docs/audits/2026-12-08-calibration-sweep.md`](docs/audits/2026-12-08-calibration-sweep.md):
  - Gate acceptance rates: `88.24%` (`D/low`, 15/17) and `93.75%` (`C/low`, 15/16) to `100.00%` across the other 7 tiers, with non-overlapping canonical description-length (`L_g`) tiers.
  - Channel-wrapped oracle viability medians: `0.983` to `0.997`.
  - Baseline floors (`random`, `static`, `Markov-1`): `0.000` to `0.027`.
  - Boundary-fault surprise calibration: `135/135` within class tolerances (`10%` Class C, `25%` Classes D and R).
- **Subsystem 3 (Preparation merged, no scores yet):** Design spec, prep hooks, metering cache, and evaluator are merged on `main` (`33f516c`, `554c862`, `9000b0a`), with no comparative evaluations run yet.

## Next Steps

- Run Subsystem 3 baselines (`A1`, `A2` transformers vs Level B/C architectures) under frozen budgets and publish the first measured Pareto frontiers for `H1a`, `H1b`, and `H2`–`H5`.
- Add a Linux sandbox backend (e.g. `seccomp`/cgroups or containers) alongside Win32 Job Objects.
- Explore continual-shift worlds where hidden bijections or dynamics drift mid-episode without resetting `r_t`.

## Quick Start

Prerequisites: Windows 11 (for Win32 Job Object sandboxing), Python 3.14+ (uses stdlib `compression.zstd`), NumPy `>= 2.0`, `pytest >= 8.0` (PyTorch `>= 2.5` optional).

```powershell
py -m pytest -q
py -m testbed.cli --config configs/smoke.json --out runs/smoke
py scripts/calibration_sweep.py
```

## Repository Layout

- `docs/specs/` — Formal protocol specification (`2026-12-06-universal-intelligence-test-design.md`).
- `docs/audits/` — Anti-circularity audit (`AR-1`–`AR-8`), adversarial review log, and 15-seed calibration sweep report.
- `docs/figures/` — Static visual abstract (`visual-abstract.svg`).
- `testbed/` — Core schemas, canonical CBOR, deterministic RNG, `ChannelProtocol`, world families (`worlds/`), `SolvabilityGate`, `SelfModelProbe`, `ResourceLedger`, external metering, Win32 sandbox runner, reference smoke agents, and CLI.
- `configs/` — Reproducible suite configurations (`smoke.json`).
- `scripts/` — Calibration sweep automation (`calibration_sweep.py`).
- `tests/` — Unit, sandbox security, and end-to-end audit-gate tests.

## References

- Chollet, F. (2019). *On the Measure of Intelligence*. [`arXiv:1911.01547`](https://arxiv.org/abs/1911.01547)
- Hutter, M. (2005). *Universal Artificial Intelligence*. Springer. ISBN `978-3-540-22139-5`, [`doi:10.1007/b138233`](https://doi.org/10.1007/b138233)
- Legg, S. & Hutter, M. (2007). *Universal Intelligence: A Definition of Machine Intelligence*. *Minds and Machines* 17(4):391–444. [`arXiv:0712.3329`](https://arxiv.org/abs/0712.3329)
- Mezzadri, F. (2007). *How to generate random matrices from the classical compact groups*. *Notices of the AMS* 54(5):592–604. [`math-ph/0609050`](https://arxiv.org/abs/math-ph/0609050)
- Nosek, B. A. et al. (2018). *The preregistration revolution*. *PNAS* 115(11):2600–2606. [`doi:10.1073/pnas.1708274114`](https://doi.org/10.1073/pnas.1708274114)

## Licence and Citation

Code under `testbed/`, `scripts/`, `tests/`, and `configs/` is licensed under the [MIT License](LICENSE). Specifications, audits, and documentation are licensed under [CC BY 4.0](LICENSE-DOCS).

Cite Gareth Clarke (2026), *Adaptation Frontier: Measuring Adaptation Under Metered Prior, Experience, and Compute Budgets*, `https://github.com/garethclarkephd/adaptation-frontier`.
