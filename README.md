# General Intelligence: From Evaluation Protocol to Model Architecture

This repository defines a substrate-independent intelligence test and a deterministic Python testbed designed to work
backward from measurable adaptation bottlenecks to model architecture requirements, challenging transformers alongside
non-transformer neural networks and non-neural substrates on a common resource frontier.

## Motivation

Standard machine learning benchmarks conflate general intelligence with human linguistic priors, static pattern
matching, and unbilled offline pretraining. Defining intelligence purely through uncomputable universal induction
creates the opposite failure: it gives no engineering guidance on finite memory, compute, or sample-efficiency
trade-offs.

This project breaks that circularity by specifying a closed-loop evaluation protocol over unlabelled observation and
action channels, accounting explicitly for prior bits, online experience bits, and externally metered compute and
state memory. Any claim that an architecture outperforms or loses to a transformer must be expressed as a falsifiable
prediction on the measured resource Pareto frontier.

## Current Status and Verified Results

The project is active and organized into three sequential subsystems. Subsystems 1 and 2 are complete and verified;
Subsystem 3 (architectural derivations and comparative baselines) is the next phase.

- **Subsystem 1 (Formal specification and anti-circularity audit):** Completed in
  [`docs/specs/2026-12-06-universal-intelligence-test-design.md`](docs/specs/2026-12-06-universal-intelligence-test-design.md)
  and [`docs/audits/2026-12-06-anti-circularity-audit.md`](docs/audits/2026-12-06-anti-circularity-audit.md). All
  eight anti-circularity requirements (`AR-1` through `AR-8`) hold `PASS` status after automated end-to-end
  verification.
- **Subsystem 2 (Deterministic testbed under `testbed/`):** Completed and verified on Windows 11 with Python 3.14.2
  and NumPy 2.4.2 (`py -m pytest -q`: 39 passed, zero warnings). Running `testbed.cli` twice on `configs/smoke.json`
  produces byte-identical `ledger.jsonl` and `pareto.json` outputs while isolating hardware timing and OS memory into
  `telemetry.jsonl`.
- **15-seed calibration sweep:** Across 135 gated masked-viability worlds (15 seeds per tier across Classes D, C, and
  R), gate acceptance rates ranged from 88.24% to 100.00% with non-overlapping canonical description-length ($L_g$)
  tiers, channel-wrapped oracle viability medians of `0.983` to `0.997`, floor baselines at `0.000` to `0.027`, and
  135 of 135 boundary-fault surprise calibrations within class tolerances. Full tables appear in
  [`docs/audits/2026-12-08-calibration-sweep.md`](docs/audits/2026-12-08-calibration-sweep.md).

## Architecture and Scope

Every evaluated agent interacts through `ChannelProtocol` over opaque observations `o_t`, viability signals `v_t`,
and step budgets `r_t`. Worlds are sampled across three orthogonal formal families: discrete causal automata (Class
D), coupled nonlinear continuous control systems with action lag (Class C), and compositional relational rewrite
systems including a disembodied accuracy-floor preset (Class R).

- **Masked-viability primary mode:** Viability coordinates are multiplexed into `o_t` before applying seeded discrete
  bijections over the extended alphabet $\mathcal{O} \cup \mathcal{O}_v$ ($b_v = 8$ reserved sub-alphabet for Classes
  D and R) or Mezzadri-normalized Haar orthogonal rotations (Class C), leaving only a 1-bit `in_bounds` indicator so
  policies cannot shortcut directly off unpermuted targets. `LawOracle` filters latent state strictly through this
  quantized channel (exact Bayesian filtering for Classes D and R; a seeded 128-particle filter for Class C).
- **External metering and prior accounting:** Agent code and weights are packed into a canonical zero-mtime tar
  archive (`S0Archive`) paired with an external SHA-256 `manifest.json`. Workers execute inside Win32 Job Objects with
  runtime import facades, audit hooks, metered array operations (`array_flops`), and bytecode instruction counts
  (`py_ops`) scoped strictly to `<S0:...>` frames.
- **Operational self-modelling:** `SelfModelProbe` evaluates boundary-fault attribution ($M_{\text{attr}}$) and
  Bayesian information gain ($M_{\text{cal}}$) separately from task viability. Phenomenal consciousness (subjective
  qualia) is explicitly outside operational scoring.
- **Deferred to Subsystem 3:** Transformer controls (`A1`, `A2`), non-transformer learnable networks (Level B),
  non-neural and hybrid substrates (Level C), and statistical evaluation of the six pre-registered hypotheses (`H1a`,
  `H1b`, and `H2` through `H5`) have not been built yet.

## Quick Start and Reproducibility

Prerequisites: Windows 11 (for Win32 Job Object worker sandboxing), Python 3.14+ (uses stdlib `compression.zstd`),
NumPy `>= 2.0`, and `pytest >= 8.0`. PyTorch (`>= 2.5`) is optional and tested only when installed.

```powershell
# Run the full Subsystem 2 verification suite (39 tests across 9 modules)
py -m pytest -q

# Run the production smoke suite and verify AR-1 through AR-8 audit gates
py -m testbed.cli --config configs/smoke.json --out runs/smoke

# Reproduce the 15-seed calibration sweep (135 gated worlds + 135 fault calibrations)
py scripts/calibration_sweep.py
```

All deterministic outputs (`ledger.jsonl` and `pareto.json`) pin single-threaded BLAS, `PYTHONHASHSEED=0`,
level-3 zstd compression, and RFC 8259 strict JSON (`allow_nan=False`). Non-deterministic hardware timing (`wall_ms`)
and OS process RSS stay segregated in `telemetry.jsonl`.

## Repository Layout

- `docs/specs/` — Formal protocol specification ([`2026-12-06-universal-intelligence-test-design.md`](docs/specs/2026-12-06-universal-intelligence-test-design.md)).
- `docs/audits/` — Anti-circularity audit ([`2026-12-06-anti-circularity-audit.md`](docs/audits/2026-12-06-anti-circularity-audit.md)), adversarial review logs ([`2026-12-06-plan-adversarial-review.md`](docs/audits/2026-12-06-plan-adversarial-review.md)), and calibration sweep profile ([`2026-12-08-calibration-sweep.md`](docs/audits/2026-12-08-calibration-sweep.md)).
- `docs/plans/` — Subsystem implementation plans ([`2026-12-06-subsystem-2-testbed.md`](docs/plans/2026-12-06-subsystem-2-testbed.md)).
- `testbed/` — Core schemas, canonical CBOR, deterministic RNG, `ChannelProtocol`, world families (`worlds/`), `SolvabilityGate`, `SelfModelProbe`, `ResourceLedger`, external metering, Windows sandbox runner, reference smoke agents, and CLI.
- `configs/` — Reproducible suite configurations (`smoke.json`).
- `scripts/` — Automation scripts (`calibration_sweep.py`).
- `scratch/` — Prototype experiment ledger and test logs.
- `tests/` — Deterministic unit, sandbox security, and end-to-end audit gate tests.

## Contributing

Issues, bug reports, adversarial critiques of the evaluation protocol, and pull requests are welcome. Run
`py -m pytest -q` before opening a pull request and confirm that `testbed.cli` replays on `configs/smoke.json` stay
byte-identical across runs.

## Licence and Citation

Code under `testbed/`, `scripts/`, `tests/`, and `configs/` is licensed under the MIT License
([`LICENSE`](LICENSE)). Specifications, audits, plans, and prose documentation under `docs/`, `scratch/`, and
`README.md` are licensed under Creative Commons Attribution 4.0 International
([`LICENSE-DOCS`](LICENSE-DOCS)).

If you reference the protocol or testbed, cite Gareth Clarke (2026), *General Intelligence: From Evaluation Protocol
to Model Architecture*, `https://github.com/nanogareth/general-intelligence`.
