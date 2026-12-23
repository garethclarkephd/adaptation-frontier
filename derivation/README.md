---
project: general-intelligence
subsystem: 3
status: draft — pending Subsystem 3 spec lock
license: CC-BY-4.0
---

# Subsystem 3: Formal Backtracking Derivations

**Status:** `draft — pending Subsystem 3 spec lock`
**Scope & Licence:** Prose documentation and mathematical derivations under `derivation/` are licensed under
[Creative Commons Attribution 4.0 International](../LICENSE-DOCS) (matching `docs/`, `scratch/`, and root
`README.md`).

This directory translates the verified evaluation protocol of Subsystem 1 and the deterministic testbed of Subsystem 2
into minimal, substrate-agnostic computational primitives and falsifiable architectural predictions for `agents/`
(Subsystem 3).

## Documents

| Document | Status | Summary |
| --- | --- | --- |
| [`2026-12-23-backtracking-derivation.md`](2026-12-23-backtracking-derivation.md) | `draft — pending Subsystem 3 spec lock` | Requirement-to-mechanism backtracking derivation from `ChannelProtocol` (masked-viability mode) and `(G, P, E, C)` accounting to Level A/B/C candidate mechanisms and the `H1a`–`H5` evaluation matrix. |

## Position in the Three-Subsystem Programme

```text
Subsystem 1 (docs/specs/, docs/audits/)
    Formal protocol, AR-1–AR-8 audit gates, pre-registered H1a–H5 thresholds
        │
        ▼
Subsystem 2 (testbed/, configs/, tests/)
    Deterministic ChannelProtocol (masked-viability primary), LawOracle,
    SolvabilityGate, SelfModelProbe, ResourceLedger, Win32 sandbox
        │
        ▼
Subsystem 3a (derivation/  ← this directory)
    Formal backtracking: channel invariances + resource bounds
    → minimal necessary primitives → Level A/B/C mechanism predictions
        │
        ▼
Subsystem 3b (agents/  ← pending spec lock)
    Verified S0Archive implementations tuned on calibration seeds and
    tested on held-out seeds against the (G, P, E, C) Pareto projections
```

## Formal Derivation vs. Empirical Falsification

Derivations in this directory are strictly separated from empirical benchmark claims:

1. **Formal derivation (`derivation/`):** Reasons solely from the public `ChannelProtocol` interface,
   `(G, P, E, C)` accounting definitions, `SelfModelProbe` mathematics, and abstract world-class descriptions.
   Every statement carries an explicit epistemic tag:
   - **`[PROVEN]`** — deductive bound or algebraic identity holding under the stated formal definitions.
   - **`[CONDITIONAL]`** — conclusion valid only under explicit statistical, realizability, or structural assumptions.
   - **`[CONJECTURE]`** — design argument motivating candidate Level B/C mechanisms without a proof of optimality.
   - **`[EMPIRICAL]`** — falsifiable claim decided strictly on held-out Subsystem 2 ledger runs.
2. **Empirical falsification (`agents/` + `testbed/`):** No derivation here declares an architecture superior.
   Confirming or refuting `H1a`, `H1b`, and `H2`–`H5` requires reproducible multi-seed runs on the 5D Pareto
   projections in `ledger.jsonl` and `pareto.json`, evaluated strictly against the pre-registered thresholds in
   [`docs/audits/2026-12-06-anti-circularity-audit.md`](../docs/audits/2026-12-06-anti-circularity-audit.md).

## Anti-Circularity Guardrails

All documents in `derivation/` obey `AR-1` through `AR-8` and `AC-1` through `AC-4`:

- **Grammar isolation (`AR-7`):** Derivations never inspect or depend on generator internals, AST schemas, or
  primitive tables under `testbed/worlds/`.
- **Prior transparency (`AR-4`, `AR-5`):** Candidate mechanisms account for bundled autograd, high-level linear
  algebra, and architectural code inside prior bits `P`.
- **No phenomenal claims:** Operational self-modelling metrics (`M_attr`, `M_cal`) measure functional boundary
  tracking and causal information gain only; phenomenal consciousness (qualia) lies outside scope.
