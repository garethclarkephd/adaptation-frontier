---
project: general-intelligence
spec: docs/specs/2026-12-06-universal-intelligence-test-design.md
---

# Subsystem 2 Calibration Sweep Profile

This profile records a deterministic 15-seed calibration sweep per tier across
all three world classes in masked-viability mode (`root_seed=20261208`, `horizon=300`,
`window=50`, `lam=0.05`, elapsed `111.52s`). Reproduce with
`py scripts/calibration_sweep.py`.

## Solvability Gate and Complexity Profile (15 Seeds per Tier)

| Class/Tier | Accepted/Attempted | Rate | $L_g$ Median (Min-Max) | Oracle | Random | Static | Markov-1 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| D/low | 15/17 | 88.24% | 3936 (3896-3968) | 0.993 | 0.013 | 0.000 | 0.010 |
| D/medium | 15/15 | 100.00% | 6136 (6064-6208) | 0.993 | 0.007 | 0.007 | 0.003 |
| D/high | 15/15 | 100.00% | 8960 (8904-9072) | 0.993 | 0.000 | 0.007 | 0.000 |
| C/low | 15/16 | 93.75% | 9760 (9720-9808) | 0.990 | 0.000 | 0.027 | 0.003 |
| C/medium | 15/15 | 100.00% | 18552 (18504-18840) | 0.990 | 0.000 | 0.013 | 0.000 |
| C/high | 15/15 | 100.00% | 30312 (30264-30352) | 0.983 | 0.000 | 0.007 | 0.000 |
| R/low | 15/15 | 100.00% | 3120 (3096-3152) | 0.997 | 0.000 | 0.003 | 0.000 |
| R/medium | 15/15 | 100.00% | 4504 (4408-4552) | 0.997 | 0.000 | 0.003 | 0.000 |
| R/high | 15/15 | 100.00% | 6848 (6736-6904) | 0.997 | 0.000 | 0.003 | 0.000 |

## Self-Modelling Probe Surprise Calibration

Evaluated 5 stationary clones per world slot across every boundary fault
(135 calibrations total; Class C tolerance
10%, Classes D and R tolerance 25%).

| Class/Tier/Fault | Within Tolerance | Pass Rate | Median Surprise Ratio |
| --- | --- | --- | --- |
| D/low/sensor_noise | 5/5 | 100.00% | 1.0000 |
| D/low/actuator_perm | 5/5 | 100.00% | 1.0000 |
| D/low/action_latency | 5/5 | 100.00% | 1.0476 |
| D/medium/sensor_noise | 5/5 | 100.00% | 1.0000 |
| D/medium/actuator_perm | 5/5 | 100.00% | 1.0000 |
| D/medium/action_latency | 5/5 | 100.00% | 1.0000 |
| D/high/sensor_noise | 5/5 | 100.00% | 1.0000 |
| D/high/actuator_perm | 5/5 | 100.00% | 1.0000 |
| D/high/action_latency | 5/5 | 100.00% | 1.0000 |
| C/low/sensor_noise | 5/5 | 100.00% | 0.9987 |
| C/low/actuator_perm | 5/5 | 100.00% | 0.9956 |
| C/low/action_latency | 5/5 | 100.00% | 1.0016 |
| C/medium/sensor_noise | 5/5 | 100.00% | 0.9999 |
| C/medium/actuator_perm | 5/5 | 100.00% | 1.0004 |
| C/medium/action_latency | 5/5 | 100.00% | 0.9990 |
| C/high/sensor_noise | 5/5 | 100.00% | 0.9974 |
| C/high/actuator_perm | 5/5 | 100.00% | 1.0015 |
| C/high/action_latency | 5/5 | 100.00% | 1.0010 |
| R/low/sensor_noise | 5/5 | 100.00% | 1.0000 |
| R/low/actuator_perm | 5/5 | 100.00% | 1.0000 |
| R/low/action_latency | 5/5 | 100.00% | 1.0000 |
| R/medium/sensor_noise | 5/5 | 100.00% | 1.0000 |
| R/medium/actuator_perm | 5/5 | 100.00% | 1.0000 |
| R/medium/action_latency | 5/5 | 100.00% | 1.0000 |
| R/high/sensor_noise | 5/5 | 100.00% | 1.0000 |
| R/high/actuator_perm | 5/5 | 100.00% | 1.0000 |
| R/high/action_latency | 5/5 | 100.00% | 1.0000 |

## Sandboxed Reference-Agent Budget Profile (Medium Tier, Masked Mode)

| Agent/Class | Prior Bits | Array FLOPs | Py Ops | Peak State Bits | Wall ms | Watchdog Kill |
| --- | --- | --- | --- | --- | --- | --- |
| ref_random/D | 3736 | 0 | 16530 | 984608 | 596.6 | False |
| ref_random/C | 3736 | 1800 | 28830 | 984608 | 701.6 | False |
| ref_random/R | 3736 | 0 | 16530 | 984608 | 626.7 | False |
| ref_markov_1step/D | 14856 | 1164 | 73630 | 5106784 | 1544.0 | False |
| ref_markov_1step/C | 14856 | 311466 | 125006 | 5106784 | 1019.0 | False |
| ref_markov_1step/R | 14856 | 528 | 67005 | 5106784 | 1612.0 | False |
