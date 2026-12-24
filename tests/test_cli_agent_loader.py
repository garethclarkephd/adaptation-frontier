"""Tests for external agents/ bundle loading in testbed.cli (Task 1)."""

from __future__ import annotations

import json
import tarfile
from io import BytesIO
from pathlib import Path

import pytest

from testbed.cli import _load_agent_bundle, main, run_suite
from testbed.ledger import PriorVerifier
from testbed.sandbox import ASTImportGuard
from testbed.types import AgentManifest, RunRecord, S0Archive

_DUMMY_AGENT_PY = """\
import numpy as np

def init(s0_mapping, channel_spec):
    raw_weights = s0_mapping.get("weights.bin", b"")
    return {
        "act_dim": int(channel_spec.act_dim),
        "act_alpha": channel_spec.act_alphabet_size,
        "w_len": len(raw_weights),
    }

def step(state, o_t, v_t, r_t):
    act_dim = int(state["act_dim"])
    act_alpha = state["act_alpha"]
    if act_alpha is not None:
        action = 0 if act_dim == 1 else [0] * act_dim
    else:
        action = np.zeros(act_dim, dtype=np.float64)
    return action, state
"""

_MINI_CFG_TEMPLATE = {
    "seed": 20261224,
    "classes": ["D"],
    "tiers": ["low"],
    "seeds_per_slot": 1,
    "include_class_r_disembodied": False,
    "modes": [
        {
            "name": "masked_primary",
            "masked_viability": True,
            "primary": True,
            "classes": ["D"],
            "tiers": ["low"],
        },
        {
            "name": "standard_diagnostic",
            "masked_viability": False,
            "primary": False,
            "classes": ["D"],
            "tiers": ["low"],
        },
    ],
    "horizon": 120,
    "window": 25,
    "lam": 0.0,
    "max_gate_attempts": 150,
    "budgets": {
        "max_array_flops": 500000,
        "max_py_ops": 50000,
        "max_state_bits": 4000000,
        "init_max_array_flops": 500000,
        "init_max_py_ops": 50000,
        "init_max_state_bits": 16000000,
        "step_timeout_s": 5.0,
        "memory_budget_bytes": 67108864,
    },
    "run_probes": False,
}


def _write_dummy_agent_dir(
    root: Path,
    agent_id: str = "dummy_ext",
    *,
    include_weights: bool = True,
    include_train_py: bool = True,
    prepack_s0_tar: bool = False,
    provenance: str = "verified_in_repo",
) -> Path:
    agent_dir = root / agent_id
    agent_dir.mkdir(parents=True, exist_ok=True)
    agent_py_bytes = _DUMMY_AGENT_PY.encode("utf-8")
    (agent_dir / "agent.py").write_bytes(agent_py_bytes)

    files: dict[str, bytes] = {"agent.py": agent_py_bytes}
    if include_weights:
        weights_bytes = b"\x00\x00\x80\x3f\x00\x00\x00\x40"
        (agent_dir / "weights.bin").write_bytes(weights_bytes)
        files["weights.bin"] = weights_bytes
    if include_train_py:
        (agent_dir / "train.py").write_text(
            "raise RuntimeError('train.py must not be packed into S0')\n",
            encoding="utf-8",
        )
    pycache = agent_dir / "__pycache__"
    pycache.mkdir(exist_ok=True)
    (pycache / "agent.cpython-314.pyc").write_bytes(b"fake-pyc")

    archive = S0Archive.pack(files)
    if prepack_s0_tar:
        (agent_dir / "s0.tar").write_bytes(archive.archive_bytes)

    manifest = AgentManifest(
        agent_id=agent_id,
        s0_sha256=archive.sha256,
        train_bits=16 if include_weights else 0,
        train_flops=64 if include_weights else 0,
        provenance=provenance,  # type: ignore[arg-type]
    )
    (agent_dir / "manifest.json").write_text(manifest.to_json(), encoding="utf-8")
    return agent_dir


def test_load_agent_bundle_packs_py_and_bin_excluding_train_and_pycache(tmp_path: Path) -> None:
    agent_dir = _write_dummy_agent_dir(tmp_path / "agents", include_weights=True, include_train_py=True)
    bundle = _load_agent_bundle(agent_dir)

    assert bundle.agent_id == "dummy_ext"
    assert bundle.entry_module == "agent"

    verifier = PriorVerifier()
    verified = verifier.verify(bundle.archive, bundle.manifest)
    assert verified.prior_bits > 0
    assert verified.train_bits == 16
    assert verified.train_flops == 64

    guard = ASTImportGuard()
    guard.validate_archive(bundle.archive)

    unpacked = S0Archive.unpack(bundle.archive.archive_bytes)
    assert set(unpacked.keys()) == {"agent.py", "weights.bin"}


def test_load_agent_bundle_prefers_prepacked_s0_tar(tmp_path: Path) -> None:
    agent_dir = _write_dummy_agent_dir(tmp_path / "agents", prepack_s0_tar=True)
    # Tamper with loose weights.bin to prove s0.tar is loaded verbatim rather than re-packed.
    (agent_dir / "weights.bin").write_bytes(b"\xff\xff\xff\xff")

    bundle = _load_agent_bundle(agent_dir)
    verified = PriorVerifier().verify(bundle.archive, bundle.manifest)
    assert verified.s0_sha256 == bundle.manifest.s0_sha256
    assert bundle.archive.archive_bytes == (agent_dir / "s0.tar").read_bytes()


def test_run_suite_and_main_load_external_agents(tmp_path: Path) -> None:
    agents_root = tmp_path / "ext_agents"
    _write_dummy_agent_dir(agents_root, agent_id="dummy_ext", include_weights=True)

    # 1. Via run_suite with config entries ("agents_dir" + "external_agents") alongside ref_static
    cfg = dict(_MINI_CFG_TEMPLATE)
    cfg["agents"] = ["ref_static"]
    cfg["agents_dir"] = str(agents_root)
    cfg["external_agents"] = ["dummy_ext"]
    cfg_path = tmp_path / "cfg_ext.json"
    cfg_path.write_text(json.dumps(cfg), encoding="utf-8")

    out_a = tmp_path / "out_a"
    summary = run_suite(cfg_path, out_a)
    records = [
        RunRecord.from_json(line)
        for line in (out_a / "ledger.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert {r.agent_id for r in records} == {"ref_static", "dummy_ext"}
    ext_recs = [r for r in records if r.agent_id == "dummy_ext"]
    assert all(not r.disqualified for r in ext_recs)
    assert all(r.py_ops > 0 for r in ext_recs)
    assert all(r.train_bits == 16 and r.train_flops == 64 for r in ext_recs)
    assert summary["pareto"]["audit_checks"]["AR-5"]["passed"] is True
    assert "dummy_ext" in summary["pareto"]["audit_checks"]["AR-5"]["verified_agents"]

    # 2. Via CLI main() with --agents-dir flag and external agent listed in config "agents"
    cfg_cli = dict(_MINI_CFG_TEMPLATE)
    cfg_cli["agents"] = ["dummy_ext"]
    cfg_cli_path = tmp_path / "cfg_cli.json"
    cfg_cli_path.write_text(json.dumps(cfg_cli), encoding="utf-8")

    out_cli = tmp_path / "out_cli"
    rc = main(["--config", str(cfg_cli_path), "--out", str(out_cli), "--agents-dir", str(agents_root)])
    cli_records = [
        RunRecord.from_json(line)
        for line in (out_cli / "ledger.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert {r.agent_id for r in cli_records} == {"dummy_ext"}
    assert all(not r.disqualified for r in cli_records)
    cli_pareto = json.loads((out_cli / "pareto.json").read_text(encoding="utf-8"))
    assert cli_pareto["audit_checks"]["AR-5"]["passed"] is True
    assert cli_pareto["audit_checks"]["AR-4"]["passed"] is True
    # Note: AR-1 fails only because Class C is not in _MINI_CFG_TEMPLATE
    assert rc in (0, 1)


def test_load_agent_bundle_rejects_missing_manifest(tmp_path: Path) -> None:
    empty_dir = tmp_path / "no_manifest"
    empty_dir.mkdir()
    with pytest.raises(FileNotFoundError):
        _load_agent_bundle(empty_dir)
