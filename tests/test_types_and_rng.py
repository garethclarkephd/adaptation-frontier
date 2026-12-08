from __future__ import annotations

import hashlib
import json
import tarfile
from io import BytesIO
from pathlib import Path
from types import MappingProxyType

import pytest

from testbed.cbor import canonical_cbor_dumps, compressed_bit_length
from testbed.rng import SeedStream
from testbed.types import (
    AgentManifest,
    CanonicalWorldAST,
    ChannelSpec,
    ParetoPoint,
    RunRecord,
    S0Archive,
    StepBudget,
    SynchronousTickMetadata,
    TelemetryRecord,
    TickInput,
    ViabilitySpec,
)


def test_seed_stream_determinism_and_schema_roundtrip(tmp_path: Path) -> None:
    s1 = SeedStream(42)
    s2 = SeedStream(42)
    assert s1.child("world").spawn_int() == s2.child("world").spawn_int()
    assert s1.child("world").spawn_int() != s1.child("channel").spawn_int()
    assert s1.child("a", "b").seed != s1.child("ab").seed

    # Canonical CBOR deterministic key ordering + stdlib zstd level-3 bit length
    ast_a = CanonicalWorldAST(
        world_class="D",
        tier="low",
        params={"b": 2, "a": [1, 2.5, "x"], "flag": True},
    )
    ast_b = CanonicalWorldAST(
        world_class="D",
        tier="low",
        params={"flag": True, "a": [1, 2.5, "x"], "b": 2},
    )
    assert canonical_cbor_dumps(ast_a.to_canonical_dict()) == canonical_cbor_dumps(
        ast_b.to_canonical_dict()
    )
    lg_bits = ast_a.description_length_bits()
    assert lg_bits > 0
    assert lg_bits == ast_b.description_length_bits()
    assert compressed_bit_length(b"abc" * 32) > 0

    # S0Archive.pack(): comment/docstring stripped canonical executable .py in zero-mtime sorted tar
    src_a = '# header comment\n"""docstring"""\ndef init(s0, spec):\n    return 1  # inline\n'
    src_b = "def init(s0, spec):\n    return 1\n"
    tar_a = S0Archive.pack({"z.bin": b"\x01\x02", "agent.py": src_a.encode("utf-8")})
    tar_b = S0Archive.pack({"agent.py": src_b.encode("utf-8"), "z.bin": b"\x01\x02"})
    assert tar_a.archive_bytes == tar_b.archive_bytes
    assert tar_a.sha256 == hashlib.sha256(tar_a.archive_bytes).hexdigest()
    assert tar_a.prior_bits == compressed_bit_length(tar_a.archive_bytes)

    with tarfile.open(fileobj=BytesIO(tar_a.archive_bytes), mode="r:") as tf:
        members = tf.getmembers()
        assert [m.name for m in members] == ["agent.py", "z.bin"]
        assert all(m.mtime == 0 for m in members)

    unpacked = S0Archive.unpack(tar_a.archive_bytes)
    assert isinstance(unpacked, MappingProxyType)
    assert unpacked["z.bin"] == b"\x01\x02"
    ns: dict[str, object] = {}
    exec(compile(unpacked["agent.py"].decode("utf-8"), "<S0:agent.py>", "exec"), ns)
    assert ns["init"](None, None) == 1

    # External manifest round-trip
    manifest = AgentManifest(
        agent_id="ref_agent",
        s0_sha256=tar_a.sha256,
        train_bits=0,
        train_flops=0,
        provenance="verified_in_repo",
    )
    assert AgentManifest.from_json(manifest.to_json()) == manifest

    # ViabilitySpec bound_type validation
    v_int = ViabilitySpec(bounds=((-1.0, 1.0),), bound_type="interval")
    v_flr = ViabilitySpec(bounds=((0.75, 1.0),), bound_type="lower_floor")
    assert v_int.in_bounds((0.0,)) is True
    assert v_flr.in_bounds((1.0,)) is True
    with pytest.raises(ValueError):
        ViabilitySpec(bounds=((1.0, 1.0),), bound_type="interval")

    # Strict RFC 8259 JSON round-trip (allow_nan=False, null for non-converged E / lambda=0 T_rec)
    meta = SynchronousTickMetadata(
        discrete_ticks=True,
        world_lag_ticks=1,
        masked_viability=True,
    )
    rec = RunRecord(
        agent_id="ref_agent",
        world_class="C",
        tier="medium",
        seed=42,
        lg_bits=lg_bits,
        prior_bits=tar_a.prior_bits,
        train_bits=0,
        train_flops=0,
        e_raw=None,
        e_zstd=None,
        e_post_shift=None,
        episode_bits=4096,
        converged=False,
        array_flops=100,
        py_ops=250,
        peak_state_bits=1024,
        g_via=0.4,
        g_ood_ret=0.0,
        t_rec=None,
        d_b=-0.25,
        m_attr=0.5,
        m_cal=0.0,
        m_throttle=0.8,
        u_ece=None,
        surprise_ratio=1.02,
        sync_meta=meta,
    )
    raw_json = rec.to_json()
    parsed = json.loads(raw_json)
    assert parsed["e_raw"] is None
    assert parsed["t_rec"] is None
    assert RunRecord.from_json(raw_json) == rec

    # NaN/Inf must be rejected under strict RFC 8259
    bad_rec = RunRecord(**{**rec.__dict__, "g_via": float("nan")})
    with pytest.raises(ValueError):
        bad_rec.to_json()

    tel = TelemetryRecord(
        agent_id="ref_agent",
        world_class="C",
        tier="medium",
        seed=42,
        wall_ms=12.5,
        os_rss_bytes=45_000_000,
        hardware_bound_flag=True,
    )
    assert TelemetryRecord.from_json(tel.to_json()) == tel

    # Sanity check remaining immutable dataclasses
    ch = ChannelSpec(
        world_class="D",
        obs_dim=4,
        act_dim=3,
        obs_alphabet_size=8,
        act_alphabet_size=4,
        precision_bits=3,
        masked_viability=True,
        viability_bounds=None,
        viability_dim=None,
    )
    tick = TickInput(tick=0, obs=(1, 2, 3, 4), viability=(1.0,), budget=StepBudget(1000, 1000, 65536, 100))
    pt = ParetoPoint(agent_id="ref_agent", g_via=0.8, prior_bits=1000, e_zstd=500.0, array_flops=10, py_ops=20)
    assert ch.masked_viability is True
    assert tick.tick == 0
    assert pt.agent_id == "ref_agent"
