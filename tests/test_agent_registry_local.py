from pathlib import Path

import pytest

from kvcompression.tools.agent_registry import AgentRegistry


def make_agent(
    root: Path,
    sweep_name: str,
    layer: int,
    head: int,
    agent_id: str = "2026-01-01_00-00-00",
    checkpoint_step: int = 4,
) -> Path:
    agent_dir = (
        root
        / "grouped"
        / sweep_name
        / f"layer_{layer:06d}"
        / f"kv_head_{head:03d}"
        / agent_id
    )
    checkpoint_dir = agent_dir / "checkpoints"
    checkpoint_dir.mkdir(parents=True)
    (checkpoint_dir / f"{checkpoint_step:012d}.pth").write_bytes(b"checkpoint")
    return agent_dir


def test_local_registry_discovers_and_validates_agents(tmp_path):
    agents_root = tmp_path / "agents"
    make_agent(agents_root, "smoke", 0, 0)
    make_agent(agents_root, "smoke", 0, 1)

    registry = AgentRegistry(local_agents_root=agents_root)

    assert registry.list_sweeps("grouped") == ["smoke"]
    assert registry.discover_agent("grouped", "smoke", 0, 0) == "2026-01-01_00-00-00"
    assert registry.resolve_checkpoint_path(
        "grouped",
        "smoke",
        "layer_000000",
        "kv_head_000",
        "2026-01-01_00-00-00",
    ) == "checkpoints/000000000004.pth"

    discovered = registry.discover_all_agents("grouped", "smoke")
    assert discovered == {
        ("layer_000000", "kv_head_000"): "2026-01-01_00-00-00",
        ("layer_000000", "kv_head_001"): "2026-01-01_00-00-00",
    }


def test_local_registry_prefers_best_checkpoint(tmp_path):
    agents_root = tmp_path / "agents"
    agent_dir = make_agent(agents_root, "smoke", 1, 2)
    (agent_dir / "best_ckpt.pth").write_bytes(b"best")

    registry = AgentRegistry(local_agents_root=agents_root)

    assert registry.resolve_checkpoint_path(
        "grouped",
        "smoke",
        "layer_000001",
        "kv_head_002",
        "2026-01-01_00-00-00",
    ) == "best_ckpt.pth"


def test_local_registry_strict_unique_rejects_duplicate_agents(tmp_path):
    agents_root = tmp_path / "agents"
    make_agent(agents_root, "smoke", 0, 0, agent_id="a")
    make_agent(agents_root, "smoke", 0, 0, agent_id="b")

    registry = AgentRegistry(local_agents_root=agents_root)

    with pytest.raises(ValueError, match="Multiple agents"):
        registry.discover_all_agents("grouped", "smoke")
