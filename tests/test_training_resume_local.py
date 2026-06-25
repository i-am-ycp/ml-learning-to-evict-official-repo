import os
from pathlib import Path

from omegaconf import OmegaConf

from kvcompression.metrics import MetricsManager
from kvcompression.utils.training_checkpointer import TrainingCheckpointer


def touch_checkpoint(
    storage_dir: Path, run_id: str, step: int, mtime_ns: int = 0
) -> Path:
    checkpoint_path = storage_dir / run_id / "checkpoints" / f"{step:012d}.pth"
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    checkpoint_path.write_bytes(b"checkpoint")
    if mtime_ns:
        os.utime(checkpoint_path, ns=(mtime_ns, mtime_ns))
    return checkpoint_path


def make_config(**resume_overrides):
    resume = {
        "enabled": True,
        "checkpoint_interval": 1,
        "max_checkpoints_to_keep": 32,
    }
    resume.update(resume_overrides)
    return OmegaConf.create({"resume": resume})


def test_auto_resume_is_opt_in(tmp_path):
    storage_dir = tmp_path / "agents" / "head"
    touch_checkpoint(storage_dir, "run_a", 4)

    checkpointer = TrainingCheckpointer(
        storage_dir=storage_dir,
        config=make_config(),
    )

    assert checkpointer.check_for_resume() is None
    assert checkpointer.resume_run_dir is None


def test_auto_resume_selects_latest_numeric_checkpoint(tmp_path):
    storage_dir = tmp_path / "agents" / "head"
    touch_checkpoint(storage_dir, "run_a", 4)
    expected = touch_checkpoint(storage_dir, "run_a", 16)
    touch_checkpoint(storage_dir, "run_b", 8)

    checkpointer = TrainingCheckpointer(
        storage_dir=storage_dir,
        config=make_config(auto_resume=True),
    )

    assert checkpointer.check_for_resume() == expected
    assert checkpointer.resume_run_dir == expected.parent.parent


def test_explicit_resume_checkpoint_sets_run_dir(tmp_path):
    storage_dir = tmp_path / "agents" / "head"
    checkpoint_path = touch_checkpoint(storage_dir, "run_a", 4)

    checkpointer = TrainingCheckpointer(
        storage_dir=storage_dir,
        config=make_config(checkpoint_path=str(checkpoint_path)),
    )

    assert checkpointer.check_for_resume() == checkpoint_path
    assert checkpointer.resume_run_dir == storage_dir / "run_a"


def test_metrics_manager_reuses_initial_run_path(tmp_path):
    run_path = tmp_path / "agents" / "head" / "run_a"
    manager = MetricsManager(initial_run_path=run_path)

    assert manager.default_run_dir(tmp_path / "unused") == run_path
    assert run_path.is_dir()
