"""Shared fixtures: a fake train-server tree (used as a local-path
TrainSource — rsync/find/du then run without ssh)."""

import pytest


def make_step(run_dir, step, committed=True, legacy=False, payload=b"x" * 4096):
    step_dir = run_dir / step
    (step_dir / "params").mkdir(parents=True)
    (step_dir / "params" / "weights.bin").write_bytes(payload)
    (step_dir / "assets").mkdir()
    (step_dir / "assets" / "norm_stats.json").write_text("{}")
    if not legacy:
        (step_dir / "metadata").mkdir()
        (step_dir / "metadata" / "train_config.yaml").write_text("name: test")
    if committed:
        (step_dir / "_CHECKPOINT_METADATA").write_text("")
    return step_dir


@pytest.fixture
def train_root(tmp_path):
    """Fake train server:

    g1/run_a/10000   committed, with metadata
    g1/run_a/20000   committed, with metadata
    g1/run_b/10000   committed, legacy (no metadata dir)
    g2/run_c/5000    NOT committed (mid-training)
    plus run-level scatter files and legacy .tar files to be ignored —
    both by the scanner and by the sync (run_a carries a .tar next to
    its step dirs, which is what real train servers look like).
    """
    root = tmp_path / "train"
    run_a = root / "g1" / "run_a"
    make_step(run_a, "10000")
    make_step(run_a, "20000")
    (run_a / "wandb_id.txt").write_text("wb-123")
    (run_a / "run_a.tar").write_bytes(b"tar" * 1024)
    make_step(root / "g1" / "run_b", "10000", legacy=True)
    (root / "g1" / "run_b.tar").parent.mkdir(parents=True, exist_ok=True)
    (root / "g1" / "run_b.tar").write_bytes(b"tar")
    make_step(root / "g2" / "run_c", "5000", committed=False)
    return root
