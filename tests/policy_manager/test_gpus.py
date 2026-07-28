"""GPU inventory parsing and GB→fraction conversion.

Fixtures cover two machine shapes so the conversion is exercised on
different card capacities — the same 8G must come out as a different
fraction on a 4090 than on an A100.
"""

import pytest

from robot_bridge.policy_manager.gpus import Gpu, GpuInventory, memory_fraction, parse_query

TWO_4090 = """0, NVIDIA GeForce RTX 4090, 24564, 16800, 7764
1, NVIDIA GeForce RTX 4090, 24564, 17, 24067
"""

EIGHT_A100 = "".join(
    f"{i}, NVIDIA A100-SXM4-80GB, 81920, {i * 1000}, {81920 - i * 1000}\n"
    for i in range(8)
)

WITH_MIG = """0, NVIDIA A100-SXM4-40GB, 40960, 1024, 39936
1, NVIDIA A100-SXM4-40GB, [N/A], [N/A], [N/A]
"""


def test_parse_two_4090():
    gpus = parse_query(TWO_4090)
    assert [g.index for g in gpus] == [0, 1]
    assert gpus[0].total_mib == 24564 and gpus[0].free_mib == 7764
    assert gpus[1].name == "NVIDIA GeForce RTX 4090"


def test_parse_eight_a100():
    gpus = parse_query(EIGHT_A100)
    assert len(gpus) == 8
    assert all(g.total_mib == 81920 for g in gpus)


def test_parse_skips_unparseable_cards():
    gpus = parse_query(WITH_MIG)
    assert [g.index for g in gpus] == [0]        # MIG card skipped, not guessed


def test_parse_empty():
    assert parse_query("") == []
    assert parse_query("\n\n") == []


@pytest.mark.parametrize("total_mib,expected", [
    (24564, 0.3335),    # RTX 4090
    (81920, 0.1),       # A100 80G
    (40960, 0.2),       # A100 40G
])
def test_memory_fraction_scales_with_card(total_mib, expected):
    gpu = Gpu(index=0, name="x", total_mib=total_mib, used_mib=0, free_mib=total_mib)
    assert memory_fraction(8, gpu) == pytest.approx(expected, abs=1e-4)


def test_memory_fraction_clamped_and_validated():
    gpu = Gpu(index=0, name="x", total_mib=24564, used_mib=0, free_mib=24564)
    # more than the card holds → 1.0, child fails loudly at startup
    assert memory_fraction(64, gpu) == 1.0
    with pytest.raises(ValueError):
        memory_fraction(0, gpu)


def test_inventory_without_nvidia_smi(monkeypatch):
    monkeypatch.setattr("robot_bridge.policy_manager.gpus.query", lambda: [])
    inv = GpuInventory()
    assert inv.get() == []
    assert inv.find(0) is None
    assert inv.suggest_gpu() is None


def test_inventory_suggests_most_free(monkeypatch):
    gpus = parse_query(TWO_4090)
    monkeypatch.setattr("robot_bridge.policy_manager.gpus.query", lambda: gpus)
    inv = GpuInventory()
    assert inv.suggest_gpu() == "1"             # 24067 MiB free vs 7764
    assert inv.find("1").free_mib == 24067
