"""GPU inventory — nvidia-smi query + GB→fraction conversion.

Machine shape is never assumed: card count, per-card capacity and model
name all come from the query, so a 2×4090 box and an 8×A100 box run the
same code with the same config.

The conversion exists because JAX takes a *fraction of total* memory
(``XLA_PYTHON_CLIENT_MEM_FRACTION``) while the operator thinks in
absolute GB: the same 8G is 33% of a 4090 and 10% of an 80G A100.
"""

import logging
import subprocess
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)

_QUERY = ["nvidia-smi",
          "--query-gpu=index,name,memory.total,memory.used,memory.free",
          "--format=csv,noheader,nounits"]

MIB = 1024 ** 2
GIB = 1024 ** 3


@dataclass
class Gpu:
    index: int
    name: str
    total_mib: int
    used_mib: int
    free_mib: int

    def to_dict(self) -> Dict[str, Any]:
        return {"index": self.index, "name": self.name,
                "total_mib": self.total_mib, "used_mib": self.used_mib,
                "free_mib": self.free_mib}


def parse_query(out: str) -> List[Gpu]:
    """Parse ``nvidia-smi --query-gpu`` CSV output.

    Cards whose memory can't be parsed (MIG-partitioned devices report
    ``[N/A]``) are skipped with a warning — never guessed at.  MIG is
    out of scope: both the memory query and CUDA device addressing
    differ there.
    """
    gpus: List[Gpu] = []
    for line in out.splitlines():
        if not line.strip():
            continue
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 5:
            logger.warning("Unparseable nvidia-smi line skipped: %r", line)
            continue
        try:
            gpus.append(Gpu(index=int(parts[0]), name=parts[1],
                            total_mib=int(parts[2]), used_mib=int(parts[3]),
                            free_mib=int(parts[4])))
        except ValueError:
            logger.warning("GPU %s: memory not reported (MIG?), skipped: %r",
                           parts[0], line)
    return gpus


def query(timeout: float = 10.0) -> List[Gpu]:
    """Current GPU inventory; empty list on machines without nvidia-smi."""
    try:
        proc = subprocess.run(_QUERY, capture_output=True, text=True, timeout=timeout)
    except (FileNotFoundError, subprocess.TimeoutExpired) as e:
        logger.debug("nvidia-smi unavailable (%s); GPU inventory empty", e)
        return []
    if proc.returncode != 0:
        logger.warning("nvidia-smi failed (rc=%d): %s", proc.returncode,
                       (proc.stderr or "").strip()[:200])
        return []
    return parse_query(proc.stdout)


def memory_fraction(memory_gb: float, gpu: Gpu) -> float:
    """Fraction of ``gpu``'s total memory that ``memory_gb`` represents.

    Rounded to 4 decimals (the env var is a string anyway) and clamped
    to (0, 1]; a request larger than the card is left at 1.0 so the
    child fails loudly at startup rather than being silently shrunk.
    """
    if memory_gb <= 0:
        raise ValueError(f"memory_gb must be positive, got {memory_gb}")
    fraction = memory_gb * GIB / (gpu.total_mib * MIB)
    return round(min(fraction, 1.0), 4)


class GpuInventory:
    """Cached inventory — nvidia-smi is cheap but not free; refresh on demand."""

    def __init__(self, ttl_s: float = 3.0):
        self._ttl = ttl_s
        self._gpus: List[Gpu] = []
        self._fetched_at: float = 0.0

    def get(self, force: bool = False) -> List[Gpu]:
        import time
        if force or time.monotonic() - self._fetched_at > self._ttl:
            self._gpus = query()
            self._fetched_at = time.monotonic()
        return self._gpus

    def find(self, index) -> Optional[Gpu]:
        for gpu in self.get():
            if str(gpu.index) == str(index):
                return gpu
        return None

    def suggest_gpu(self) -> Optional[str]:
        """Index (as string) of the card with the most free memory."""
        gpus = self.get()
        if not gpus:
            return None
        return str(max(gpus, key=lambda g: g.free_mib).index)
