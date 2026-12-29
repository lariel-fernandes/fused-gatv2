import time
import traceback
from collections.abc import Callable
from typing import Any

import torch
import yaml


def time_cuda_op(
    op: Callable[[], Any],
    num_warmup: int,
    num_runs: int,
    time_budget_s: float | None = None,
) -> list[float]:
    """Time a CUDA operation using CUDA events. Returns per-run elapsed times in milliseconds.

    :param op: Callable to time; must submit work to the default CUDA stream of the current device.
    :param num_warmup: Number of warm-up calls before measurement (not timed).
    :param num_runs: Number of timed calls.
    :param time_budget_s: Stop repeating once this much time has passed, including warm-ups.
                          At least one time is always returned: if the warm-up alone exhausts the budget,
                          it becomes the only measurement, so slow operations run just once.
    """
    start = time.perf_counter()
    times_ms: list[float] = []

    for i in range(num_warmup + num_runs):
        elapsed = _time_cuda_call(op)
        out_of_budget = time_budget_s is not None and time.perf_counter() - start >= time_budget_s
        if i >= num_warmup or out_of_budget:
            times_ms.append(elapsed)
        if out_of_budget:
            break

    return times_ms


def dump_yaml(data: Any) -> str:
    """Serialize to YAML, with support for named tuples (as dictionaries) and exceptions (as their traceback)."""
    return yaml.dump(data, Dumper=_Dumper, sort_keys=False, width=float("inf"))


def _time_cuda_call(op: Callable[[], Any]) -> float:
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    torch.cuda.synchronize()
    start.record()
    op()
    end.record()
    torch.cuda.synchronize()
    return start.elapsed_time(end)


class _Dumper(yaml.Dumper):
    def represent_data(self, data):
        if isinstance(data, tuple) and hasattr(data, "_asdict"):
            data = data._asdict()
        if isinstance(data, Exception):
            data = "".join(traceback.format_exception(data))
        return super().represent_data(data)
