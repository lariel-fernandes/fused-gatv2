from typing import NamedTuple

import matplotlib.figure
import pandas as pd

from .params import PyGComparisonParams
from .types import CaseError


class PyGComparisonReport(NamedTuple):
    """Comparison with PyG experiment report.

    **Results & Metrics**:

    - `timings`: DataFrame with one row per graph size and variant. Columns:
      - `num_nodes`: Number of nodes in the graph.
      - `num_edges`: Number of edges in the graph.
      - `variant`: Implementation:
        - `pyg`: ``torch_geometric.nn.GATv2Conv``.
        - `fused_gatv2`: CUDA kernel, with the compressed edge lookup built in advance.
        - `fused_gatv2_with_lookup`: CUDA kernel, with the compressed edge lookup built on every call.
      - `mean_ms`: Mean time in milliseconds across timing runs.
      - `std_ms`: Standard deviation of the time.
      - `num_runs`: Number of timing runs. It's lower for slow cases, due to the time budget.
      - `speedup`: How many times faster than `pyg`; empty if `pyg` failed.

    - `accuracy`: DataFrame with one row per graph size, comparing the outputs of `fused_gatv2` and `pyg`. Columns:
      - `num_nodes`: Number of nodes in the graph.
      - `max_abs_diff` / `mean_abs_diff`: Maximum and mean absolute difference between output elements.
      - `rel_l2_diff`: L2 norm of the difference, relative to the L2 norm of the `pyg` output.
      - `num_non_finite`: Number of NaN or infinite elements in the output of `fused_gatv2`.

    - `timings_plot`: Time vs graph size for each variant, on logarithmic scales.
    - `accuracy_plot`: Absolute difference vs graph size, on logarithmic scales.
    - `errors`: Exceptions raised, with the respective graph size and variant. Failed cases have no rows in the tables.
    - `torch_version`: Version of torch, including the CUDA version it was built with.
    - `cuda_device_name`: Name of the GPU used (e.g. ``"NVIDIA A100 80GB PCIe"``).
    - `cuda_compute_capability`: Compute capability of the GPU as a float (e.g. ``8.9``).
    - `cuda_memory_gib`: Total GPU memory.
    """

    params: PyGComparisonParams
    timings: pd.DataFrame
    accuracy: pd.DataFrame
    timings_plot: matplotlib.figure.Figure
    accuracy_plot: matplotlib.figure.Figure
    errors: list[CaseError]
    torch_version: str
    cuda_device_name: str
    cuda_compute_capability: float
    cuda_memory_gib: float
