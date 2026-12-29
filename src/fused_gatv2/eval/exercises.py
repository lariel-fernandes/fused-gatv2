import gc
from collections.abc import Callable
from typing import NamedTuple

import numpy as np
import pandas as pd
import torch
from torch_geometric.nn import GATv2Conv
from tqdm import tqdm

from fused_gatv2._impl import torch_gatv2
from fused_gatv2.types import CompressedEdgeLookup
from fused_gatv2.utils import build_compressed_edge_lookup

from .params import PyGComparisonParams
from .plot import plot_accuracy, plot_timings
from .reports import PyGComparisonReport
from .types import CaseError
from .utils import time_cuda_op


def compare_with_pyg(params: PyGComparisonParams) -> PyGComparisonReport:
    """Compare the outputs and execution times of the CUDA kernel with PyG, across graph sizes."""
    timing_rows: list[dict] = []
    accuracy_rows: list[dict] = []
    errors: list[CaseError] = []

    with torch.cuda.device(params.cuda_device_id), torch.no_grad():
        for num_nodes in tqdm(params.num_nodes, desc="Graph sizes"):
            result = _run_case(params, num_nodes)
            timing_rows += result.timings
            accuracy_rows += result.accuracy
            errors += result.errors
            # Release the inputs before the next case
            gc.collect()
            torch.cuda.empty_cache()

    timings = pd.DataFrame(timing_rows, columns=_TIMING_COLUMNS)
    accuracy = pd.DataFrame(accuracy_rows, columns=_ACCURACY_COLUMNS)
    device = torch.cuda.get_device_properties(params.cuda_device_id)
    subtitle = (
        f"{params.num_heads} heads x {params.head_dim} | {params.in_degree} edges per node | "
        f"{params.dtype} | {device.name}"
    )

    return PyGComparisonReport(
        params=params,
        timings=timings,
        accuracy=accuracy,
        timings_plot=plot_timings(timings, subtitle),
        accuracy_plot=plot_accuracy(accuracy, subtitle),
        errors=errors,
        torch_version=str(torch.__version__),
        cuda_device_name=device.name,
        cuda_compute_capability=device.major + device.minor / 10,
        cuda_memory_gib=device.total_memory / 2**30,
    )


_TIMING_COLUMNS = ["num_nodes", "num_edges", "variant", "mean_ms", "std_ms", "num_runs", "speedup"]
_ACCURACY_COLUMNS = ["num_nodes", "max_abs_diff", "mean_abs_diff", "rel_l2_diff", "num_non_finite"]


class _CaseResult(NamedTuple):
    timings: list[dict]
    accuracy: list[dict]
    errors: list[CaseError]


class _Case(NamedTuple):
    """Inputs shared by all variants."""

    layer: GATv2Conv
    node_feat: torch.Tensor
    edge_feat: torch.Tensor
    edge_mapping: torch.Tensor
    lookup: CompressedEdgeLookup
    softmax_ref: float


def _run_case(params: PyGComparisonParams, num_nodes: int) -> _CaseResult:
    result = _CaseResult([], [], [])
    outputs: dict[str, torch.Tensor] = {}
    mean_times: dict[str, float] = {}
    variant = None

    try:
        case = _build_case(params, num_nodes)
    except Exception as e:
        _handle_error(params, result, num_nodes, variant, e)
        return result

    for variant, run in _VARIANTS.items():
        try:
            outputs[variant] = run(case)
            times_ms = time_cuda_op(
                lambda: run(case),  # noqa: B023
                num_warmup=params.num_warmup_runs,
                num_runs=params.num_runs,
                time_budget_s=params.time_budget_s,
            )
        except Exception as e:
            _handle_error(params, result, num_nodes, variant, e)
            continue

        mean_times[variant] = float(np.mean(times_ms))
        result.timings.append({
            "num_nodes": num_nodes,
            "num_edges": case.edge_mapping.size(1),
            "variant": variant,
            "mean_ms": mean_times[variant],
            "std_ms": float(np.std(times_ms)),
            "num_runs": len(times_ms),
            "speedup": mean_times["pyg"] / mean_times[variant] if "pyg" in mean_times else None,
        })

    if "pyg" in outputs and "fused_gatv2" in outputs:
        result.accuracy.append({"num_nodes": num_nodes, **_get_accuracy(outputs["fused_gatv2"], outputs["pyg"])})

    return result


def _handle_error(
    params: PyGComparisonParams, result: _CaseResult, num_nodes: int, variant: str | None, error: Exception
) -> None:
    if not params.tolerate_errors:
        raise error
    # Drop the traceback, as its frames would keep tensors allocated
    result.errors.append(CaseError(num_nodes, variant, error.with_traceback(None)))


def _build_case(params: PyGComparisonParams, num_nodes: int) -> _Case:
    torch.manual_seed(params.seed)
    device = torch.device("cuda", params.cuda_device_id)
    dtype = getattr(torch, params.dtype)

    edge_mapping = _build_edge_mapping(num_nodes, params.in_degree, params.num_outliers, params.outlier_in_degree).to(
        device
    )
    node_feat = torch.randn(num_nodes, params.node_dim, dtype=dtype, device=device)
    edge_feat = torch.randn(edge_mapping.size(1), params.edge_dim, dtype=dtype, device=device)

    layer = GATv2Conv(
        in_channels=params.node_dim,
        out_channels=params.head_dim,
        heads=params.num_heads,
        negative_slope=params.negative_slope,
        add_self_loops=False,
        edge_dim=params.edge_dim,
        bias=False,
        share_weights=True,
    )

    return _Case(
        layer=layer.to(device=device, dtype=dtype).eval(),
        node_feat=node_feat,
        edge_feat=edge_feat,
        edge_mapping=edge_mapping,
        lookup=build_compressed_edge_lookup(num_nodes, edge_feat, edge_mapping),
        softmax_ref=params.softmax_ref,
    )


def _build_edge_mapping(num_nodes: int, in_degree: int, num_outliers: int, outlier_in_degree: int) -> torch.Tensor:
    """Build source to target edge mappings with shape (2, num_edges), without self-loops or repeated edges."""
    assert num_outliers <= num_nodes, f"num_outliers ({num_outliers}) must not exceed num_nodes ({num_nodes})"
    assert max(in_degree, outlier_in_degree) < num_nodes, f"in-degrees must be lower than num_nodes ({num_nodes})"

    degrees = torch.full((num_nodes,), in_degree)
    degrees[:num_outliers] = outlier_in_degree

    # Connect each node to the next ones in cyclic order
    targets = torch.arange(num_nodes).repeat_interleave(degrees)
    first_edges = (degrees.cumsum(0) - degrees).repeat_interleave(degrees)
    sources = (targets + 1 + torch.arange(len(targets)) - first_edges) % num_nodes

    # Permute the node IDs, so that neither the outliers nor the edges are sorted by target
    return torch.randperm(num_nodes)[torch.stack([sources, targets])].int()


def _run_pyg(case: _Case) -> torch.Tensor:
    return case.layer(case.node_feat, case.edge_mapping, edge_attr=case.edge_feat)


def _run_fused_gatv2(case: _Case) -> torch.Tensor:
    return torch_gatv2(
        case.lookup.edge_offsets,
        case.lookup.edge_sources,
        case.lookup.edge_feat,
        case.node_feat,
        case.layer.lin_edge.weight.t().contiguous(),
        case.layer.lin_l.weight.t().contiguous(),
        case.layer.att.squeeze(0),
        case.layer.negative_slope,
        case.softmax_ref,
    )


def _run_fused_gatv2_with_lookup(case: _Case) -> torch.Tensor:
    lookup = build_compressed_edge_lookup(len(case.node_feat), case.edge_feat, case.edge_mapping)
    return _run_fused_gatv2(case._replace(lookup=lookup))


# PyG goes first, as it's the reference for the others
_VARIANTS: dict[str, Callable[[_Case], torch.Tensor]] = {
    "pyg": _run_pyg,
    "fused_gatv2": _run_fused_gatv2,
    "fused_gatv2_with_lookup": _run_fused_gatv2_with_lookup,
}


def _get_accuracy(output: torch.Tensor, expected: torch.Tensor) -> dict[str, float | int]:
    diff = (output - expected).abs()
    return {
        "max_abs_diff": diff.max().item(),
        "mean_abs_diff": diff.mean().item(),
        "rel_l2_diff": (diff.norm() / expected.norm()).item(),
        "num_non_finite": (~output.isfinite()).sum().item(),
    }
