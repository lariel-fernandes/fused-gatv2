from pathlib import Path

import pandas as pd
import pytest
import torch
import yaml

from fused_gatv2.eval.exercises import compare_with_pyg
from fused_gatv2.eval.io import save_report
from fused_gatv2.eval.params import PyGComparisonParams

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")

PARAMS = PyGComparisonParams(
    seed=42,
    num_nodes=[20, 50],
    in_degree=4,
    num_outliers=2,
    outlier_in_degree=10,
    node_dim=16,
    edge_dim=8,
    num_heads=4,
    head_dim=32,
    negative_slope=0.2,
    softmax_ref=1.0,
    dtype="float32",
    num_runs=2,
    num_warmup_runs=1,
    time_budget_s=None,
    tolerate_errors=False,
)


def test_compare_with_pyg(tmp_path: Path):
    """Test that all variants are timed, that the kernel is accurate and that the report is saved."""
    report = compare_with_pyg(PARAMS)

    assert len(report.timings) == 2 * 3
    assert (report.timings["num_runs"] == 2).all()
    assert (report.timings["mean_ms"] > 0).all()
    assert report.timings["num_edges"].unique().tolist() == [18 * 4 + 2 * 10, 48 * 4 + 2 * 10]
    assert report.accuracy["max_abs_diff"].max() < 1e-4
    assert report.accuracy["num_non_finite"].sum() == 0
    assert not report.errors

    save_report(tmp_path, report)
    names = {"README.md", "details.yml", "timings.csv", "accuracy.csv", "timings_plot.png", "accuracy_plot.png"}
    assert {p.name for p in tmp_path.iterdir()} == names
    assert len(pd.read_csv(tmp_path / "timings.csv")) == len(report.timings)

    details = yaml.safe_load((tmp_path / "details.yml").read_text())
    assert details["params"] == PARAMS._asdict()
    assert details["cuda_device_name"] == report.cuda_device_name


def test_compare_with_pyg_errors(tmp_path: Path):
    """Test that errors are recorded if tolerated, and otherwise raised."""
    params = PARAMS._replace(num_nodes=[5, 20], num_heads=3)  # Degree too high for 5 nodes; unsupported num_heads

    report = compare_with_pyg(params._replace(tolerate_errors=True))
    assert [(e.num_nodes, e.variant) for e in report.errors] == [
        (5, None),
        (20, "fused_gatv2"),
        (20, "fused_gatv2_with_lookup"),
    ]
    assert report.timings["variant"].tolist() == ["pyg"]
    save_report(tmp_path, report)
    assert len(yaml.safe_load((tmp_path / "details.yml").read_text())["errors"]) == 3

    with pytest.raises(AssertionError):
        compare_with_pyg(params)
