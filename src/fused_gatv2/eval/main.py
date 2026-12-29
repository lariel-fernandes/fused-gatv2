import argparse
from datetime import datetime
from pathlib import Path

from .exercises import compare_with_pyg
from .io import save_report
from .params import PyGComparisonParams

_FULL_PARAMS = PyGComparisonParams(
    seed=42,
    num_nodes=[1_000, 3_000, 10_000, 20_000],
    in_degree=40,
    num_outliers=0,
    outlier_in_degree=0,
    node_dim=128,
    edge_dim=128,
    num_heads=8,
    head_dim=64,
    negative_slope=0.2,
    softmax_ref=1.0,
    dtype="float32",
    num_runs=10,
    num_warmup_runs=2,
    time_budget_s=60,
    tolerate_errors=True,
)
_PROFILES = {
    "full": _FULL_PARAMS,
    # Quick validation of the evaluation itself
    "quick": _FULL_PARAMS._replace(
        num_nodes=[100, 300, 1_000],
        in_degree=10,
        num_heads=4,
        head_dim=32,
        num_runs=30,
        num_warmup_runs=3,
        time_budget_s=5,
    ),
}


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare the CUDA kernel with PyG across graph sizes")
    parser.add_argument("--profile", choices=_PROFILES, default="full", help="Set of parameters to use")
    params = _PROFILES[parser.parse_args().profile]

    path = Path("data") / "pyg_comparison" / datetime.now().strftime("%Y-%m-%dT%H:%M:%S")
    report = compare_with_pyg(params)
    save_report(path, report)

    print(report.timings.to_string(index=False, na_rep=""))
    print(report.accuracy.to_string(index=False))
    for error in report.errors:
        print(f"Failed: {error.num_nodes} nodes, {error.variant or 'inputs'}: {error.error!r}"[:200])
    print(f"Report saved to {path}")


if __name__ == "__main__":
    main()
