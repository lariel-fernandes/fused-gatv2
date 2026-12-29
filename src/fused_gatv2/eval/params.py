from typing import NamedTuple


class PyGComparisonParams(NamedTuple):
    """Parameters for the comparison with PyG.

    - `seed`: RNG seed for the graph, features and weights.
    - `num_nodes`: Graph sizes to test, in ascending order.
    - `in_degree`: Number of incoming edges per node.
    - `num_outliers`: Number of nodes with a higher number of incoming edges, to test unbalanced graphs.
    - `outlier_in_degree`: Number of incoming edges per outlier node.
    - `node_dim`: Size of the input node features.
    - `edge_dim`: Size of the input edge features.
    - `num_heads`: Number of attention heads. Must be supported by the current build of the extension.
    - `head_dim`: Size of each attention head. Must be supported by the current build of the extension.
    - `negative_slope`: LeakyReLU negative slope.
    - `softmax_ref`: Fixed softmax reference point.
    - `dtype`: Torch dtype name for features and weights (e.g. ``"float32"``).
    - `num_runs`: Maximum number of timed runs per graph size and variant.
    - `num_warmup_runs`: Number of warm-up calls before timing begins (not measured).
    - `time_budget_s`: Time after which a variant isn't repeated any more for the same graph size.
      If the warm-up alone takes longer, it becomes the only measurement. ``None`` for no limit.
    - `tolerate_errors`: If ``True``, errors are recorded and the experiment continues.
      If ``False``, the first error is re-raised immediately.
    - `cuda_device_id`: Integer ID of the CUDA device to use.
    """

    seed: int
    num_nodes: list[int]
    in_degree: int
    num_outliers: int
    outlier_in_degree: int
    node_dim: int
    edge_dim: int
    num_heads: int
    head_dim: int
    negative_slope: float
    softmax_ref: float
    dtype: str
    num_runs: int
    num_warmup_runs: int
    time_budget_s: float | None
    tolerate_errors: bool
    cuda_device_id: int = 0
