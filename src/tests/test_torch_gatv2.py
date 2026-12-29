import pytest
import torch
from torch_geometric.nn import GATv2Conv

from fused_gatv2._impl import torch_gatv2
from fused_gatv2.utils import build_compressed_edge_lookup

# Must be among the options that the extension was built for (see `extra-build-variables` in pyproject.toml)
NUM_HEADS = 4
HEAD_DIM = 32


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
@pytest.mark.parametrize("softmax_ref", [0.0, 1.0, 10.0])
@pytest.mark.parametrize("dtype,tolerance", [(torch.float32, 1e-4), (torch.float64, 1e-10)])
def test_torch_gatv2_matches_pyg(dtype, tolerance, softmax_ref):
    """Test that the CUDA kernel matches the PyG implementation, regardless of the softmax reference point."""
    num_nodes = 500
    in_degree = 10
    node_dim = 32
    edge_dim = 32
    negative_slope = 0.25  # Exactly representable, since the kernel takes it in single precision for all dtypes

    torch.manual_seed(42)
    device = torch.device("cuda")

    # Connect each node to the next ones in cyclic order, then shuffle the edges so they are not sorted by target
    targets = torch.arange(num_nodes).repeat_interleave(in_degree)
    sources = (targets + torch.arange(1, in_degree + 1).repeat(num_nodes)) % num_nodes
    edge_mapping = torch.stack([sources, targets])[:, torch.randperm(num_nodes * in_degree)].int().to(device)

    node_feat = torch.randn(num_nodes, node_dim, dtype=dtype, device=device)
    edge_feat = torch.randn(num_nodes * in_degree, edge_dim, dtype=dtype, device=device)

    layer = GATv2Conv(
        in_channels=node_dim,
        out_channels=HEAD_DIM,
        heads=NUM_HEADS,
        negative_slope=negative_slope,
        add_self_loops=False,
        edge_dim=edge_dim,
        bias=False,
        share_weights=True,
    )
    layer = layer.to(device=device, dtype=dtype).eval()
    lookup = build_compressed_edge_lookup(num_nodes, edge_feat, edge_mapping)

    with torch.no_grad():
        expected = layer(node_feat, edge_mapping, edge_attr=edge_feat)
        result = torch_gatv2(
            lookup.edge_offsets,
            lookup.edge_sources,
            lookup.edge_feat,
            node_feat,
            layer.lin_edge.weight.t().contiguous(),
            layer.lin_l.weight.t().contiguous(),
            layer.att.squeeze(0),
            negative_slope,
            softmax_ref,
        )

    torch.testing.assert_close(result, expected, rtol=tolerance, atol=tolerance)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
def test_torch_gatv2_releases_output_memory():
    """Test that the GPU memory of the output is released along with its tensor."""
    num_nodes = 20_000
    num_calls = 20
    out_dim = NUM_HEADS * HEAD_DIM
    output_bytes = num_nodes * out_dim * torch.float32.itemsize
    inputs = _get_simple_inputs(num_nodes)

    torch_gatv2(*inputs, 0.2, 0.0)  # Warm-up, for one-time allocations
    torch.cuda.synchronize()
    free_before = torch.cuda.mem_get_info()[0]

    for _ in range(num_calls):
        output = torch_gatv2(*inputs, 0.2, 0.0)
        assert (output == 8).all()  # The memory must remain valid while the tensor is alive
    del output

    # Tolerate some variation, as other processes may also use the GPU
    leaked = free_before - torch.cuda.mem_get_info()[0]
    assert leaked < num_calls * output_bytes / 4, f"{leaked / 2**20:.0f} MiB were not released"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
def test_torch_gatv2_out_of_memory():
    """Test that running out of GPU memory raises an error and doesn't prevent later calls."""
    inputs = _get_simple_inputs(num_nodes=20_000)

    torch.cuda.empty_cache()
    torch.cuda.set_per_process_memory_fraction(
        torch.cuda.memory_reserved() / torch.cuda.get_device_properties().total_memory
    )
    try:
        with pytest.raises(torch.OutOfMemoryError):
            torch_gatv2(*inputs, 0.2, 0.0)
    finally:
        torch.cuda.set_per_process_memory_fraction(1.0)

    assert (torch_gatv2(*inputs, 0.2, 0.0) == 8).all()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
def test_torch_gatv2_custom_stream():
    """Test that the kernel runs in order with other operations on the current stream, if not the default one."""
    inputs = _get_simple_inputs(num_nodes=20_000)
    node_feat = inputs[3]
    busy = torch.ones(2000, 2000, device="cuda")

    with torch.cuda.stream(torch.cuda.Stream()):
        for _ in range(20):
            busy = busy @ busy / 2000  # Delay the next operations of this stream
        node_feat.mul_(2)
        output = torch_gatv2(*inputs, 0.2, 0.0)
        assert (output == 16).all()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
@pytest.mark.parametrize("position", [0, 1])
def test_torch_gatv2_requires_int32_indices(position):
    """Test that edge offsets and sources of other integer types are rejected."""
    inputs = list(_get_simple_inputs(num_nodes=10))
    inputs[position] = inputs[position].long()
    with pytest.raises(RuntimeError, match="must be int32"):
        torch_gatv2(*inputs, 0.2, 0.0)


def _get_simple_inputs(num_nodes: int) -> tuple[torch.Tensor, ...]:
    """Inputs for a graph with a single edge per node, all from node 0, where all output elements are equal to 8."""
    device = torch.device("cuda")
    out_dim = NUM_HEADS * HEAD_DIM
    return (
        torch.arange(num_nodes + 1, dtype=torch.int32, device=device),
        torch.zeros(num_nodes, dtype=torch.int32, device=device),
        torch.ones(num_nodes, 8, device=device),
        torch.ones(num_nodes, 8, device=device),
        torch.ones(8, out_dim, device=device),
        torch.ones(8, out_dim, device=device),
        torch.zeros(NUM_HEADS, HEAD_DIM, device=device),
    )
