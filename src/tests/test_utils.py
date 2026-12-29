import pytest
import torch

from fused_gatv2.utils import build_compressed_edge_lookup
from fused_gatv2.types import CompressedEdgeLookup


@pytest.mark.parametrize(
    "edge_dim,dtype,device",
    [
        (4, torch.float32, "cpu"),
        (8, torch.float32, "cpu"),
        (16, torch.float16, "cpu"),
        pytest.param(
            4,
            torch.float32,
            "cuda",
            marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available"),
        ),
        pytest.param(
            8,
            torch.float16,
            "cuda",
            marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available"),
        ),
    ],
)
def test_build_compressed_edge_lookup(edge_dim, dtype, device):
    """Test build_compressed_edge_lookup with various dimensions and devices.

    Uses a fixed graph structure for easy debugging (now groups by target/incoming edges):
    - Node 0 <- 1, 4
    - Node 1 <- 0, 4
    - Node 2 <- 0, 1
    - Node 3 <- 0, 2
    - Node 4 <- (no incoming edges)
    """
    device = torch.device(device)
    num_nodes = 5
    num_edges = 8

    # Hard-coded edge mapping (scrambled order to test sorting)
    # Sources: [1, 0, 4, 0, 2, 4, 1, 0]
    # Targets: [0, 3, 1, 1, 3, 0, 2, 2]
    edge_mapping = torch.tensor([[1, 0, 4, 0, 2, 4, 1, 0], [0, 3, 1, 1, 3, 0, 2, 2]], dtype=torch.long, device=device)

    # Random edge features
    torch.manual_seed(42)
    edge_feat = torch.randn(num_edges, edge_dim, dtype=dtype, device=device)

    # Build compressed edge lookup
    result = build_compressed_edge_lookup(num_nodes, edge_feat, edge_mapping)

    # Verify return type
    assert isinstance(result, CompressedEdgeLookup)

    # Verify shapes
    assert result.edge_feat.shape == (num_edges, edge_dim)
    assert result.edge_sources.shape == (num_edges,)
    assert result.edge_offsets.shape == (num_nodes + 1,)

    # Verify dtypes
    assert result.edge_feat.dtype == dtype
    assert result.edge_sources.dtype == torch.int64
    assert result.edge_offsets.dtype == torch.int64

    # Verify device (compare type since cuda:0 != cuda without index)
    assert result.edge_feat.device.type == device.type
    assert result.edge_sources.device.type == device.type
    assert result.edge_offsets.device.type == device.type

    # Verify edge count consistency
    total_edges = (result.edge_offsets[1:] - result.edge_offsets[:-1]).sum()
    assert total_edges == num_edges, f"Expected {num_edges} edges, got {total_edges}"

    # Verify offsets are monotonically increasing
    assert torch.all(result.edge_offsets[1:] >= result.edge_offsets[:-1])

    # Verify first offset is 0 and last offset equals num_edges
    assert result.edge_offsets[0] == 0
    assert result.edge_offsets[-1] == num_edges

    # Verify all target indices are valid
    assert torch.all(result.edge_sources >= 0)
    assert torch.all(result.edge_sources < num_nodes)

    # Verify expected structure based on our hard-coded graph
    # Node 0 <- [1, 4] (2 incoming edges)
    assert result.edge_offsets[1] - result.edge_offsets[0] == 2
    node_0_sources = result.edge_sources[result.edge_offsets[0] : result.edge_offsets[1]]
    assert torch.equal(torch.sort(node_0_sources)[0], torch.tensor([1, 4], device=device))

    # Node 1 <- [0, 4] (2 incoming edges)
    assert result.edge_offsets[2] - result.edge_offsets[1] == 2
    node_1_sources = result.edge_sources[result.edge_offsets[1] : result.edge_offsets[2]]
    assert torch.equal(torch.sort(node_1_sources)[0], torch.tensor([0, 4], device=device))

    # Node 2 <- [0, 1] (2 incoming edges)
    assert result.edge_offsets[3] - result.edge_offsets[2] == 2
    node_2_sources = result.edge_sources[result.edge_offsets[2] : result.edge_offsets[3]]
    assert torch.equal(torch.sort(node_2_sources)[0], torch.tensor([0, 1], device=device))

    # Node 3 <- [0, 2] (2 incoming edges)
    assert result.edge_offsets[4] - result.edge_offsets[3] == 2
    node_3_sources = result.edge_sources[result.edge_offsets[3] : result.edge_offsets[4]]
    assert torch.equal(torch.sort(node_3_sources)[0], torch.tensor([0, 2], device=device))

    # Node 4 <- [] (0 incoming edges)
    assert result.edge_offsets[5] - result.edge_offsets[4] == 0


def test_build_compressed_edge_lookup_empty_nodes():
    """Test that nodes with no incoming edges are handled correctly."""
    num_nodes = 5
    num_edges = 3
    edge_dim = 4

    # Create edges: 0->1, 2->3, 4->0 (nodes 2 and 4 have no incoming edges)
    edge_mapping = torch.tensor([[0, 2, 4], [1, 3, 0]], dtype=torch.long)
    edge_feat = torch.randn(num_edges, edge_dim)

    result = build_compressed_edge_lookup(num_nodes, edge_feat, edge_mapping)

    # Nodes 2 and 4 should have empty ranges (no incoming edges)
    assert result.edge_offsets[2] == result.edge_offsets[3]  # Node 2 has no incoming edges
    assert result.edge_offsets[4] == result.edge_offsets[5]  # Node 4 has no incoming edges

    # Node 0 should have 1 incoming edge (from node 4)
    assert result.edge_offsets[1] - result.edge_offsets[0] == 1

    # Node 1 should have 1 incoming edge (from node 0)
    assert result.edge_offsets[2] - result.edge_offsets[1] == 1

    # Node 3 should have 1 incoming edge (from node 2)
    assert result.edge_offsets[4] - result.edge_offsets[3] == 1


def test_build_compressed_edge_lookup_multiple_edges_per_node():
    """Test nodes with multiple incoming edges."""
    num_nodes = 4
    num_edges = 6
    edge_dim = 4

    # Node 0 <- 1, 2
    # Node 1 <- 0, 2
    # Node 2 <- 0
    # Node 3 <- 0
    edge_mapping = torch.tensor([[0, 0, 0, 1, 2, 2], [1, 2, 3, 0, 0, 1]], dtype=torch.long)
    edge_feat = torch.randn(num_edges, edge_dim)

    result = build_compressed_edge_lookup(num_nodes, edge_feat, edge_mapping)

    # Node 0 should have 2 incoming edges (from nodes 1 and 2)
    assert result.edge_offsets[1] - result.edge_offsets[0] == 2

    # Node 1 should have 2 incoming edges (from nodes 0 and 2)
    assert result.edge_offsets[2] - result.edge_offsets[1] == 2

    # Node 2 should have 1 incoming edge (from node 0)
    assert result.edge_offsets[3] - result.edge_offsets[2] == 1

    # Node 3 should have 1 incoming edge (from node 0)
    assert result.edge_offsets[4] - result.edge_offsets[3] == 1

    # Verify sources for node 0
    node_0_sources = result.edge_sources[result.edge_offsets[0] : result.edge_offsets[1]]
    assert torch.equal(torch.sort(node_0_sources)[0], torch.tensor([1, 2]))
