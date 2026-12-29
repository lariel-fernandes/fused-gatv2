import pytest
import torch
from torch_geometric.nn import GATv2Conv as PyGGATv2Conv

from fused_gatv2.torch import GATv2Conv
from fused_gatv2.utils import build_compressed_edge_lookup

NUM_NODES = 200
NUM_EDGES = 2_000
# Must be among the options that the extension was built for (see `extra-build-variables` in pyproject.toml)
KWARGS = dict(in_channels=16, out_channels=32, heads=4, edge_dim=8, add_self_loops=False, share_weights=True)

requires_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")


@requires_cuda
@pytest.mark.parametrize("concat", [True, False])
@pytest.mark.parametrize("bias", [True, False])
def test_matches_pyg(concat, bias):
    """Test that results match PyG with the same state dict, including for nodes without incoming edges."""
    x, edge_index, edge_attr = _get_inputs()
    expected_layer = PyGGATv2Conv(**KWARGS, concat=concat, bias=bias).cuda()
    if bias:
        torch.nn.init.normal_(expected_layer.bias)  # Initialized to zero by default
    layer = GATv2Conv(**KWARGS, concat=concat, bias=bias).cuda()
    layer.load_state_dict(expected_layer.state_dict())

    with torch.no_grad():
        expected = expected_layer(x, edge_index, edge_attr)
        result = layer(x, edge_index, edge_attr)

    assert (torch.bincount(edge_index[1], minlength=NUM_NODES) == 0).any()
    torch.testing.assert_close(result, expected, rtol=1e-4, atol=1e-4)


@requires_cuda
@pytest.mark.parametrize("index_dtype", [torch.int32, torch.int64])
def test_reuses_lookup(index_dtype):
    """Test that a pre-built lookup gives the same results, for the original and for other edge features."""
    x, edge_index, edge_attr = _get_inputs()
    layer = GATv2Conv(**KWARGS).cuda()
    lookup = build_compressed_edge_lookup(NUM_NODES, edge_attr, edge_index.to(index_dtype))
    other_edge_attr = torch.randn_like(edge_attr)

    with torch.no_grad():
        expected = layer(x, edge_index, edge_attr)
        other_expected = layer(x, edge_index, other_edge_attr)
        torch.testing.assert_close(layer(x, lookup=lookup), expected)
        torch.testing.assert_close(layer(x, edge_attr=other_edge_attr, lookup=lookup), other_expected)

    assert not torch.allclose(expected, other_expected)


@requires_cuda
def test_backward_not_implemented():
    """Test that the backward pass raises an error, instead of leaving the parameters without gradients."""
    out = GATv2Conv(**KWARGS).cuda()(*_get_inputs())
    with pytest.raises(NotImplementedError, match="backward"):
        out.sum().backward()


@requires_cuda
def test_dropout_only_in_eval_mode():
    layer = GATv2Conv(**KWARGS, dropout=0.5).cuda()
    with pytest.raises(NotImplementedError, match="dropout"):
        layer(*_get_inputs())
    layer.eval()(*_get_inputs())


@pytest.mark.parametrize(
    "kwargs",
    [
        dict(in_channels=(16, 16)),
        dict(add_self_loops=True),
        dict(edge_dim=None),
        dict(share_weights=False),
        dict(residual=True),
    ],
)
def test_unsupported_options(kwargs):
    with pytest.raises(NotImplementedError):
        GATv2Conv(**{**KWARGS, **kwargs})


def test_invalid_inputs():
    layer = GATv2Conv(**KWARGS)
    x, edge_index, edge_attr = _get_inputs(device="cpu")
    lookup = build_compressed_edge_lookup(NUM_NODES, edge_attr, edge_index)

    with pytest.raises(ValueError, match="Exactly one"):
        layer(x, edge_attr=edge_attr)
    with pytest.raises(ValueError, match="Exactly one"):
        layer(x, edge_index, edge_attr, lookup=lookup)
    with pytest.raises(ValueError, match="edge_attr"):
        layer(x, edge_index)
    with pytest.raises(ValueError, match="2000 edges"):
        layer(x, edge_attr=edge_attr[1:], lookup=lookup)


def _get_inputs(device: str = "cuda") -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Random graph where the last nodes have no incoming edges."""
    torch.manual_seed(42)
    sources = torch.randint(NUM_NODES, (NUM_EDGES,))
    targets = torch.randint(NUM_NODES - 10, (NUM_EDGES,))
    return (
        torch.randn(NUM_NODES, KWARGS["in_channels"], device=device),
        torch.stack([sources, targets]).to(device),
        torch.randn(NUM_EDGES, KWARGS["edge_dim"], device=device),
    )
