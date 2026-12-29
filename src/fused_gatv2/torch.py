import math

import torch
from torch import nn

from ._impl import torch_gatv2
from .types import CompressedEdgeLookup
from .utils import build_compressed_edge_lookup


class GATv2Conv(nn.Module):
    """Replacement for `torch_geometric.nn.GATv2Conv` that runs on a fused CUDA kernel (forward pass only).

    Parameters have the same names, shapes and defaults as in PyG, so state dicts can be loaded from one to the other.

    Limitations compared to PyG, which raise `NotImplementedError`:
        - No backward pass.
        - No bipartite graphs: `in_channels` must be a single integer.
        - No separate weights for source and target nodes: `share_weights=True` is required (not the default).
        - No automatic self loops: `add_self_loops=False` is required (not the default).
        - No graphs without edge features: `edge_dim` is required (not the default).
        - No residual connection: `residual` must be `False`.
        - No dropout in training mode: `dropout` must be zero, or the layer must be in evaluation mode.

    Limitations of the kernel, which raise `RuntimeError` on the forward pass:
        - The package must have been built with CUDA support, and for the given `heads` and `out_channels`
          (see the build customization section of the README). Only even values of `out_channels` can be built.
        - Inputs and parameters must all be on the same CUDA device.
        - Inputs and parameters must all have the same dtype: float16, float32 or float64.
        - `negative_slope` must be between 0 and 1.

    Returning the attention weights is also not supported, so `forward` doesn't take `return_attention_weights`.

    :param in_channels: Size of the node features.
    :param out_channels: Output size of each attention head.
    :param heads: Number of attention heads.
    :param concat: Whether to concatenate the outputs of the attention heads, instead of averaging them.
    :param negative_slope: Negative slope of the LeakyReLU.
    :param dropout: Dropout of the attention coefficients. Not supported in training mode, unless it's zero.
    :param add_self_loops: Not supported, must be `False`.
    :param edge_dim: Size of the edge features.
    :param bias: Whether to use a bias in the node transformation and in the output.
    :param share_weights: Whether to transform source and target nodes with the same weights. Must be `True`.
    :param residual: Not supported, must be `False`.
    :param softmax_ref: Fixed reference point of the softmax, subtracted from the attention logits before the exponential.
        It doesn't affect the result, except for avoiding overflow or underflow when it's close to the largest logits.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        heads: int = 1,
        concat: bool = True,
        negative_slope: float = 0.2,
        dropout: float = 0.0,
        add_self_loops: bool = True,
        edge_dim: int | None = None,
        *,
        bias: bool = True,
        share_weights: bool = False,
        residual: bool = False,
        softmax_ref: float = 0.0,
    ) -> None:
        super().__init__()

        for is_unsupported, message in (
            (not isinstance(in_channels, int), "bipartite graphs are not supported, `in_channels` must be an integer"),
            (add_self_loops, "`add_self_loops=True` is not supported"),
            (edge_dim is None, "graphs without edge features are not supported, `edge_dim` is required"),
            (not share_weights, "`share_weights=False` is not supported"),
            (residual, "`residual=True` is not supported"),
        ):
            if is_unsupported:
                raise NotImplementedError(message)

        self.in_channels = in_channels
        self.out_channels = out_channels
        self.heads = heads
        self.concat = concat
        self.negative_slope = negative_slope
        self.dropout = dropout
        self.edge_dim = edge_dim
        self.softmax_ref = softmax_ref

        self.lin_l = nn.Linear(in_channels, heads * out_channels, bias=bias)
        self.lin_r = self.lin_l  # Shared weights, under the same names as in PyG
        self.lin_edge = nn.Linear(edge_dim, heads * out_channels, bias=False)
        self.att = nn.Parameter(torch.empty(1, heads, out_channels))
        self.bias = nn.Parameter(torch.empty(out_channels * (heads if concat else 1))) if bias else None

        self.reset_parameters()

    def reset_parameters(self) -> None:
        """Initialize the parameters with the same distributions as PyG."""
        self.lin_l.reset_parameters()
        for weight in (self.lin_l.weight, self.lin_edge.weight, self.att):
            bound = math.sqrt(6 / (weight.size(-2) + weight.size(-1)))
            nn.init.uniform_(weight, -bound, bound)
        if self.bias is not None:
            nn.init.zeros_(self.bias)

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor | None = None,
        edge_attr: torch.Tensor | None = None,
        *,
        lookup: CompressedEdgeLookup | None = None,
    ) -> torch.Tensor:
        """Update the node features.

        The graph is given either by `edge_index` or by `lookup`. With `edge_index`, a lookup is built on every call. To
        avoid that when the same topology is used many times, call `fused_gatv2.utils.build_compressed_edge_lookup` once
        and pass the result as `lookup`.

        :param x: Node features with shape (num_nodes, in_channels).
        :param edge_index: Edge mappings (source to target) with shape (2, num_edges), integer dtype.
        :param edge_attr: Edge features with shape (num_edges, edge_dim), in the order of the edge mappings.
            Can be omitted if using a `lookup`, in which case the edge features it was built with are used.
        :param lookup: Pre-built edge lookup for the same topology.
            Its number of nodes must match `x`, and its number of edges must match `edge_attr`, if given.
        :raises ValueError: If not given exactly one of `edge_index` and `lookup`, if `edge_attr` is missing when using
            `edge_index`, or if `edge_attr` and `lookup` have different numbers of edges.
        :return: Node features with shape (num_nodes, heads * out_channels), or (num_nodes, out_channels) if not `concat`.
        """
        if self.training and self.dropout > 0:
            raise NotImplementedError("dropout is not supported in training mode")

        lookup = _resolve_lookup(len(x), edge_index, edge_attr, lookup)
        node_weight = self.lin_l.weight.t()

        if self.lin_l.bias is not None:
            # The kernel has no bias for the node transformation, so express it as the weights of a constant feature
            x = torch.cat([x, x.new_ones(len(x), 1)], dim=1)
            node_weight = torch.cat([node_weight, self.lin_l.bias[None]])

        out = _GATv2Function.apply(
            lookup.edge_offsets,
            lookup.edge_sources,
            lookup.edge_feat.contiguous(),
            x.contiguous(),
            self.lin_edge.weight.t().contiguous(),
            node_weight.contiguous(),
            self.att[0],
            self.negative_slope,
            self.softmax_ref,
        )

        if not self.concat:
            out = out.view(-1, self.heads, self.out_channels).mean(dim=1)
        if self.bias is not None:
            out = out + self.bias
        return out

    def extra_repr(self) -> str:
        return f"{self.in_channels}, {self.out_channels}, heads={self.heads}"


class _GATv2Function(torch.autograd.Function):
    """Prevents gradients from being silently ignored, since the kernel is not tracked by autograd."""

    @staticmethod
    def forward(ctx, edge_offsets: torch.Tensor, *args) -> torch.Tensor:
        out = torch_gatv2(edge_offsets, *args)
        # The kernel divides by zero for nodes without incoming edges, whereas PyG returns zero
        return out.masked_fill_((edge_offsets.diff() == 0)[:, None], 0)

    @staticmethod
    def backward(ctx, *grad_outputs):
        raise NotImplementedError("The backward pass of GATv2Conv is not implemented")


def _resolve_lookup(
    num_nodes: int,
    edge_index: torch.Tensor | None,
    edge_attr: torch.Tensor | None,
    lookup: CompressedEdgeLookup | None,
) -> CompressedEdgeLookup:
    if (edge_index is None) == (lookup is None):
        raise ValueError("Exactly one of `edge_index` and `lookup` is required")

    if lookup is None:
        if edge_attr is None:
            raise ValueError("`edge_attr` is required when not using a `lookup`")
        # The kernel only takes 32-bit indices
        return build_compressed_edge_lookup(num_nodes, edge_attr, edge_index.int())

    if edge_attr is not None:
        if len(edge_attr) != len(lookup.edge_perm):
            raise ValueError(f"Expected features for {len(lookup.edge_perm)} edges, got {len(edge_attr)}")
        lookup = lookup._replace(edge_feat=edge_attr[lookup.edge_perm])

    return lookup._replace(edge_sources=lookup.edge_sources.int(), edge_offsets=lookup.edge_offsets.int())
