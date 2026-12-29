import torch

from .types import CompressedEdgeLookup


def build_compressed_edge_lookup(
    num_nodes: int,
    edge_feat: torch.Tensor,
    edge_mapping: torch.Tensor,
) -> CompressedEdgeLookup:
    """Build compressed edge lookup.

    :param num_nodes: Total number of nodes in the graph.
    :param edge_mapping: Edge mappings (source to target) with shape (2, num_edges), integer dtype.
    :param edge_feat: Edge features with shape (num_edges, edge_feat_size) of a floating point dtype.
    """
    # Sort edges by target node
    perm = torch.argsort(edge_mapping[1], stable=True)
    sorted_edges = edge_mapping.t()[perm]

    # Compute edge scanning offsets
    edge_offsets = torch.zeros(num_nodes + 1, dtype=edge_mapping.dtype, device=edge_mapping.device)
    edge_counts = torch.bincount(sorted_edges[:, 1], minlength=num_nodes)
    edge_offsets[1:] = torch.cumsum(edge_counts, dim=0)

    return CompressedEdgeLookup(
        edge_feat=edge_feat[perm].contiguous(),
        edge_sources=sorted_edges[:, 0].contiguous(),
        edge_offsets=edge_offsets,
        edge_perm=perm,
    )
