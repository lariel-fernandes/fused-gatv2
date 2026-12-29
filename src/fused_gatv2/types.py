from typing import NamedTuple

import torch


class CompressedEdgeLookup(NamedTuple):
    """
    Data structure that allows nodes to quickly find their incoming edges and their source nodes.

    :param edge_feat:
        Edge features sorted by target node.
        Shape (num_edges, edge_feat_size), floating point dtype.

    :param edge_sources:
        Source node index of each edge, aligned with `edge_feat`.
        Shape (num_edges), integer dtype.

    :param edge_offsets:
        Start and end offsets for scanning each node's incoming edges.
        Shape (num_nodes + 1), integer dtype.

    :param edge_perm:
        Position of each sorted edge in the original edge mappings. Allows reusing the lookup with other
        edge features on the same topology, by sorting them with `edge_feat[edge_perm]`.
        Shape (num_edges), integer dtype.
    """

    edge_feat: torch.Tensor
    edge_sources: torch.Tensor
    edge_offsets: torch.Tensor
    edge_perm: torch.Tensor
