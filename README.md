# Fused GATv2

Fused CUDA kernel for the GNN architecture described in ["How Attentive are Graph Attention Networks?"](https://arxiv.org/abs/2105.14491).

Packaged as a replacement for [torch_geometric.nn.conv.GATv2Conv](https://pytorch-geometric.readthedocs.io/en/latest/generated/torch_geometric.nn.conv.GATv2Conv.html?highlight=gatv2#torch_geometric.nn.conv.GATv2Conv) (forward pass only; see list of limitations in the docstring of [fused_gatv2.torch:GATv2Conv](./src/fused_gatv2/torch.py)).

## Installation
Installation with [UV](https://docs.astral.sh/uv/):
```bash
uv add git+https://github.com/lariel-fernandes/fused-gatv2.git
```

### Matching the PyTorch Version
The CUDA extension must be built against the same PyTorch version it runs with. Since UV builds packages in an isolated
environment, it may pick a newer version there than the one in your project, causing import or runtime errors.
To prevent that, add this to your project before installing:
```toml
# pyproject.toml
[tool.uv.extra-build-dependencies]
fused-gatv2 = [{ requirement = "torch", match-runtime = true }]
```
The CUDA toolkit in your machine must also have the same major version as the CUDA build of PyTorch (e.g. toolkit 13.x for `torch==2.12.0+cu130`).
You can check the latter with `python -c "import torch; print(torch.version.cuda)"`.

### Build Customization
The environment variables for build customization can be found in the [setup.py](setup.py) file, along with their default values and descriptions.

For setting environment variables consistently across installations we recommend using UV's [`extra-build-variables`](https://docs.astral.sh/uv/reference/settings/#extra-build-variables):
```bash
# pyproject.toml
[tool.uv]
extra-build-variables = { fused-gatv2 = { FUSED_GATV2_HEAD_DIMS = "42,19,512" } }
# Example: Build fused-gatv2 to accept attention heads of dimension 42, 19 or 512 
```

## Performance

The module [fused_gatv2.eval](./src/fused_gatv2/eval) can be used to assess execution time and accuracy for different graph shapes.

Results are written to [`./data`](./data) along with provenance details. 

### Execution Time

Forward pass time per graph size compared to PyG's `GATv2Conv`, using an NVIDIA GeForce RTX 2060 (6 GB).
Graphs have 40 incoming edges per node, with 128-dimensional `float32` node and edge features, and the layer has 8 attention heads of dimension 64.

<a href="./data/pyg_comparison/2026-12-29T03:05:25"><img src="./data/pyg_comparison/2026-12-29T03:05:25/timings_plot.png" alt="Execution time per graph size" width="640"></a>

| Nodes  | Edges   | PyG `GATv2Conv` | Fused GATv2    | Fused GATv2, including edge lookup |
|--------|---------|-----------------|----------------|------------------------------------|
| 1,000  | 40,000  | 9.1 ms          | 2.2 ms (4.0x)  | 2.7 ms (3.4x)                      |
| 3,000  | 120,000 | 24.5 ms         | 6.3 ms (3.9x)  | 7.1 ms (3.5x)                      |
| 10,000 | 400,000 | 81.0 ms         | 21.8 ms (3.7x) | 23.2 ms (3.5x)                     |
| 20,000 | 800,000 | Out of memory   | 42.9 ms        | 47.1 ms                            |

> [!NOTE]
> - Times are the mean of 10 runs, after 2 warm-up runs. The speedup relative to PyG is in parentheses.
> - Fused GATv2 uses a compressed edge lookup that needs to be rebuilt for every new graph topology:
>   the last column (green plot) offers more realistic times that include this overhead (e.g. for when every pass may use a different topology)

### Accuracy

Absolute difference between the outputs of Fused GATv2 and PyG's `GATv2Conv` with the same weights, on the same graphs.
The maximum difference is below 10<sup>-6</sup> for all graph sizes where PyG fits in memory.

<a href="./data/pyg_comparison/2026-12-29T03:05:25"><img src="./data/pyg_comparison/2026-12-29T03:05:25/accuracy_plot.png" alt="Output difference from PyG per graph size" width="640"></a>
