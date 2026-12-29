#include "torch_gatv2.h"

#ifdef WITH_CUDA
#include <c10/cuda/CUDAStream.h>
#endif
#include <torch/torch.h>

#include "../lib/gatv2.h"

// clang-format off
#ifndef GATV2_NUM_HEADS_CASES
#define GATV2_NUM_HEADS_CASES(lambda) \
    case 1: { constexpr int NUM_HEADS = 1; return lambda(); } \
    case 2: { constexpr int NUM_HEADS = 2; return lambda(); }
#endif

#ifndef GATV2_HEAD_DIM_CASES
#define GATV2_HEAD_DIM_CASES(lambda) \
    case 8: { constexpr int HEAD_DIM = 8; return lambda(); } \
    case 16: { constexpr int HEAD_DIM = 16; return lambda(); }
#endif
// clang-format on

#define GATV2_DISPATCH_NUM_HEADS(num_heads, lambda)                            \
    [&]() {                                                                    \
        switch (num_heads) {                                                   \
            GATV2_NUM_HEADS_CASES(lambda)                                      \
            default: TORCH_CHECK(false, "Unsupported num_heads: ", num_heads); \
        }                                                                      \
    }()

#define GATV2_DISPATCH_HEAD_DIM(head_dim, lambda)                            \
    [&]() {                                                                  \
        switch (head_dim) {                                                  \
            GATV2_HEAD_DIM_CASES(lambda)                                     \
            default: TORCH_CHECK(false, "Unsupported head_dim: ", head_dim); \
        }                                                                    \
    }()

/**
 * GATv2 with torch tensor inputs.
 *
 * All contiguous, row-major, of the same floating point type (double, single or half), except for indices (int32).
 * Edge features and source indices must be aligned and sorted by target node, and edge offsets must be
 * aligned with nodes (i.e. forming a compressed edge lookup).
 *
 * @param O  Edge offsets with shape (num_nodes + 1)
 * @param S  Edge source node indices with shape (num_edges)
 * @param E  Edge features with shape (num_edges, edge_dim)
 * @param N  Node features with shape (num_nodes, node_dim)
 * @param WE Edge linear weights with shape (edge_dim, num_heads * head_dim)
 * @param WN Node linear weights with shape (node_dim, num_heads * head_dim)
 * @param A  Attention vectors with shape (num_heads, head_dim)
 * @param lrelu_nslope LeakyReLU negative side slope in the double closed interval [0, 1]
 * @param softmax_ref Fixed reference point of the softmax, subtracted from the attention logits before the exponential
 * @return Updated node features with shape (num_nodes, num_heads * head_dim) and the same floating point type as the inputs.
 */
torch::Tensor torch_gatv2(
    torch::Tensor O,
    torch::Tensor S,
    torch::Tensor E,
    torch::Tensor N,
    torch::Tensor WE,
    torch::Tensor WN,
    torch::Tensor A,
    float lrelu_nslope,
    float softmax_ref
)
{
#ifndef WITH_CUDA
    TORCH_CHECK(false, "CUDA support not available. Please rebuild with CUDA.");
#endif

    // Device checks
    TORCH_CHECK(O.is_cuda(), "O must be a CUDA tensor");
    TORCH_CHECK(S.is_cuda(), "S must be a CUDA tensor");
    TORCH_CHECK(E.is_cuda(), "E must be a CUDA tensor");
    TORCH_CHECK(N.is_cuda(), "N must be a CUDA tensor");
    TORCH_CHECK(WE.is_cuda(), "WE must be a CUDA tensor");
    TORCH_CHECK(WN.is_cuda(), "WN must be a CUDA tensor");
    TORCH_CHECK(A.is_cuda(), "A must be a CUDA tensor");

    // Device consistency
    TORCH_CHECK(S.device() == O.device(), "All tensors must be on the same device");
    TORCH_CHECK(E.device() == O.device(), "All tensors must be on the same device");
    TORCH_CHECK(N.device() == O.device(), "All tensors must be on the same device");
    TORCH_CHECK(WE.device() == O.device(), "All tensors must be on the same device");
    TORCH_CHECK(WN.device() == O.device(), "All tensors must be on the same device");
    TORCH_CHECK(A.device() == O.device(), "All tensors must be on the same device");

    // Contiguity checks
    TORCH_CHECK(O.is_contiguous(), "O must be contiguous");
    TORCH_CHECK(S.is_contiguous(), "S must be contiguous");
    TORCH_CHECK(E.is_contiguous(), "E must be contiguous");
    TORCH_CHECK(N.is_contiguous(), "N must be contiguous");
    TORCH_CHECK(WE.is_contiguous(), "WE must be contiguous");
    TORCH_CHECK(WN.is_contiguous(), "WN must be contiguous");
    TORCH_CHECK(A.is_contiguous(), "A must be contiguous");

    // Dtype checks
    TORCH_CHECK(O.scalar_type() == torch::kInt32, "O (edge offsets) must be int32");
    TORCH_CHECK(S.scalar_type() == torch::kInt32, "S (edge sources) must be int32");
    TORCH_CHECK(
        N.scalar_type() == torch::kF16 || N.scalar_type() == torch::kF32 || N.scalar_type() == torch::kF64, "N must be f16, f32 or f64"
    );
    TORCH_CHECK(E.scalar_type() == N.scalar_type(), "E and N must have the same dtype");
    TORCH_CHECK(WE.scalar_type() == N.scalar_type(), "WE and N must have the same dtype");
    TORCH_CHECK(WN.scalar_type() == N.scalar_type(), "WN and N must have the same dtype");
    TORCH_CHECK(A.scalar_type() == N.scalar_type(), "A and N must have the same dtype");

    // Rank checks
    TORCH_CHECK(O.dim() == 1, "O must be 1D with shape");
    TORCH_CHECK(S.dim() == 1, "S must be 1D with shape");
    TORCH_CHECK(E.dim() == 2, "E must be 2D with shape");
    TORCH_CHECK(N.dim() == 2, "N must be 2D with shape");
    TORCH_CHECK(WE.dim() == 2, "WE must be 2D with shape");
    TORCH_CHECK(WN.dim() == 2, "WN must be 2D with shape");
    TORCH_CHECK(A.dim() == 2, "A must be 2D with shape");

    // Extract dimensions from tensor shapes
    const int num_nodes = N.size(0);
    const int node_dim = N.size(1);
    const int num_edges = E.size(0);
    const int edge_dim = E.size(1);
    const int num_heads = A.size(0);
    const int head_dim = A.size(1);

    // Shape consistency checks
    // clang-format off
    TORCH_CHECK(O.size(0) == num_nodes + 1, "O must have shape (num_nodes + 1), got ", O.size(0), " expected ", num_nodes + 1);
    TORCH_CHECK(S.size(0) == num_edges, "S must have shape (num_edges), got ", S.size(0), " expected ", num_edges);
    TORCH_CHECK(
        WE.size(0) == edge_dim && WE.size(1) == num_heads * head_dim,
        std::format(
            "WE must have shape (edge_dim, num_heads * head_dim), got ({}, {}), expected ({}, {})",
            WE.size(0), WE.size(1), edge_dim, num_heads * head_dim
        )
    );
    TORCH_CHECK(
        WN.size(0) == node_dim && WE.size(1) == num_heads * head_dim,
        std::format(
            "WN must have shape (node_dim, num_heads * head_dim), got ({}, {}), expected ({}, {})",
            WN.size(0), WN.size(1), node_dim, num_heads * head_dim
        )
    );
    // clang-format on

    // Other hyper-param validations
    TORCH_CHECK(lrelu_nslope >= 0.0f && lrelu_nslope <= 1.0f, "lrelu_nslope must be in [0, 1], got ", lrelu_nslope);

    // Run on the current stream of PyTorch and allocate from its memory pool. This makes it safe to release the workspace
    // tensors before the kernel finishes, as their memory can only be reused by operations queued later on that stream.
    const int device_id = N.device().index();
    const cudaStream_t stream = c10::cuda::getCurrentCUDAStream(device_id);
    const auto options = torch::TensorOptions().dtype(N.dtype()).device(N.device());
    torch::Tensor TE = torch::empty({num_edges, num_heads * head_dim}, options); // Workspace for the transformed edge features
    torch::Tensor TN = torch::empty({num_nodes, num_heads * head_dim}, options); // Workspace for the transformed node features
    torch::Tensor H = torch::empty({num_nodes, num_heads * head_dim}, options);  // Output node features

    return AT_DISPATCH_FLOATING_TYPES_AND_HALF(N.scalar_type(), "gatv2", [&] {
        const int* O_ptr = O.data_ptr<int>();
        const int* S_ptr = S.data_ptr<int>();
        const scalar_t* E_ptr = E.data_ptr<scalar_t>();
        const scalar_t* N_ptr = N.data_ptr<scalar_t>();
        const scalar_t* WE_ptr = WE.data_ptr<scalar_t>();
        const scalar_t* WN_ptr = WN.data_ptr<scalar_t>();
        const scalar_t* A_ptr = A.data_ptr<scalar_t>();

        return GATV2_DISPATCH_NUM_HEADS(num_heads, [&] {
            return GATV2_DISPATCH_HEAD_DIM(head_dim, [&] {
                // Extra parentheses, so that the template commas don't split the macro arguments
                (gatv2<scalar_t, NUM_HEADS, HEAD_DIM>(
                    O_ptr,
                    S_ptr,
                    E_ptr,
                    N_ptr,
                    WE_ptr,
                    WN_ptr,
                    A_ptr,
                    TE.data_ptr<scalar_t>(),
                    TN.data_ptr<scalar_t>(),
                    H.data_ptr<scalar_t>(),
                    lrelu_nslope,
                    softmax_ref,
                    num_nodes,
                    num_edges,
                    node_dim,
                    edge_dim,
                    device_id,
                    stream
                ));
                return H;
            });
        });
    });
}
