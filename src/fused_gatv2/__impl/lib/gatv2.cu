/**
 *  GATv2 implementation with CUTLASS/CUTE
 *
 *  Naming conventions:
 *    - Tensors are capital letters (e.g. X).
 *    - Suffixes h, g, s and m indicate host, global (device), shared and register memory, respectively (e.g.: Xg).
 *    - Prefixes b and t indicate block tile and thread tile, respectively (e.g.: tXr).
 */

#include "gatv2.h"

#include "cutlass/gemm/device/gemm.h"
#include <cstdio>
#include <cuda_runtime.h>
#include <cute/tensor.hpp>
#include <stdexcept>
#include <string>

#include "./utils.h"

// clang-format off
#define DISPATCH_CUDA_ARCH(cuda_arch, lambda)                                    \
    [&]() {                                                                      \
        if      (cuda_arch >= 900) { constexpr int kCudaArch = 900; lambda(); }  \
        else if (cuda_arch >= 800) { constexpr int kCudaArch = 800; lambda(); }  \
        else                       { constexpr int kCudaArch = 700; lambda(); }  \
    }()

// Host function to get cuda architecture of specified device ID
int get_device_cuda_arch(int device_id)
{
    cudaDeviceProp prop;
    cudaGetDeviceProperties(&prop, device_id);
    return prop.major * 100 + prop.minor * 10;
}

// Device function to get the cuda architecture of the current device code
constexpr int __device__ get_cuda_arch()
{
#if defined(__CUDA_ARCH__)
    return __CUDA_ARCH__;
#else
    return 700;
#endif
}

template <int cuda_arch>
constexpr int get_block_size()
{
    return 64;
}

template <typename DType, int CudaArch, int BitWidth>
constexpr auto __device__ get_copy_atom()
{
    using namespace cute;
    if constexpr (CudaArch >= 800) return Copy_Atom<SM80_CP_ASYNC_CACHEALWAYS<uint_bit_t<BitWidth>>, DType>{};
    return Copy_Atom<UniversalCopy<uint_bit_t<BitWidth>>, DType>{};
}

template <typename DType, int CudaArch, int BlockSize>
auto __device__ get_tiled_copy()
{
    using namespace cute;
    constexpr int BitWidth = 128;
    constexpr int CopyWidth = BitWidth / 8 / sizeof(DType);
    constexpr auto CopyAtom = get_copy_atom<DType, CudaArch, BitWidth>();
    auto value_layout = make_layout(make_shape(Int<CopyWidth>{}));
    auto thread_layout = make_layout(make_shape(Int<BlockSize/CopyWidth>{}, Int<CopyWidth>{}));
    return make_tiled_copy(CopyAtom, thread_layout, value_layout);
}

template <typename DType, int BlockSize, int NumHeads, int HeadDim>
__global__ void gatv2_kernel(
    const DType* Ng_ptr, // Transformed node features           // ((HeadDim, NumHeads), num_nodes):((1, HeadDim), HeadDim*NumHeads)
    const DType* Eg_ptr, // Transformed edge features           // ((HeadDim, NumHeads), num_edges):((1, HeadDim), HeadDim*NumHeads)
    const DType* Ag_ptr, // Attention vector                    // (HeadDim, NumHeads):(1, HeadDim)
    DType* Hg_ptr,       // Output node features (hidden state) // ((HeadDim, NumHeads), num_nodes):((1, HeadDim), HeadDim*NumHeads)
    const int* Og_ptr,   // Offsets for scanning incoming edges // (num_nodes + 1):(1)
    const int* Sg_ptr,   // Source node IDs for every edge      // (num_edges):(1)
    float lrelu_nslope,  // LeakyReLU negative slope
    float softmax_ref    // Fixed softmax reference point
)
{
    /** Concepts:
     *    AHH (Aligned Half Heads):
     *      Summary:
     *        Index only the first half of each attention head and guarantee that each thread only receives indices that respect
     *        the formula `n * HeadDim + k`, where `n` is a positive integer and `k` is `ThreadId % (HeadDim/2)`.
     *      Example with HeadDim=4 and NumHeads=4:
     *        Feature vector: | 0, 1, 2, 3, | 4, 5, 6, 7 | A, B, C, D | E, F, G, H |
     *        Half heads:     | 0, 1        | 4, 5       | A, B       | E, F       |
     *        Thread 0 (k=0): | 0           | 4          |            |            |
     *        Thread 1 (k=1): |    1        |    5       |            |            |
     *        Thread 2 (k=0): |             |            | A          | E          |
     *        Thread 3 (k=1): |             |            |    B       |    F       |
     *      Use case:
     *        When summing all elements within each attention head we start with a stride of `HeadDim/2` and use `k`
     *        to decide which threads should partitipate and when/where they should store their partial sums.
     *
     *    OHPT (One Head per Thread):
     *      Summary:
     *        Guarantee that each thread only receives indices that respect the formula `h * HeadDim + c`,
     *        where `c` is any integer in the interval `[0,HeadDim)` and `h` is `ThreadId / (BlockSize / NumHeads)`.
     *      Example with HeadDim=4 and NumHeads=2:
     *        Feature vector: | 0, 1, 2, 3, | 4, 5, 6, 7 |
     *        Thread 0 (h=0): | 0, 1        |            |
     *        Thread 1 (h=0): |       2, 3  |            |
     *        Thread 2 (h=1): |             | 4, 5       |
     *        Thread 3 (h=1): |             |       6, 7 |
     *      Use case:
     *        When multiplying each attention head by its coefficient,
     *        we use `h` to decide which coefficient the thread should use.
     */
    using namespace cute;

    // Static assertions
    CUTE_STATIC_ASSERT(HeadDim % 2 == 0, "HeadDim must be even");

    // Template constants
    constexpr int CudaArch = get_cuda_arch();
    constexpr int HalfHead = HeadDim / 2;
    constexpr int ThreadsPerHead = BlockSize / NumHeads;

    // Per-block constants
    const int thread_id = threadIdx.x;
    const int tgt_node_id = blockIdx.x;
    const int edge_start = Og_ptr[tgt_node_id];
    const int edge_end = Og_ptr[tgt_node_id + 1];
    const int k = thread_id % HalfHead;       // `k` param for the AHH concept
    const int h = thread_id / ThreadsPerHead; // `h` param for the OHPT concept

    // Define layouts
    auto feat_layout = make_layout(make_shape(Int<HeadDim>{}, Int<NumHeads>{}));
    auto heads_layout = make_layout(make_shape(Int<NumHeads>{}));
    auto ahh_layout  = make_layout(make_shape(Int<HalfHead>{}, Int<NumHeads>{}), make_stride(Int<1>{}, Int<HeadDim>{}));

    // Define identity tensors for validating layout boundaries
    auto feat_identity = make_identity_tensor(shape(feat_layout));

    // Define tilers for distributing throughput across threads when copying between global and shared mem
    auto copy_tiler = get_tiled_copy<DType, CudaArch, BlockSize>();
    auto thr_copy_tiler = copy_tiler.get_slice(thread_id);

    // Define tilers for distributing computation across threads when operating on registers
    auto comp_tiler = make_layout(make_shape(Int<HeadDim>{}, Int<BlockSize / HeadDim>{}));
    auto ahh_comp_tiler = make_layout(make_shape(Int<HalfHead>{}, Int<BlockSize / HalfHead>{}));
    auto ohpt_comp_tiler = make_layout(make_shape(Int<BlockSize / NumHeads>{}, Int<NumHeads>{}), make_stride(Int<1>{}, Int<BlockSize / NumHeads>{}));

    // Define predicates to avoid overrunning when performing copy and computation
    auto feat_pred = lazy::transform(feat_identity, [&](auto coord) { return elem_less(coord, shape(feat_identity)); });
    auto copy_pred = thr_copy_tiler.partition_S(feat_pred);
    auto comp_pred = local_partition(feat_pred, comp_tiler, thread_id);
    auto ohpt_comp_pred = local_partition(feat_pred, ohpt_comp_tiler, thread_id);

    // TODO: consider rounding smem alloc up to the next 128 bits multiple

    // Define generic reusable feature tensors to be used as accumulators and copy staging
    __shared__ DType bFs_ptr[size(feat_layout)];
    auto bFs = make_tensor(make_smem_ptr(bFs_ptr), feat_layout);   // Feature data owned by this block in shared mem
    auto tFs = local_partition(bFs, comp_tiler, thread_id);        // Feature data owned by this thread in shared mem
    auto tFr = make_fragment_like(tFs);                            // Feature data owned by this thread in registers
    auto tFs_ohpt = local_partition(bFs, ohpt_comp_tiler, thread_id);
    auto tFs_ahh = local_partition(make_tensor(bFs.data(), ahh_layout), ahh_comp_tiler, thread_id);

    // Define tensor for the softmax denominators
    __shared__ DType bNs_ptr[size(heads_layout)];
    auto bSDs = make_tensor(make_smem_ptr(bNs_ptr), heads_layout);
    fill(bSDs, DType(0));

    // Define tensor for the exponential logits
    __shared__ DType bLs_ptr[size(heads_layout)];
    auto bELs = make_tensor(make_smem_ptr(bLs_ptr), heads_layout);

    // Define tensors for the output node features
    // (offset the pointer to the selected node so the static layout remains unaware of runtime node counts)
    auto bHg = make_tensor(Hg_ptr + size(feat_layout) * tgt_node_id, feat_layout);
    auto tHr_ohpt = make_fragment_like(tFs_ohpt);
    fill(tHr_ohpt, DType(0));

    // Define tensor for the source node features, with the same layout as the output they are accumulated into
    auto tZr_ohpt = make_fragment_like(tFs_ohpt);

    // Define tensors for the target node features
    // (offset the pointer to the selected node so the static layout remains unaware of runtime node counts)
    auto bNg = make_tensor(Ng_ptr + size(feat_layout) * tgt_node_id, feat_layout);
    auto tNr = make_fragment_like(tFr);

    // Define tensors for the attention weights
    auto bAg = make_tensor(Ag_ptr, feat_layout);
    auto tAr = make_fragment_like(tFr);

    // Copy target node features from global to shared mem, then to registers
    copy_if(copy_tiler, copy_pred, thr_copy_tiler.partition_S(bNg), thr_copy_tiler.partition_D(bFs));
    cp_async_fence(); cp_async_wait<0>(); __syncthreads(); // Sync on shared mem writes
    copy_if(comp_pred, tFs, tNr);
    __syncthreads(); // Sync on shared mem reads

    // Copy attention weights from global to shared mem, then to registers
    copy_if(copy_tiler, copy_pred, thr_copy_tiler.partition_S(bAg), thr_copy_tiler.partition_D(bFs));
    cp_async_fence(); cp_async_wait<0>(); __syncthreads(); // Sync on shared mem writes
    copy_if(comp_pred, tFs, tAr);
    __syncthreads(); // Sync on shared mem reads

    // TODO: handle edge case of nodes without any incoming edges

    auto ahh_head_ids = make_fragment_like(tFs_ahh);
    for (int i=0; i<size(tFs_ahh); ++i) {
        const int offset = &tFs_ahh(i) - bFs_ptr;
        ahh_head_ids[i] = offset / HeadDim;
    }

    // Iterate edges going into the target node.
    for (int edge_id = edge_start; edge_id < edge_end; ++edge_id) {
        // Define tensors for the edge features
        // (offset the pointer to the selected edge so the static layout remains unaware of runtime edge counts)
        auto bEg = make_tensor(Eg_ptr + size(feat_layout) * edge_id, feat_layout);

        // Copy edge features to shared mem, then to registers
        copy_if(copy_tiler, copy_pred, thr_copy_tiler.partition_S(bEg), thr_copy_tiler.partition_D(bFs));
        cp_async_fence(); cp_async_wait<0>(); __syncthreads(); // Sync on shared mem writes
        copy_if(comp_pred, tFs, tFr);
        __syncthreads(); // Sync on shared mem reads

        // Sum target node features
        axpby(DType(1), tNr, DType(1), tFr, comp_pred);

        // Define tensors for the source node features
        // (offset the pointer to the selected node so the static layout remains unaware of runtime node counts)
        const int src_node_id = Sg_ptr[edge_id];
        auto bZg = make_tensor(Ng_ptr + size(feat_layout) * src_node_id, feat_layout);

        // Copy source node features to shared mem, then to registers
        copy_if(copy_tiler, copy_pred, thr_copy_tiler.partition_S(bZg), thr_copy_tiler.partition_D(bFs));
        cp_async_fence(); cp_async_wait<0>(); __syncthreads(); // Sync on shared mem writes

        // Keep source node features in registers, since the shared buffer is overwritten when computing the logits
        copy_if(ohpt_comp_pred, tFs_ohpt, tZr_ohpt);

        // Sum source node features
        axpby(DType(1), tFs, DType(1), tFr, comp_pred);
        __syncthreads(); // Sync on shared mem reads

        // LeakyReLU and element-wise multiplication by A
        for (int i=0; i<size(tFr); ++i)
            if (comp_pred(i))
                tFr(i) = tAr(i) * tFr(i) * (tFr(i) >= 0 ? DType(1) : DType(lrelu_nslope));

        // Copy to shared memory for reduction
        copy_if(comp_pred, tFr, tFs);
        __syncthreads(); // Sync on shared mem writes

        // Compute (NumHeads) logits by summing every (HeadDim) elements.
        // When indexing an element we subtract the base pointer from the element pointer to get its
        // offset within the shared memory buffer, then sum the stride to get its neighbor offset.
        for (int stride = HalfHead; stride>0; stride>>=1) {
            if (k < stride)
                for (int i=0; i<size(tFs_ahh); ++i) {
                    const int left_offset = &tFs_ahh(i) - bFs_ptr;
                    const int right_offset = left_offset + stride;
                    if (right_offset < size(bFs)) bFs(left_offset) += bFs(right_offset);
                }
            __syncthreads(); // Sync on shared mem writes
        }
        if (k == 0)
            for (int i=0; i<size(tFs_ahh); ++i) {
                const int offset = &tFs_ahh(i) - bFs_ptr;
                if (offset < size(bFs)) {
                    const DType exp_logit = exp(bFs(offset) - softmax_ref);
                    if (exp_logit == 0) printf("WARNING: Exponential logit is zero (consider reducing the softmax ref point)\n");
                    if (isinf(exp_logit)) printf("WARNING: Exponential logit is inf (consider increasing the softmax ref point)\n");

                    const int head = ahh_head_ids[i];
                    bELs(head) = exp_logit;
                    bSDs(head) += exp_logit;
                }
            }
        __syncthreads(); // Sync on shared mem writes

        // Multiply source node features by exponential logit and accumulate
        const DType exp_logit = h < NumHeads ? bELs(h) : DType(0);
        axpby(exp_logit, tZr_ohpt, DType(1), tHr_ohpt, ohpt_comp_pred);
        __syncthreads(); // Sync on shared mem reads
    }

    // Apply the softmax normalization factor 1/sum(exp_logits)
    const DType sm_factor = h < NumHeads ? DType(1.0f) / bSDs(h) : DType(0);
    axpby(sm_factor, tHr_ohpt, DType(0), tHr_ohpt, ohpt_comp_pred);

    // Copy output node features from registers to shared mem, then to global mem
    if (h < NumHeads) copy_if(ohpt_comp_pred, tHr_ohpt, tFs_ohpt);
    __syncthreads(); // Sync on shared mem writes
    copy_if(copy_tiler, copy_pred, thr_copy_tiler.partition_S(bFs), thr_copy_tiler.partition_D(bHg));
}

// Launch GATv2 asynchronously on the given stream. All memory is managed by the caller.
template <typename DType, int NumHeads, int HeadDim>
void gatv2(
    // All 2D inputs are column-major
    const int* Og_ptr,     // (num_nodes + 1)
    const int* Sg_ptr,     // (num_edges)
    const DType* Eg_ptr,   // (EdgeDim, num_edges)
    const DType* Ng_ptr,   // (NodeDim, num_nodes)
    const DType* WEg_ptr,  // (NumHeads * HeadDim, EdgeDim)
    const DType* WNg_ptr,  // (NumHeads * HeadDim, NodeDim)
    const DType* Ag_ptr,   // (HeadDim, NumHeads)
    DType* TEg_ptr,        // (NumHeads * HeadDim, num_edges) // Workspace for the transformed edge features
    DType* TNg_ptr,        // (NumHeads * HeadDim, num_nodes) // Workspace for the transformed node features
    DType* Hg_ptr,         // (NumHeads * HeadDim, num_nodes) // Output node hidden state
    float lrelu_nslope,
    float softmax_ref,
    int num_nodes,
    int num_edges,
    int node_dim,
    int edge_dim,
    int device_id,
    cudaStream_t stream
)
{
    cudaError_t cudaStatus = cudaSuccess;
    cutlass::Status cutlassStatus = cutlass::Status::kSuccess;
    const int cuda_arch = get_device_cuda_arch(device_id);

    // Since all matrices are column-major the leading dimension is the number of rows
    int ldE = edge_dim;
    int ldN = node_dim;
    int ldWE = NumHeads * HeadDim;
    int ldWN = NumHeads * HeadDim;
    int ldTE = NumHeads * HeadDim;
    int ldTN = NumHeads * HeadDim;

    // TODO: consider doing the feature transformations within the fused kernel

    // Define gemm NN (both matrices non-transposed)
    using GemmNN_t = cutlass::gemm::device::Gemm<
        DType, cutlass::layout::ColumnMajor,
        DType, cutlass::layout::ColumnMajor,
        DType, cutlass::layout::ColumnMajor
    >;
    GemmNN_t gemm_nn;

    CUDA_CHECK_STATUS(&cudaStatus, end, cudaSetDevice(device_id));

    // Calculate TE = WE @ E
    CUTLASS_CHECK_STATUS(&cutlassStatus, end, gemm_nn(typename GemmNN_t::Arguments(
        {NumHeads * HeadDim, num_edges, edge_dim}, // M, N, K
        {WEg_ptr, ldWE},
        {Eg_ptr, ldE},
        {TEg_ptr, ldTE},
        {TEg_ptr, ldTE},
        {1, 0}
    ), nullptr, stream));

    // Calculate TN = WN @ N
    CUTLASS_CHECK_STATUS(&cutlassStatus, end, gemm_nn(typename GemmNN_t::Arguments(
        {NumHeads * HeadDim, num_nodes, node_dim}, // M, N, K
        {WNg_ptr, ldWN},
        {Ng_ptr, ldN},
        {TNg_ptr, ldTN},
        {TNg_ptr, ldTN},
        {1, 0}
    ), nullptr, stream));

    DISPATCH_CUDA_ARCH(cuda_arch, [&] {
        constexpr int block_size = get_block_size<kCudaArch>();
        (gatv2_kernel<DType, block_size, NumHeads, HeadDim><<<num_nodes, block_size, 0, stream>>>(TNg_ptr, TEg_ptr, Ag_ptr, Hg_ptr, Og_ptr, Sg_ptr, lrelu_nslope, softmax_ref));
    });
    CUDA_CHECK_LAST_STATUS(&cudaStatus, end);
#ifdef STANDALONE_BUILD
    CUDA_CHECK_STATUS(&cudaStatus, end, cudaDeviceSynchronize());
#endif

end:
    // The status macros have already printed the location of the error
    if (cudaStatus != cudaSuccess)
        throw std::runtime_error(std::string("CUDA error in gatv2: ") + cudaGetErrorString(cudaStatus));
    if (cutlassStatus != cutlass::Status::kSuccess)
        throw std::runtime_error(std::string("CUTLASS error in gatv2: ") + cutlass::cutlassGetStatusString(cutlassStatus));
}

int main() {
    using T = float;
    constexpr int node_dim = 8;
    constexpr int edge_dim = 8;
    constexpr int num_heads = 2;
    constexpr int head_dim = 8;
    constexpr int num_nodes = 4;
    constexpr int num_edges = 3;

    const auto Og_ptr = get_like_vector_g(new int[num_nodes + 1]{0, 3, 3, 3, 3}, num_nodes + 1);
    const auto Sg_ptr = get_like_vector_g(new int[num_edges]{1, 2, 3}, num_edges);
    T* Eg_ptr = get_index_filled_matrix_n_g_col<T>(edge_dim, num_edges);
    T* Ng_ptr = get_index_filled_matrix_n_g_col<T>(node_dim, num_nodes);
    T* WEg_ptr = get_index_filled_matrix_n_g_col<T>(num_heads * head_dim, edge_dim);
    T* WNg_ptr = get_index_filled_matrix_n_g_col<T>(num_heads * head_dim, node_dim);
    T* Ag_ptr = get_index_filled_matrix_n_g_col<T>(head_dim, num_heads);

    T *TEg_ptr, *TNg_ptr, *Hg_ptr;
    cudaMalloc(&TEg_ptr, sizeof(T) * num_edges * num_heads * head_dim);
    cudaMalloc(&TNg_ptr, sizeof(T) * num_nodes * num_heads * head_dim);
    cudaMalloc(&Hg_ptr, sizeof(T) * num_nodes * num_heads * head_dim);

    gatv2<T, num_heads, head_dim>(
        Og_ptr,
        Sg_ptr,
        Eg_ptr,
        Ng_ptr,
        WEg_ptr,
        WNg_ptr,
        Ag_ptr,
        TEg_ptr,
        TNg_ptr,
        Hg_ptr,
        0.2,
        100,
        num_nodes,
        num_edges,
        node_dim,
        edge_dim,
        0,
        nullptr
    );

    cudaFree(Og_ptr);
    cudaFree(Sg_ptr);
    cudaFree(Eg_ptr);
    cudaFree(Ng_ptr);
    cudaFree(WEg_ptr);
    cudaFree(WNg_ptr);
    cudaFree(Ag_ptr);
    cudaFree(TEg_ptr);
    cudaFree(TNg_ptr);
    cudaFree(Hg_ptr);
    return 0;
}

#if __has_include("gatv2_template_instances.gen.inc")
#include "gatv2_template_instances.gen.inc"
#else
INSTANTIATE_GATV2_ALL_TYPES(2, 8)
#endif
