/** GATv2 Forward Pass implementation with CUTLASS/CUTE
 *
 * Template arguments:
 *   DType:    Floating point data type
 *   NumHeads: Number of attention heads
 *   HeadDim:  Dimension of each attention head
 *
 * Inferred compile-time constants:
 *   OutputDim: NumHeads * HeadDim
 *
 * Runtime arguments:
 *   n_nodes:  Total number of nodes
 *   n_edges:  Total number of edges
 *   node_dim: Raw node feature dimension
 *   edge_dim: Raw edge feature dimension
 *
 * Tensors:
 *   RN: Raw node features                                n_nodes  x node_dim
 *   RE: Raw edge features, sorted by target node ID      n_edges  x edge_dim
 *   WN: Linear transformation weighs for node features   node_dim x OutputDim
 *   WE: Linear transformation weighs for edge features   edge_dim x OutputDim
 *   N:  Transformed node features                        n_nodes  x OutputDim
 *   E:  Transformed edge features                        n_edges  x OutputDim
 *   A:  Attention vector                                 NumHeads x HeadDim
 *   S:  Source node IDs of edges, aligned with RE        n_edges
 *   T:  Target node IDs of edges, aligned with RE        n_edges
 *   O:  Offsets for scanning incoming edges              n_nodes + 1
 *       e.g.: The ith node receives edges E[O[i]:O[i+i]]
 *   H:  Generic hidden state tensor used as staging      OutputDim
 *       area for calculating the logits in the edges
 *       kernel and aggregating X in the nodes kernel.
 *   C:  Softmax coefficients without the denominator     n_edges  x NumHeads
 *       i.e. exp(logit - softmax_ref) for each head.
 *   X:  Source node features transformed and weighed     n_edges  x OutputDim
 *       by head with the respective softmax
 *       coefficients, but not normalized yet.
 *   Y:  Updated node features (i.e. layer output)        n_nodes  x OutputDim
 *
 * All 2D tensors are row-major in the indicated dimensions, or col-major if read as transposed.
 *
 * Depending on the context, the batch dimension may be dropped and the tensor may represent the
 * respective features for a single node or edge.
 *
 * Other arguments:
 *   lrelu_nslope: LeakyReLU negative-side slope.
 *   softmax_ref:  Fixed softmax reference, used in exp(logit - ref).
 *                 Must be tuned to keep the input of the exponential function close to zero.
 *   device_id:    CUDA device ID. All inputs must be in this device.
 *                 Output pointers will be returned in this device as well.
 *
 * Tensor naming conventions:
 *   - Memory type suffix:
 *       r: SM registers
 *       s: Shared SM memory
 *       g: Global (device) memory
 *       h: Host memory (RAM)
 *       p: Predicate tensor (lazy-transformation, i.e. no real memory footprint)
 *   - The suffix `_ptr` indicates a pointer.
 *     Example: Xg_ptr -> X global memory pointer
 *   - The prefix `t` indicates the partition for the current thread.
 *     Example: tXs -> Partition of X owned by the current thread in shared memory.
 *
 * Other common acronyms and abbreviations:
 *   smem: Shared memory
 *   gmem: Global memory
 *
 * Kernels:
 *   Edges Kernel:
 *     Each thread block processes one edge. The ith block calculates:
 *     C[i] = exp(sumByHead(A * LeakyReLU(WE @ RE[i] + N[S[i]] + N[T[i]]) - softmax_ref)
 *     X[i] = weighByHead(C[i], N[S[i]])
 *   Nodes Kernel:
 *     Each thread block processes one node. The ith block calculates:
 *     X[i] = divByHead(sum(X[O[i]:O[i+1]]), sum(C[O[i]:O[i+1]]))
 *
 * Indexing, tiling and partitioning concepts:
 *   AHH (Aligned Half Heads):
 *     Summary:
 *       Index only the first half of each attention head and guarantee that each thread only receives indices that respect
 *       the formula `n * HeadDim + k`, where `n` is a positive integer and `k` is `ThreadId % (HeadDim/2)`.
 *     Example with HeadDim=4 and NumHeads=4:
 *       Feature vector: | 0, 1, 2, 3, | 4, 5, 6, 7 | A, B, C, D | E, F, G, H |
 *       Half heads:     | 0, 1        | 4, 5       | A, B       | E, F       |
 *       Thread 0 (k=0): | 0           | 4          |            |            |
 *       Thread 1 (k=1): |    1        |    5       |            |            |
 *       Thread 2 (k=0): |             |            | A          | E          |
 *       Thread 3 (k=1): |             |            |    B       |    F       |
 *     Use case:
 *       Given the thread ID, we always know which position within the half head it is processing,
 *       therefore which steps of the heads reduction it should participate in.
 *
 *   OHPT (One Head per Thread):
 *     Summary:
 *       Guarantee that each thread only receives indices that respect the formula `h * HeadDim + c`,
 *       where `c` is any integer in the interval `[0,HeadDim)` and `h` is `ThreadId / (BlockSize / NumHeads)`.
 *     Example with HeadDim=4 and NumHeads=2:
 *       Feature vector: | 0, 1, 2, 3, | 4, 5, 6, 7 |
 *       Thread 0 (h=0): | 0, 1        |            |
 *       Thread 1 (h=0): |       2, 3  |            |
 *       Thread 2 (h=1): |             | 4, 5       |
 *       Thread 3 (h=1): |             |       6, 7 |
 *     Use case:
 *       Given the thread ID, we always know which head that thread is working for,
 *       therefore which coefficients it should work with.
 * TODO: wrap in header and templater, link with torch and python, use in comparison script
 *       customize atoms by arch
 */
#include "test_gemm_dev.h"

#include "cutlass/gemm/device/gemm.h"
#include <cstdio>
#include <cute/tensor.hpp>

#include "./utils.h"

#define DISPATCH_CUDA_ARCH(cuda_arch, lambda)                                    \
    [&]() {                                                                      \
        if      (cuda_arch >= 900) { constexpr int CudaArch = 900; lambda(); }  \
        else if (cuda_arch >= 800) { constexpr int CudaArch = 800; lambda(); }  \
        else                       { constexpr int CudaArch = 700; lambda(); }  \
    }()

// Host function to get cuda architecture of specified device ID
int get_device_cuda_arch(int device_id)
{
    cudaDeviceProp prop;
    cudaGetDeviceProperties(&prop, device_id);
    return prop.major * 100 + prop.minor * 10;
}

template <int CudaArch>
constexpr int get_block_size()
{
    return 64;
}

template <typename DType, int NumHeads, int HeadDim, int BlockSize>
__global__ void kernel_edges(
    const DType* REg_ptr,
    const DType* WEg_ptr,
    const DType* Ng_ptr,
    const DType* Ag_ptr,
    const int*   Sg_ptr,
    const int*   Tg_ptr,
    DType* Cg_ptr,
    DType* Xg_ptr,
    const DType lrelu_nslope,
    const DType softmax_ref,
    const int edge_dim
)
{
    using namespace cute;

    // Define additional compile-time constants
    constexpr int BitWidth = 128;
    constexpr int CopyWidth = BitWidth / 8 / sizeof(DType);
    constexpr int TileDim = CopyWidth;  // For a fixed OutputDim, this equality implies that changing the DType doesn't change the smem
                                        // size of the tile, as larger DTypes will result in smaller CopyWidth, thus smaller TileDim.
    constexpr int OutputDim = NumHeads * HeadDim;
    constexpr int HalfHead = HeadDim / 2;

    // Define additional runtime constants
    const int thread_id = threadIdx.x;
    const int block_id = blockIdx.x;
    const int edge_id = block_id; // Each block will process one edge
    const int src_node_id = Sg_ptr[edge_id];
    const int tgt_node_id = Tg_ptr[edge_id];

    // Static assertions
    CUTE_STATIC_ASSERT(HeadDim % 2 == 0);
    CUTE_STATIC_ASSERT(TileDim % CopyWidth == 0);
    CUTE_STATIC_ASSERT(BlockSize % CopyWidth == 0);
    CUTE_STATIC_ASSERT(OutputDim % CopyWidth == 0);

    // Define a single smem pointer to be reused by different smem tensors
    // In PHASE 1: REs_tile (TileDim) | WEs_tile (TileDim * OutputDim)
    // In PHASE 2: Hs (OutputDim)
    __shared__ DType smem_ptr[TileDim * (OutputDim + 1)];

    // Define a reusable vectorized copy operation
    auto vectorized_copy = make_tiled_copy(
        Copy_Atom<UniversalCopy<uint_bit_t<BitWidth>>, DType>{},
        Layout<Shape<Int<BlockSize / CopyWidth>, Int<CopyWidth>>>{},
        Layout<Shape<Int<CopyWidth>>>{}
    );
    auto vectorized_copy_slice = vectorized_copy.get_slice(thread_id);

    // #########################################################
    // PHASE 1: Transform the raw edge features using tiled gemm
    // #########################################################

    // Define reusable layouts for raw edge features, linear transformation weighs and hidden state
    auto layout_raw = make_layout(make_shape(1, edge_dim));
    auto layout_weighs = make_layout(make_shape(OutputDim, edge_dim));
    auto layout_hidden = Layout<Shape<Int<OutputDim>, Int<1>>>{};

    // Define gmem tensors for raw edge features and linear transformation weighs, and smem tensor for the hidden state
    auto REg = make_tensor(REg_ptr + edge_id * size(layout_raw), layout_raw);
    auto WEg = make_tensor(WEg_ptr, layout_weighs);
    auto Hs = make_tensor(make_smem_ptr(smem_ptr), layout_hidden);

    // Define the identity tensors and predicates for boundary checking
    auto REi = make_identity_tensor(shape(REg));
    auto WEi = make_identity_tensor(shape(WEg));
    auto Hi = make_identity_tensor(shape(Hs));
    auto REp = lazy::transform(REi, [&](auto coord) { return elem_less(coord, shape(REi)); });
    auto WEp = lazy::transform(WEi, [&](auto coord) { return elem_less(coord, shape(WEi)); });
    auto Hp = lazy::transform(Hi, [&](auto coord) { return elem_less(coord, shape(Hi)); });

    // Define the gemm tilers
    auto tiler_raw = Shape<_1, Int<TileDim>>{};
    auto tiler_weighs = Shape<Int<OutputDim>, Int<TileDim>>{};

    // Tile the gmem tensors and their predicates
    auto REg_tiled = local_tile(REg, tiler_raw, make_coord(Int<0>{}, _));
    auto REp_tiled = local_tile(REp, tiler_raw, make_coord(Int<0>{}, _));
    auto WEg_tiled = local_tile(WEg, tiler_weighs, make_coord(Int<0>{}, _));
    auto WEp_tiled = local_tile(WEp, tiler_weighs, make_coord(Int<0>{}, _));

    // Extract tile layouts and define smem tiles
    auto layout_E_tile = select<0, 1>(layout(REg_tiled));
    auto layout_W_tile = select<0, 1>(layout(WEg_tiled));
    auto REs_tile = make_tensor(make_smem_ptr(smem_ptr), layout_E_tile);
    auto WEs_tile = make_tensor(make_smem_ptr(smem_ptr + size(layout_E_tile)), layout_W_tile);

    // Define mma atom for partitioning the tile transformation across the thread block
    auto mma = make_tiled_mma(
        UniversalFMA<DType>{},
        Layout<Shape<Int<BlockSize>>>{}
    );
    auto mma_slice = mma.get_slice(thread_id);

    // Partition the smem tiles for the current thread
    auto tWEs_tile = mma_slice.partition_A(WEs_tile);
    auto tREs_tile = mma_slice.partition_B(REs_tile);

    // Partition the hidden state in smem, as well as its predicate, and create a compatible register fragment
    auto tHs = mma_slice.partition_C(Hs);
    auto tHp = mma_slice.partition_C(Hp);
    auto tHr = mma_slice.make_fragment_C(tHs);

    // Iterate the tiles
    for (int k=0; k<size(shape<2>(REg_tiled)); ++k) {
        // Get the k-th tiles and their predicates
        auto REg_tile = REg_tiled(_, _, k);
        auto REp_tile = REp_tiled(_, _, k);
        auto WEg_tile = WEg_tiled(make_coord(_, _, k));
        auto WEp_tile = WEp_tiled(make_coord(_, _, k));

        // Copy the tiles of linear transformation weighs and raw edge features to smem
        // Use vectorized copy only for the weights because the features segment is 1-D,
        // therefore usually small and inconvenient to vectorize.
        copy_if(
            vectorized_copy,
            vectorized_copy_slice.partition_S(WEp_tile),
            vectorized_copy_slice.partition_S(WEg_tile),
            vectorized_copy_slice.partition_D(WEs_tile)
        );
        copy_if(
            mma_slice.partition_B(REp_tile),
            mma_slice.partition_B(REg_tile),
            tREs_tile
        );
        cp_async_fence(); cp_async_wait<0>(); __syncthreads(); // Sync on smem writes and possibly async copy for SM>=80

        // Transform tile and aggregate to hidden state in registers
        if (OutputDim >= BlockSize || thread_id < OutputDim)
            gemm(
                mma,
                tWEs_tile,
                tREs_tile,
                tHr
            );
        __syncthreads(); // Sync smem reads
    }

    // ########################################################
    // PHASE 2: Calculate the softmax coefficient for each head
    // (i.e.: `exp(logit - ref)`, without the denominator)
    // ########################################################

    // Copy source node features to smem
    auto Ng_src = make_tensor(Ng_ptr + src_node_id * size(layout_hidden), layout_hidden);
    copy_if(
        vectorized_copy,
        vectorized_copy_slice.partition_S(Hp),
        vectorized_copy_slice.partition_S(Ng_src),
        vectorized_copy_slice.partition_D(Hs)
    );
    cp_async_fence(); cp_async_wait<0>(); __syncthreads(); // Sync on smem writes and possibly async copy for SM>=80

    // Aggregate source node features in the hidden state
    for (int i = 0; i < size(tHr); ++i) if (tHp(i)) tHr(i) += tHs(i);
    __syncthreads(); // Sync smem reads

    // Copy target node features to smem
    auto Ng_tgt = make_tensor(Ng_ptr + tgt_node_id * size(layout_hidden), layout_hidden);
    copy_if(
        vectorized_copy,
        vectorized_copy_slice.partition_S(Hp),
        vectorized_copy_slice.partition_S(Ng_tgt),
        vectorized_copy_slice.partition_D(Hs)
    );
    cp_async_fence(); cp_async_wait<0>(); __syncthreads(); // Sync on smem writes and possibly async copy for SM>=80

    // Aggregate target node features in the hidden state
    for (int i = 0; i < size(tHr); ++i) if (tHp(i)) tHr(i) += tHs(i);
    __syncthreads(); // Sync smem reads

    // Copy the attention vector to smem
    auto Ag = make_tensor(Ag_ptr, layout_hidden);
    copy_if(
        vectorized_copy,
        vectorized_copy_slice.partition_S(Hp),
        vectorized_copy_slice.partition_S(Ag),
        vectorized_copy_slice.partition_D(Hs)
    );
    cp_async_fence(); cp_async_wait<0>(); __syncthreads(); // Sync on smem writes and possibly async copy for SM>80

    // Apply LeakyReLU to hidden state and multiply element-wise by the attention vector
    for (int i=0; i<size(tHr); ++i)
        if (tHp(i)) {
            const DType slope = tHr(i) < static_cast<DType>(0) ? lrelu_nslope : static_cast<DType>(1);
            tHr(i) *= slope * tHs(i);
        }
    __syncthreads(); // Sync smem reads

    // Stage the hidden state in smem
    copy_if(tHp, tHr, tHs);
    __syncthreads(); // Sync smem writes

    // Use aligned-half-heads layout to re-map and partition the staged hidden state in smem
    auto layout_ahh = Layout<Shape<Int<HalfHead>, Int<NumHeads>>, Stride<_1, Int<HeadDim>>>{};
    auto partitioner_ahh = Layout<Shape<Int<HalfHead>, Int<BlockSize / HalfHead>>>{};
    auto Hs_ahh = make_tensor(make_smem_ptr(smem_ptr), layout_ahh);
    auto tHs_ahh = local_partition(Hs_ahh, partitioner_ahh, thread_id);

    // Reduce-add each head's results in smem using strides
    const int pos_in_half_head = thread_id % HalfHead;
    for (int stride = HalfHead; stride>0; stride>>=1) {
        if (pos_in_half_head < stride)
            for (int i=0; i<size(tHs_ahh); ++i) {
                const int left_offset = &tHs_ahh(i) - smem_ptr;
                const int right_offset = left_offset + stride;
                if (right_offset < size(Hs)) Hs(left_offset) += Hs(right_offset);
            }
        __syncthreads(); // Sync on shared mem writes
    }

    // Define smem and gmem tensors for the coefficients of the attention heads
    auto layout_coef = Layout<Shape<Int<NumHeads>>>{};
    auto Cs = make_tensor(make_smem_ptr(smem_ptr + size(Hs)), layout_coef);
    auto Cg = make_tensor(Cg_ptr + edge_id * size(layout_coef), layout_coef);

    // Apply reference point and exponential to the resulting sum of each head and store the resulting coefficients in smem and gmem
    if (pos_in_half_head == 0)
        for (int i=0; i<size(tHs_ahh); ++i) {
            const int offset = &tHs_ahh(i) - smem_ptr;
            if (offset < size(Hs)) {
                const DType exp_logit = static_cast<DType>(expf(static_cast<float>(Hs(offset) - softmax_ref)));
                if (exp_logit == static_cast<DType>(0)) printf("WARNING: Exponential logit is zero (consider reducing the softmax ref point)\n");
                if (isinf(static_cast<float>(exp_logit))) printf("WARNING: Exponential logit is inf (consider increasing the softmax ref point)\n");

                const int head = offset / HeadDim;
                Cs(head) = exp_logit;
                Cg(head) = exp_logit;
            }
        }
    __syncthreads(); // Sync on shared mem writes

    // ##########################################
    // PHASE 3: Weighing the source node features
    // ##########################################

    // Copy source node features to smem again
    copy_if(
        vectorized_copy,
        vectorized_copy_slice.partition_S(Hp),
        vectorized_copy_slice.partition_S(Ng_src),
        vectorized_copy_slice.partition_D(Hs)
    );
    cp_async_fence(); cp_async_wait<0>(); __syncthreads(); // Sync on smem writes and possibly async copy for SM>=80

    // Use one-head-per-thread concept to identify which head this thread is working for, then get the corresponding coefficient
    const int threads_per_head = BlockSize / NumHeads;
    const int ohpt_head_id = thread_id / threads_per_head;
    const DType coef = ohpt_head_id < NumHeads ? Cs(ohpt_head_id) : static_cast<DType>(0);

    // Use one-head-per-thread layout to partition the source node features in smem, as well as its predicate
    auto partitioner_ohpt = Layout<Shape<Int<BlockSize / NumHeads>, Int<NumHeads>>, Stride<_1, Int<BlockSize / NumHeads>>>{};
    auto tHs_ohpt = local_partition(Hs, partitioner_ohpt, thread_id);
    auto tHp_ohpt = local_partition(Hp, partitioner_ohpt, thread_id);

    // Weigh partitioned source node features with attention head coefficient
    for (int i=0; i<size(tHs_ohpt); ++i)
        if (tHp_ohpt(i))
            tHs_ohpt(i) *= coef;

    // Copy weighed source node features to gmem
    auto Xg = make_tensor(Xg_ptr + edge_id * size(layout_hidden), layout_hidden);
    copy_if(
        vectorized_copy,
        vectorized_copy_slice.partition_S(Hp),
        vectorized_copy_slice.partition_S(Hs),
        vectorized_copy_slice.partition_D(Xg)
    );
}

template <typename DType, int NumHeads, int HeadDim, int BlockSize>
__global__ void kernel_nodes(
    const int*   Og_ptr,
    const DType* Cg_ptr,
    const DType* Xg_ptr,
    DType* Yg_ptr
)
{
    using namespace cute;

    // Define additional compile-time constants
    constexpr int BitWidth = 128;
    constexpr int CopyWidth = BitWidth / 8 / sizeof(DType);
    constexpr int OutputDim = NumHeads * HeadDim;

    // Define additional runtime constants
    const int thread_id = threadIdx.x;
    const int block_id = blockIdx.x;
    const int node_id = block_id; // Each block will process one node
    const int start_edge_id = Og_ptr[node_id];
    const int end_edge_id = Og_ptr[node_id + 1];

    // Static assertions
    CUTE_STATIC_ASSERT(BlockSize % CopyWidth == 0);
    CUTE_STATIC_ASSERT(OutputDim % CopyWidth == 0);

    // Define a reusable vectorized copy operation
    auto vectorized_copy = make_tiled_copy(
        Copy_Atom<UniversalCopy<uint_bit_t<BitWidth>>, DType>{},
        Layout<Shape<Int<BlockSize / CopyWidth>, Int<CopyWidth>>>{},
        Layout<Shape<Int<CopyWidth>>>{}
    );
    auto vectorized_copy_slice = vectorized_copy.get_slice(thread_id);

    // #############################################################
    // PHASE 1: Sum hidden states and head coefficients across edges
    // #############################################################

    // Define layouts for heads' coefficients and for the hidden state
    auto layout_coef = Layout<Shape<Int<NumHeads>>>{};
    auto layout_hidden = Layout<Shape<Int<OutputDim>, Int<1>>>{};

    // Define identity tensors and predicates for boundary checking
    auto Hi = make_identity_tensor(shape(layout_hidden));
    auto Hp = lazy::transform(Hi, [&](auto coord) { return elem_less(coord, shape(Hi)); });

    // Define smem tensor for the aggregated hidden state
    __shared__ DType smem_ptr[OutputDim];
    auto Hs = make_tensor(make_smem_ptr(smem_ptr), layout_hidden);

    // Define layout for partitioning the computation of the hidden state evenly across threads
    auto partitioner = Layout<Shape<Int<HeadDim>, Int<BlockSize / HeadDim>>>{};

    // Partition the smem hidden state and its predicate for the current thread, then create a compatible register fragment
    auto tHs = local_partition(Hs, partitioner, thread_id);
    auto tHp = local_partition(Hp, partitioner, thread_id);
    auto tHr = make_fragment_like(tHs);

    // Calculate the one-head-per-thread head ID of this thread, so we know which attention head this thread is working for
    constexpr int ThreadsPerHead = BlockSize / NumHeads;
    const int ohpt_head_id = thread_id / ThreadsPerHead;

    // Initialize accumulator for the softmax coefficients of the selected attention head
    DType coef = static_cast<DType>(0);

    // Iterate the incoming edges for the selected node
    for (int edge_id=start_edge_id; edge_id<end_edge_id; ++edge_id) {
        // Define gmem tensors for the heads' coefficients and weighed source node features of the selected edge
        auto Cg = make_tensor(Cg_ptr + edge_id * size(layout_coef), layout_coef);
        auto Xg = make_tensor(Xg_ptr + edge_id * size(layout_hidden), layout_hidden);

        // Copy weighed source node features to smem
        copy_if(
            vectorized_copy,
            vectorized_copy_slice.partition_S(Hp),
            vectorized_copy_slice.partition_S(Xg),
            vectorized_copy_slice.partition_D(Hs)
        );

        // Aggregate softmax coefficient for the attention head
        coef += ohpt_head_id < NumHeads ? Cg(ohpt_head_id) : static_cast<DType>(0);

        // Sync on smem writes and possibly async copy for SM>=80
        cp_async_fence(); cp_async_wait<0>(); __syncthreads();

        // Aggregate the weighed source node features into the hidden state
        for (int i = 0; i < size(tHr); ++i) if (tHp(i)) tHr(i) += tHs(i);
        __syncthreads(); // Sync smem reads
    }

    // Copy aggregated hidden state to smem
    copy_if(tHp, tHr, tHs);
    __syncthreads(); // Sync smem writes

    // ########################################################
    // PHASE 2: Divide each head of the aggregated hidden state
    //          by the corresponding aggregated coefficient.
    // ########################################################

    // Use one-head-per-thread layout to partition the aggregated hidden state in smem, as well as its predicate
    auto partitioner_ohpt = Layout<Shape<Int<BlockSize / NumHeads>, Int<NumHeads>>, Stride<_1, Int<BlockSize / NumHeads>>>{};
    auto tHs_ohpt = local_partition(Hs, partitioner_ohpt, thread_id);
    auto tHp_ohpt = local_partition(Hp, partitioner_ohpt, thread_id);

    // Normalize the source nodes aggregation in smem using 1/sum(head_coefficients)
    coef = static_cast<DType>(1) / coef;
    for (int i = 0; i < size(tHs_ohpt); ++i) if (tHp_ohpt(i)) tHs(i) *= coef;
    __syncthreads(); // Sync on smem writes

    // Copy the updated target node features to gmem
    auto Yg = make_tensor(Yg_ptr + node_id * size(layout_hidden), layout_hidden);
    copy_if(
        vectorized_copy,
        vectorized_copy_slice.partition_S(Hp),
        vectorized_copy_slice.partition_S(Hs),
        vectorized_copy_slice.partition_D(Yg)
    );
}


template <typename DType, int NumHeads, int HeadDim>
    DType* gatv2(
    const DType* RNg_ptr,
    const DType* REg_ptr,
    const DType* WNg_ptr,
    const DType* WEg_ptr,
    const DType* Ag_ptr,
    const int*   Sg_ptr,
    const int*   Tg_ptr,
    const int*   Og_ptr,
    const DType lrelu_nslope,
    const DType softmax_ref,
    const int n_nodes,
    const int n_edges,
    const int node_dim,
    const int edge_dim,
    const int device_id
)
{
    cudaError_t cudaStatus = cudaSuccess;
    cutlass::Status cutlassStatus = cutlass::Status::kSuccess;

    // Define additional compile-time constants
    constexpr int OutputDim = NumHeads * HeadDim;

    // Define additional runtime constants
    const int cuda_arch = get_device_cuda_arch(device_id);

    // TODO: consider doing the node feature transformations within the fused edges kernel
    // Define gemm NN (all matrices column-major, non-transposed)
    using GemmNN_t = cutlass::gemm::device::Gemm<
        DType, cutlass::layout::ColumnMajor,
        DType, cutlass::layout::ColumnMajor,
        DType, cutlass::layout::ColumnMajor
    >;
    GemmNN_t gemm_nn;

    // Allocate device pointers
    DType* Ng_ptr = nullptr;
    DType* Cg_ptr = nullptr;
    DType* Xg_ptr = nullptr;
    DType* Yg_ptr = nullptr;
    CUDA_CHECK_STATUS(&cudaStatus, cleanup, cudaSetDevice(device_id));
    CUDA_CHECK_STATUS(&cudaStatus, cleanup, cudaMalloc(&Ng_ptr, sizeof(DType) * n_nodes * OutputDim));
    CUDA_CHECK_STATUS(&cudaStatus, cleanup, cudaMalloc(&Cg_ptr, sizeof(DType) * n_edges * NumHeads));
    CUDA_CHECK_STATUS(&cudaStatus, cleanup, cudaMalloc(&Xg_ptr, sizeof(DType) * n_edges * OutputDim));
    CUDA_CHECK_STATUS(&cudaStatus, cleanup, cudaMalloc(&Yg_ptr, sizeof(DType) * n_nodes * OutputDim));

    // Transform node features N = WN @ RN
    CUTLASS_CHECK_STATUS(&cutlassStatus, cleanup, gemm_nn(typename GemmNN_t::Arguments(
        {OutputDim, n_nodes, node_dim}, // M, N, K
        {WNg_ptr, OutputDim},
        {RNg_ptr, node_dim},
        {Ng_ptr, OutputDim},
        {Ng_ptr, OutputDim},
        {1, 0}
    )));

    // Run edges kernel to get softmax coefficients and weighed source node features
    DISPATCH_CUDA_ARCH(cuda_arch, [&] {
        constexpr int BlockSize = get_block_size<CudaArch>();
        (kernel_edges<DType, NumHeads, HeadDim, BlockSize><<<n_edges, BlockSize>>>(
            REg_ptr, WEg_ptr, Ng_ptr, Ag_ptr, Sg_ptr, Tg_ptr, Cg_ptr, Xg_ptr, lrelu_nslope, softmax_ref, edge_dim
        ));
    });

    // Check kernel submission status. Synchronization is left to the caller, except on standalone mode
    CUDA_CHECK_LAST_STATUS(&cudaStatus, cleanup);
#ifdef STANDALONE_BUILD
    CUDA_CHECK_STATUS(&cudaStatus, cleanup, cudaDeviceSynchronize());
#endif

    // Run edges kernel to get softmax coefficients and weighed source node features
    DISPATCH_CUDA_ARCH(cuda_arch, [&] {
        constexpr int BlockSize = get_block_size<CudaArch>();
        (kernel_nodes<DType, NumHeads, HeadDim, BlockSize><<<n_nodes, BlockSize>>>(
            Og_ptr, Cg_ptr, Xg_ptr, Yg_ptr
        ));
    });

    // Check kernel submission status. Synchronization is left to the caller, except on standalone mode
    CUDA_CHECK_LAST_STATUS(&cudaStatus, cleanup);
#ifdef STANDALONE_BUILD
    CUDA_CHECK_STATUS(&cudaStatus, cleanup, cudaDeviceSynchronize());
#endif

cleanup:
    cudaFree(Ng_ptr);
    cudaFree(Cg_ptr);
    cudaFree(Xg_ptr);

    if (cudaStatus != cudaSuccess) {
        cudaFree(Yg_ptr);
        exit(cudaStatus);
    }

    if (cutlassStatus != cutlass::Status::kSuccess) {
        cudaFree(Yg_ptr);
        exit(static_cast<int>(cutlassStatus));
    }

    return Yg_ptr;
}

int main()
{
    using DType = float;
    constexpr int NumHeads = 2;
    constexpr int HeadDim = 4;
    constexpr int OutputDim = NumHeads * HeadDim;

    const int n_nodes = 2;
    const int n_edges = 1;
    const int node_dim = 8;
    const int edge_dim = 8;

    auto RNg_ptr = get_index_filled_matrix_n_g_col<DType>(n_nodes, node_dim);
    auto REg_ptr = get_index_filled_matrix_n_g_col<DType>(n_edges, edge_dim);
    auto WNg_ptr = get_index_filled_matrix_n_g_col<DType>(OutputDim, node_dim);
    auto WEg_ptr = get_index_filled_matrix_n_g_col<DType>(OutputDim, edge_dim);
    auto Ag_ptr = get_index_filled_matrix_n_g_col<DType>(1, OutputDim);
    const auto Sg_ptr = get_like_vector_g(new int[n_edges]{0}, n_edges);
    const auto Tg_ptr = get_like_vector_g(new int[n_edges]{0}, n_edges);
    const auto Og_ptr = get_like_vector_g(new int[n_nodes + 1]{0, 1, 1}, n_nodes + 1);

    gatv2<DType, NumHeads, HeadDim>(
        RNg_ptr,
        REg_ptr,
        WNg_ptr,
        WEg_ptr,
        Ag_ptr,
        Sg_ptr,
        Tg_ptr,
        Og_ptr,
        0.2,
        100,
        n_nodes,
        n_edges,
        node_dim,
        edge_dim,
        0
    );
}
