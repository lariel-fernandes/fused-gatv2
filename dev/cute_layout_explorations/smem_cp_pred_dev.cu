/**
 * Trying out the shared memory copy predication in device code
 */
#include "cutlass/gemm/device/gemm.h"
#include <cstdio>
#include <cute/tensor.hpp>

#include "./utils.h"

template <int NumHeads, int HeadDim, int BlockSize>
__global__ void kernel(float* Xg_ptr, float* Yg_ptr)
{
    using namespace cute;

    constexpr int BitWidth = 128;
    constexpr int CopyWidth = BitWidth / sizeof(float);

    const int thread_id = threadIdx.x;

    auto feat_layout = make_layout(make_shape(Int<HeadDim>{}, Int<NumHeads>{}));
    auto coef_layout = make_layout(make_shape(Int<NumHeads>{}));

    auto feat_identity = make_identity_tensor(shape(feat_layout));

    auto feat_pred = lazy::transform(feat_identity, [&](auto coord) { return elem_less(coord, shape(feat_identity)); });

    auto copy_tiler = make_tiled_copy(
        Copy_Atom<UniversalCopy<uint_bit_t<BitWidth>>, float>{},
        make_layout(make_shape(Int<BlockSize / CopyWidth>{}, Int<CopyWidth>{})),
        make_layout(make_shape(Int<CopyWidth>{}))
    );

    auto thr_copy_tiler = copy_tiler.get_slice(thread_id);
    auto copy_pred = thr_copy_tiler.partition_S(feat_pred);

    auto bXg = make_tensor(Xg_ptr, feat_layout); // Part of X owned by block in glob mem
    fill(bXg, 1.0f);

    __shared__ float bCs_ptr[size(coef_layout)];
    auto bCs = make_tensor(make_smem_ptr(bCs_ptr), coef_layout);
    fill(bCs, 2.0f);

    __shared__ float bFs_ptr[size(feat_layout)];
    auto bFs = make_tensor(make_smem_ptr(bFs_ptr), feat_layout);

    copy_if(copy_tiler, copy_pred, thr_copy_tiler.partition_S(bXg), thr_copy_tiler.partition_D(bFs));
    cp_async_fence(); cp_async_wait<0>(); __syncthreads();

    if (thread0()) {
        for (int i = 0; i < size(bFs); ++i)
            printf("%02.0f | ", bFs(i));
        printf("\n");
    }

    if (thread0()) {
        for (int i = 0; i < size(bCs); ++i)
            printf("%02.0f | ", bCs(i));
        printf("\n");
    }
}

int main()
{
    cudaError_t cudaStatus = cudaSuccess;

    constexpr int NumHeads = 2;
    constexpr int HeadDim = 8;
    constexpr int BlockSize = 64;

    float* Xg_ptr = get_index_filled_matrix_n_g_col<float>(HeadDim, NumHeads);
    float* Yg_ptr = get_index_filled_matrix_n_g_col<float>(HeadDim, NumHeads);

    kernel<NumHeads, HeadDim, BlockSize><<<1, 64>>>(Xg_ptr, Yg_ptr);
    CUDA_CHECK_LAST_STATUS(&cudaStatus, cleanup);
    CUDA_CHECK_STATUS(&cudaStatus, cleanup, cudaDeviceSynchronize());

cleanup:
    return 0;
}
