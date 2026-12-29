/**
 * Trying out the aligned half heads concept in host code
 */
#include "cutlass/gemm/device/gemm.h"
#include <cstdio>
#include <cute/tensor.hpp>

int main()
{
    using namespace cute;

    constexpr int NumHeads = 4;
    constexpr int HeadDim = 8;
    constexpr int BlockSize = 8;

    float* bEg_ptr = new float[NumHeads * HeadDim];
    for (int i = 0; i < NumHeads * HeadDim; ++i) {
        bEg_ptr[i] = i;
    }

    auto feat_layout = make_layout(make_shape(Int<HeadDim>{}, Int<NumHeads>{}));

    auto strided_half_heads_layout = make_layout(make_shape(Int<HeadDim / 2>{}, Int<NumHeads>{}), make_stride(Int<1>{}, Int<HeadDim>{}));

    auto strided_half_head_math_tiler = make_layout(make_shape(Int<HeadDim / 2>{}, Int<BlockSize / (HeadDim / 2)>{}));

    auto bEs = make_tensor(bEg_ptr, feat_layout);

    print(make_tensor(bEs.data(), strided_half_heads_layout));
    printf("\n");

    for (int t = 0; t < BlockSize; ++t) {
        auto tEs = local_partition(make_tensor(bEs.data(), strided_half_heads_layout), strided_half_head_math_tiler, t);

        printf("%dth thread processes the %dth element of %d half heads\n", t, t % (HeadDim / 2), static_cast<int>(size(tEs)));
        for (int i = 0; i < size(tEs); ++i) {
            printf("%ld: %f\n", &tEs(i) - bEs.data(), tEs(i));
        }
    }
}
