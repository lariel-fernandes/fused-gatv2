/**
 * Trying out the one-head-per-thread concept in host code
 */
#include "cutlass/gemm/device/gemm.h"
#include <cstdio>
#include <cute/tensor.hpp>

int main()
{
    using namespace cute;

    constexpr int NumHeads = 3;
    constexpr int HeadDim = 8;
    constexpr int BlockSize = 16;

    auto feat_layout = make_layout(make_shape(Int<HeadDim>{}, Int<NumHeads>{}));

    auto feat_identity = make_identity_tensor(shape(feat_layout));

    auto feat_pred = lazy::transform(feat_identity, [&](auto coord) { return elem_less(coord, shape(feat_identity)); });

    auto feat_comp_tiler =
        make_layout(make_shape(Int<BlockSize / NumHeads>{}, Int<NumHeads>{}), make_stride(Int<1>{}, Int<BlockSize / NumHeads>{}));

    // Not for 1-to-many head to thread relationship, but to optimize thread usage
    auto feat_comp_tiler = make_layout(make_shape(Int<HeadDim>{}, Int<BlockSize / HeadDim>{}));

    auto bXg = make_tensor(new float[size(feat_layout)], feat_layout); // Part of X owned by block in glob mem
    for (int i = 0; i < size(bXg); ++i)
        bXg(i) = i;

    for (int threadId = 0; threadId < BlockSize; ++threadId) {
        printf("Thread #%d\n", threadId);

        auto tXg = local_partition(bXg, feat_comp_tiler, threadId); // Part of X owned by thread in glob mem

        auto feat_comp_pred = local_partition(feat_pred, feat_comp_tiler, threadId);

        printf("\tProcessing: | ");
        for (int i = 0; i < size(tXg); ++i)
            printf("%02.0f | ", feat_comp_pred(i) ? tXg(i) : -1.0f);
        printf("\n");
        printf("\tHead IDs:   | ");
        for (int i = 0; i < size(tXg); ++i)
            printf("%02d | ", feat_comp_pred(i) ? static_cast<int>(tXg(i)) / HeadDim : -1);
        printf("\n");
    }
}
