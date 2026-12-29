#ifndef GATV2_H
#define GATV2_H
#ifdef WITH_CUDA

#include <ATen/ATen.h>
#include <cuda_runtime.h>

template <typename T, int NumHeads, int HeadDim>
void gatv2(
    const int* Og_ptr,
    const int* Sg_ptr,
    const T* Eg_ptr,
    const T* Ng_ptr,
    const T* WEg_ptr,
    const T* WNg_ptr,
    const T* Ag_ptr,
    T* TEg_ptr,
    T* TNg_ptr,
    T* Hg_ptr,
    float lrelu_nslope,
    float softmax_ref,
    int num_nodes,
    int num_edges,
    int node_dim,
    int edge_dim,
    int device_id,
    cudaStream_t stream
);

#define INSTANTIATE_GATV2(T, NumHeads, HeadDim) \
    template void gatv2<T, NumHeads, HeadDim>(  \
        const int* O,                           \
        const int* R,                           \
        const T* E,                             \
        const T* X,                             \
        const T* We,                            \
        const T* Wx,                            \
        const T* A,                             \
        T* TE,                                  \
        T* TN,                                  \
        T* H,                                   \
        float lrelu_nslope,                     \
        float softmax_ref,                      \
        int num_nodes,                          \
        int num_edges,                          \
        int node_dim,                           \
        int edge_dim,                           \
        int device_id,                          \
        cudaStream_t stream                     \
    );

#define INSTANTIATE_GATV2_ALL_TYPES(NumHeads, HeadDim) \
    INSTANTIATE_GATV2(float, NumHeads, HeadDim)        \
    INSTANTIATE_GATV2(double, NumHeads, HeadDim)       \
    INSTANTIATE_GATV2(at::Half, NumHeads, HeadDim)

#endif
#endif
