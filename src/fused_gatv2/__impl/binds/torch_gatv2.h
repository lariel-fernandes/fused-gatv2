#ifndef PY_REDUCE_ADD_H
#define PY_REDUCE_ADD_H

#include <torch/torch.h>

torch::Tensor torch_gatv2(
    torch::Tensor O,
    torch::Tensor T,
    torch::Tensor E,
    torch::Tensor N,
    torch::Tensor WE,
    torch::Tensor WN,
    torch::Tensor A,
    float lrelu_nslope,
    float softmax_ref
);

#endif
