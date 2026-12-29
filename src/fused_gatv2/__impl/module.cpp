#include <torch/extension.h>

#include "./binds/torch_gatv2.h"

PYBIND11_MODULE(_impl, m)
{
    m.def("torch_gatv2", &torch_gatv2, "GATv2");
}
