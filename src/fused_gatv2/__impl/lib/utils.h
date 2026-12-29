#ifndef UTILS_H
#define UTILS_H
#ifdef WITH_CUDA

#include <cstdio>
#include <cuda_runtime.h>
#include <cutlass/cutlass.h>

// If not a success: print error, store it and return true
inline bool cuda_check_status(const cudaError_t status, const char* file, const int line, cudaError_t* status_ptr)
{
    if (status != cudaSuccess) {
        fprintf(stderr, "CUDA error at %s:%d: %s\n", file, line, cudaGetErrorString(status));
        *status_ptr = status;
        return true;
    }
    return false;
}

// If not a success: print error, store it and return true
inline bool cutlass_check_status(const cutlass::Status status, const char* file, const int line, cutlass::Status* status_ptr)
{
    if (status != cutlass::Status::kSuccess) {
        fprintf(stderr, "CUTLASS error at %s:%d: %s\n", file, line, cutlass::cutlassGetStatusString(status));
        *status_ptr = status;
        return true;
    }
    return false;
}

// If expression errors: print error, store it and go to the indicated label
#define CUDA_CHECK_STATUS(status_ptr, label, expr)                                 \
    {                                                                              \
        if (cuda_check_status((expr), __FILE__, __LINE__, status_ptr)) goto label; \
    }

// Same as CUDA_CHECK_STATUS for async operations
#define CUDA_CHECK_LAST_STATUS(status_ptr, label)                                              \
    {                                                                                          \
        if (cuda_check_status(cudaGetLastError(), __FILE__, __LINE__, status_ptr)) goto label; \
    }

// If expression errors: print error, store it and go to the indicated label
#define CUTLASS_CHECK_STATUS(status_ptr, label, expr)                                 \
    {                                                                                 \
        if (cutlass_check_status((expr), __FILE__, __LINE__, status_ptr)) goto label; \
    }

// Testing resources
template <typename T>
double get_matmul_mse_nn_g_col(const T* Ag, const T* Bg, T* Cg, int m, int n, int k);

template <typename T>
T* get_index_filled_matrix_n_g_col(int m, int n);

template <typename T>
T* get_like_vector_g(T* Xh_ptr, int length);

#endif
#endif
