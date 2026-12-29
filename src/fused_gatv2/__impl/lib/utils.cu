#include "utils.h"

#include <cuda_runtime.h>
#include <cute/tensor.hpp>
#include <type_traits>

// Get matrix multiplication mean square errors for col-major, global (device) memory, non-transposed matrices.
template <typename T>
double get_matmul_mse_nn_g_col(const T* Ag, const T* Bg, T* Cg, const int m, const int n, const int k)
{
    T* Ah = new T[m * k];
    T* Bh = new T[k * n];
    T* Ch = new T[m * n];
    cudaMemcpy(Ah, Ag, sizeof(T) * m * k, cudaMemcpyDeviceToHost);
    cudaMemcpy(Bh, Bg, sizeof(T) * k * n, cudaMemcpyDeviceToHost);
    cudaMemcpy(Ch, Cg, sizeof(T) * m * n, cudaMemcpyDeviceToHost);
    auto A = cute::make_tensor(Ah, cute::make_shape(m, k), cute::LayoutLeft{});
    auto B = cute::make_tensor(Bh, cute::make_shape(k, n), cute::LayoutLeft{});
    auto C = cute::make_tensor(Ch, cute::make_shape(m, n), cute::LayoutLeft{});

    double sq_err = 0;
    for (int i = 0; i < m; i++) {
        for (int j = 0; j < n; j++) {
            T sum = 0;
            for (int k_ = 0; k_ < k; ++k_) {
                sum += A(cute::make_coord(i, k_)) * B(cute::make_coord(k_, j));
            }
            sq_err += pow(sum - C(cute::make_coord(i, j)), 2);
        }
    }
    return sq_err / (m * n);
}
template double get_matmul_mse_nn_g_col<float>(const float* Ag, const float* Bg, float* Cg, int m, int n, int k);

// Get matrix with specified dimensions filled with its own indices. On global (device) memory, not transposed, col-major.
template <typename T>
T* get_index_filled_matrix_n_g_col(const int m, const int n)
{
    T* Xh_ptr = new T[m * n];
    auto Xh = cute::make_tensor(Xh_ptr, cute::make_shape(m, n));
    T one;
    if constexpr (std::is_same_v<T, half>)
        one = __float2half(1.0f); // Torch builds extensions with __CUDA_NO_HALF_CONVERSIONS__, so half(1) is unavailable
    else
        one = T(1);
    for (int i = 0; i < Xh.size(); i++)
        Xh(i) = one; // DEBUG
        // Xh(i) = (1 + i % 10) * T(0.1f);

    T* Xg_ptr;
    cudaMalloc(&Xg_ptr, sizeof(T) * m * n);
    cudaMemcpy(Xg_ptr, Xh_ptr, sizeof(T) * m * n, cudaMemcpyHostToDevice);

    return Xg_ptr;
}
template float* get_index_filled_matrix_n_g_col<float>(int m, int n);
template double* get_index_filled_matrix_n_g_col<double>(int m, int n);
template half* get_index_filled_matrix_n_g_col<half>(int m, int n);

// Get vector in global (device) memory with same length and values as the specified host pointer.
template <typename T>
T* get_like_vector_g(T* Xh_ptr, const int length)
{
    T* Xg_ptr;
    cudaMalloc(&Xg_ptr, sizeof(T) * length);
    cudaMemcpy(Xg_ptr, Xh_ptr, sizeof(T) * length, cudaMemcpyHostToDevice);
    return Xg_ptr;
}
template int* get_like_vector_g<int>(int* Xh_ptr, int length);
