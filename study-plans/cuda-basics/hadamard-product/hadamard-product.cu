#include <cuda_runtime.h>
#define T 64 // Number of threads
#define BT 4 // Operations per thread

__global__ void hadamard_kernel(const float* A, const float* B, float* C, int K) {
    // Write code here
    int id = blockIdx.x * T * BT + threadIdx.x; 

    for(int i=0; i<BT; i++){
        int idx = id + i * T;
        if(idx < K)
            C[idx] = A[idx] * B[idx];
    }
}

extern "C" void solve(const float* A, const float* B, float* C, int M, int N) {
    int K = M*N;
    dim3 threads(T);
    dim3 blocks((K + (T*BT) - 1) / (T*BT));
    hadamard_kernel<<<blocks, threads>>>(A, B, C, K);
    cudaDeviceSynchronize();
}
