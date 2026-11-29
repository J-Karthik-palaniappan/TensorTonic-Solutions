#include <cuda_runtime.h>

__global__ void hadamard_kernel(const float* A, const float* B, float* C, int M, int N) {
    // Write code here
    int r = blockIdx.y * 16 + threadIdx.y; 
    int c = blockIdx.x * 16 + threadIdx.x; 

    if(r < M && c < N)
        C[r*N + c] = A[r*N + c] * B[r*N + c];
}

extern "C" void solve(const float* A, const float* B, float* C, int M, int N) {
    dim3 threads(16, 16);
    dim3 blocks((N + 15) / 16, (M + 15) / 16);
    hadamard_kernel<<<blocks, threads>>>(A, B, C, M, N);
    cudaDeviceSynchronize();
}
