#include <cuda_runtime.h>

#define T 256
__global__ void gemv_kernel(const float* A, const float* x, float* y, int M, int N) {
    int r = blockIdx.x;
    int tid = threadIdx.x;
    // masking for last block
    int ind = T*r + tid;
    if(ind < M){
        A = A + N * ind;
        float out = 0.0f;
        for(int i=0; i<N; i++){
            out += A[i] * x[i]; //x[i] same value read by all threads
        }
        y[ind] = out;
    }
}

extern "C" void solve(const float* A, const float* x, float* y, int M, int N) {
    dim3 threads(T);
    dim3 blocks((M + T - 1) / T);
    gemv_kernel<<<blocks, threads>>>(A, x, y, M, N);
    cudaDeviceSynchronize();
}
