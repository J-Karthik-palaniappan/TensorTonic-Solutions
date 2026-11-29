#include <cuda_runtime.h>
#include <math.h>

__global__ void layer_norm_kernel(const float* input, const float* gamma, const float* beta, float* output, int M, int N, float eps) {
    // Write code here
    int r = blockIdx.x;
    input = input + N*r;
    int t = threadIdx.x;

    __shared__ float means[256], vars[256];

    // initial 256 vals, with 0
    if(t < N){
        float val = input[t];
        means[t] = val;
        vars[t] = val*val;
        // Read more input and reduce N to 256
        for(int i=t+256; i<N; i+=256){
            float val = input[i];
            means[t] += val;
            vars[t] += val*val;   
        }
    }
    else{
        means[t] = 0.0f;
        vars[t] = 0.0f;
    }
    __syncthreads();

    // reduce 256 to 1
    for(int i=128; i>0; i/=2){
        if(t < i){
            means[t] += means[t+i];
            vars[t] += vars[t+i];
        }
        __syncthreads();
    }

    // final mean and variance
    float mean = means[0] / N;
    float sigma = sqrt((vars[0]/N) - (mean*mean) + eps);

    // output
    for(int i=t; i<N; i+=256)
        output[N*r + i] = (input[i] - mean)*gamma[i] / sigma + beta[i];
}

extern "C" void solve(const float* input, const float* gamma, const float* beta, float* output, int M, int N, float eps) {
    int threads = 256;
    dim3 blocks(M);
    layer_norm_kernel<<<blocks, threads>>>(input, gamma, beta, output, M, N, eps);
    cudaDeviceSynchronize();
}
