#include <cuda_runtime.h>
#include <math.h>

__global__ void tanh_kernel(const float* input, float* output, int N) {
    // Store N element-wise results in output; this kernel returns no value.
    int globalIndex = blockDim.x * blockIdx.x + threadIdx.x;

    if (globalIndex < N) {
        float positiveExponent = exp(2 * input[globalIndex]);
        float negativeExponent = exp(-2 * input[globalIndex]);

        if (input[globalIndex] >= 0) {
           output[globalIndex] = (1 - negativeExponent) / (1 + negativeExponent);     
        } else {
            output[globalIndex] = (positiveExponent - 1) / (positiveExponent + 1);
        }
       
    }
}

extern "C" void solve(const float* input, float* output, int N) {
    int threads = 256;
    int blocks = (N + threads - 1) / threads;
    tanh_kernel<<<blocks, threads>>>(input, output, N);
    cudaDeviceSynchronize();
}