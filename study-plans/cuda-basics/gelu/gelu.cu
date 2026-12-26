#include <cuda_runtime.h>
#include <math.h>

__device__ float gelu(float x) {
    if (x == 0) {
        return 0;
    }
    return (x / 2) * (1 + erf(x / sqrtf(2)));
}

__global__ void gelu_kernel(const float* input, float* output, int N) {
    // Write the float32 results into output; this kernel returns no value.
    int globalIndex = blockDim.x * blockIdx.x + threadIdx.x;

    if (globalIndex < N) {
        output[globalIndex] = gelu(input[globalIndex]);
    }
}

extern "C" void solve(const float* input, float* output, int N) {
    int threads = 256;
    dim3 blocks((N + 255) / 256);
    gelu_kernel<<<blocks, threads>>>(input, output, N);
    cudaDeviceSynchronize();
}
