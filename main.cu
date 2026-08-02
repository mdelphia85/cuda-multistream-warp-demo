#include <iostream>
#include <cuda_runtime.h>

// Error-checking macro
#define CHECK(call) \
    { \
        cudaError_t err = call; \
        if (err != cudaSuccess) { \
            std::cerr << "CUDA error (" << static_cast<int>(err) << "): " \
                      << cudaGetErrorString(err) \
                      << " at line " << __LINE__ << std::endl; \
            exit(1); \
        } \
    }

__global__ void vectorAddAndBlockReduce(const float* A,
                                        const float* B,
                                        float* C,
                                        float* blockSums,
                                        int n) {
    extern __shared__ float sdata[]; // shared memory for reduction

    int tid  = threadIdx.x;
    int idx  = blockIdx.x * blockDim.x + threadIdx.x;

    // Compute C = A + B (global memory work)
    float val = 0.0f;
    if (idx < n) {
        float sum = A[idx] + B[idx];
        C[idx] = sum;
        val = sum;
    }

    // Shared memory reduction
    sdata[tid] = val;
    __syncthreads();

    // Standard block-level reduction in shared memory
    for (int stride = blockDim.x / 2; stride > 32; stride >>= 1) {
        if (tid < stride) {
            sdata[tid] += sdata[tid + stride];
        }
        __syncthreads();
    }

    // Warp-level reduction using shuffle (no shared memory needed here)
    float warpVal = sdata[tid];
    unsigned mask = 0xffffffff;
    if (tid < 32) {
        warpVal += __shfl_down_sync(mask, warpVal, 16);
        warpVal += __shfl_down_sync(mask, warpVal, 8);
        warpVal += __shfl_down_sync(mask, warpVal, 4);
        warpVal += __shfl_down_sync(mask, warpVal, 2);
        warpVal += __shfl_down_sync(mask, warpVal, 1);
    }

    // Write per-block sum
    if (tid == 0) {
        blockSums[blockIdx.x] = warpVal;
    }
}

struct PipelineTimer {
    cudaEvent_t h2dStart, h2dStop;
    cudaEvent_t kernelStart, kernelStop;
    cudaEvent_t d2hStart, d2hStop;

    PipelineTimer() {
        cudaEventCreate(&h2dStart);
        cudaEventCreate(&h2dStop);
        cudaEventCreate(&kernelStart);
        cudaEventCreate(&kernelStop);
        cudaEventCreate(&d2hStart);
        cudaEventCreate(&d2hStop);
    }

    ~PipelineTimer() {
        cudaEventDestroy(h2dStart);
        cudaEventDestroy(h2dStop);
        cudaEventDestroy(kernelStart);
        cudaEventDestroy(kernelStop);
        cudaEventDestroy(d2hStart);
        cudaEventDestroy(d2hStop);
    }

    float elapsed(cudaEvent_t s, cudaEvent_t e) {
        float ms;
        cudaEventElapsedTime(&ms, s, e);
        return ms;
    }
};

int main() {
    CHECK(cudaSetDevice(0));

    const int n = 1 << 16;          // 65,536 elements per stream
    const size_t size = n * sizeof(float);
    const int numStreams = 2;       // multi-stream parallelism

    // Host-side arrays of pointers (dynamic)
    float** h_A = new float*[numStreams];
    float** h_B = new float*[numStreams];
    float** h_C = new float*[numStreams];

    float** d_A = new float*[numStreams];
    float** d_B = new float*[numStreams];
    float** d_C = new float*[numStreams];

    // Per-stream block sums (device + host)
    float** d_blockSums = new float*[numStreams];
    float** h_blockSums = new float*[numStreams];

    cudaStream_t* streams = new cudaStream_t[numStreams];
    PipelineTimer* timers = new PipelineTimer[numStreams];

    // Kernel config
    int threadsPerBlock = 256;
    int blocksPerGrid   = (n + threadsPerBlock - 1) / threadsPerBlock;
    size_t sharedSize   = threadsPerBlock * sizeof(float);

    // Allocate pinned host memory, device memory, streams
    for (int s = 0; s < numStreams; ++s) {
        CHECK(cudaMallocHost((void**)&h_A[s], size));
        CHECK(cudaMallocHost((void**)&h_B[s], size));
        CHECK(cudaMallocHost((void**)&h_C[s], size));

        // Initialize input
        for (int i = 0; i < n; ++i) {
            h_A[s][i] = 1.0f + s;  // slightly different per stream
            h_B[s][i] = 2.0f;
        }

        CHECK(cudaMalloc((void**)&d_A[s], size));
        CHECK(cudaMalloc((void**)&d_B[s], size));
        CHECK(cudaMalloc((void**)&d_C[s], size));

        // Block sums: one per block
        CHECK(cudaMalloc((void**)&d_blockSums[s], blocksPerGrid * sizeof(float)));
        CHECK(cudaMallocHost((void**)&h_blockSums[s], blocksPerGrid * sizeof(float)));

        CHECK(cudaStreamCreate(&streams[s]));
    }

    // Launch overlapped pipelines across streams
    for (int s = 0; s < numStreams; ++s) {
        cudaStream_t stream = streams[s];
        PipelineTimer& timer = timers[s];

        // Host -> Device (async, timed)
        CHECK(cudaEventRecord(timer.h2dStart, stream));
        CHECK(cudaMemcpyAsync(d_A[s], h_A[s], size, cudaMemcpyHostToDevice, stream));
        CHECK(cudaMemcpyAsync(d_B[s], h_B[s], size, cudaMemcpyHostToDevice, stream));
        CHECK(cudaEventRecord(timer.h2dStop, stream));

        // Kernel (async, timed, shared memory + warp-level ops)
        CHECK(cudaEventRecord(timer.kernelStart, stream));
        vectorAddAndBlockReduce<<<blocksPerGrid, threadsPerBlock, sharedSize, stream>>>(
            d_A[s], d_B[s], d_C[s], d_blockSums[s], n);
        CHECK(cudaGetLastError());
        CHECK(cudaEventRecord(timer.kernelStop, stream));

        // Device -> Host (async, timed)
        CHECK(cudaEventRecord(timer.d2hStart, stream));
        CHECK(cudaMemcpyAsync(h_C[s], d_C[s], size, cudaMemcpyDeviceToHost, stream));
        CHECK(cudaMemcpyAsync(h_blockSums[s], d_blockSums[s],
                              blocksPerGrid * sizeof(float),
                              cudaMemcpyDeviceToHost, stream));
        CHECK(cudaEventRecord(timer.d2hStop, stream));
    }

    // Wait for all streams to finish (overlapped compute + transfer)
    for (int s = 0; s < numStreams; ++s) {
        CHECK(cudaStreamSynchronize(streams[s]));
    }

    // Validate correctness for stream 0 (vector add)
    bool ok = true;
    for (int i = 0; i < 10; ++i) {
        std::cout << "Stream 0 C[" << i << "] = " << h_C[0][i] << std::endl;
        if (h_C[0][i] != (1.0f + 0) + 2.0f) ok = false;
    }
    std::cout << (ok ? "Result looks correct!\n" : "Result has errors.\n");

    // Compute and print total sum per stream from block sums
    std::cout << "\n=== CUDA Multi-Stream Shared-Memory + Warp-Level Benchmark ===\n";
    for (int s = 0; s < numStreams; ++s) {
        // Host-side reduction of block sums
        double totalSum = 0.0;
        for (int b = 0; b < blocksPerGrid; ++b) {
            totalSum += h_blockSums[s][b];
        }

        float h2d    = timers[s].elapsed(timers[s].h2dStart,    timers[s].h2dStop);
        float kernel = timers[s].elapsed(timers[s].kernelStart, timers[s].kernelStop);
        float d2h    = timers[s].elapsed(timers[s].d2hStart,    timers[s].d2hStop);
        float total  = h2d + kernel + d2h;

        std::cout << "Stream " << s << ":\n";
        std::cout << "  Host -> Device: " << h2d    << " ms\n";
        std::cout << "  Kernel:         " << kernel << " ms\n";
        std::cout << "  Device -> Host: " << d2h    << " ms\n";
        std::cout << "  Total:          " << total  << " ms\n";
        std::cout << "  Sum(C):         " << totalSum << "\n";
    }

    // Cleanup
    for (int s = 0; s < numStreams; ++s) {
        CHECK(cudaStreamDestroy(streams[s]));
        CHECK(cudaFree(d_A[s]));
        CHECK(cudaFree(d_B[s]));
        CHECK(cudaFree(d_C[s]));
        CHECK(cudaFree(d_blockSums[s]));
        CHECK(cudaFreeHost(h_A[s]));
        CHECK(cudaFreeHost(h_B[s]));
        CHECK(cudaFreeHost(h_C[s]));
        CHECK(cudaFreeHost(h_blockSums[s]));
    }

    delete[] h_A;
    delete[] h_B;
    delete[] h_C;
    delete[] d_A;
    delete[] d_B;
    delete[] d_C;
    delete[] d_blockSums;
    delete[] h_blockSums;
    delete[] streams;
    delete[] timers;

    return 0;
}
