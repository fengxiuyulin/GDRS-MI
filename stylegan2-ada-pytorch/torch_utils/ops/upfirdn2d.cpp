#include <cuda_runtime.h>
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAStream.h>

// ================== 结构体定义 ==================
#ifndef UPFIRDN2D_KERNEL_PARAMS
#define UPFIRDN2D_KERNEL_PARAMS
struct upfirdn2d_kernel_params
{
    const void* x;
    const float* f;
    void* y;
    int2 up;
    int2 down;
    int2 pad0;
    int flip;
    float gain;
    int4 inSize;
    int4 inStride;
    int2 filterSize;
    int2 filterStride;
    int4 outSize;
    int4 outStride;
    int sizeMajor;
    int sizeMinor;
    int loopMajor;
    int loopMinor;
    int loopX;
    int launchMinor;
};
struct upfirdn2d_kernel_spec
{
    void* kernel;
    int tileOutW;
    int tileOutH;
    int loopMinor;
    int launchMinor;
};
#endif
// ===================================================

// 声明外部模板函数 (实现在 .cu 里)
template <class T> upfirdn2d_kernel_spec choose_upfirdn2d_kernel(const upfirdn2d_kernel_params& p);

static void check_status(cudaError_t err)
{
    if (err != cudaSuccess)
        TORCH_CHECK(false, "CUDA error: ", cudaGetErrorString(err));
}

static torch::Tensor upfirdn2d(torch::Tensor x, torch::Tensor f, int upx, int upy, int downx, int downy, int padx0, int padx1, int pady0, int pady1, bool flip, float gain)
{
    TORCH_CHECK(x.is_cuda(), "x must reside on CUDA device");
    TORCH_CHECK(f.device() == x.device(), "f must reside on the same device as x");
    
    upfirdn2d_kernel_params p;
    p.x = x.data_ptr();
    
    // 【修复1】显式转换为 float*，解决 invalid conversion 报错
    p.f = f.data_ptr<float>(); 
    
    p.up = make_int2(upx, upy);
    p.down = make_int2(downx, downy);
    p.pad0 = make_int2(padx0, pady0);
    p.flip = (flip) ? 1 : 0;
    p.gain = gain;
    p.inSize = make_int4((int)x.size(3), (int)x.size(2), (int)x.size(1), (int)x.size(0));
    p.inStride = make_int4((int)x.stride(3), (int)x.stride(2), (int)x.stride(1), (int)x.stride(0));
    p.filterSize = make_int2((int)f.size(1), (int)f.size(0));
    p.filterStride = make_int2((int)f.stride(1), (int)f.stride(0));

    int outW = ((p.inSize.x * p.up.x + p.pad0.x + padx1) - p.filterSize.x + p.down.x) / p.down.x;
    int outH = ((p.inSize.y * p.up.y + p.pad0.y + pady1) - p.filterSize.y + p.down.y) / p.down.y;
    p.outSize = make_int4(outW, outH, p.inSize.z, p.inSize.w);

    // 【修复2】删除了 x.memory_format() 调用，直接使用 options()
    // 这会创建一个默认连续内存的 Tensor，完全符合要求
    torch::Tensor y = torch::empty({p.outSize.w, p.outSize.z, p.outSize.y, p.outSize.x}, x.options());
    
    p.y = y.data_ptr();
    p.outStride = make_int4((int)y.stride(3), (int)y.stride(2), (int)y.stride(1), (int)y.stride(0));

    upfirdn2d_kernel_spec spec;
    AT_DISPATCH_FLOATING_TYPES_AND_HALF(x.scalar_type(), "upfirdn2d_cuda", [&]
    {
        spec = choose_upfirdn2d_kernel<scalar_t>(p);
    });

    p.sizeMajor = p.outSize.w * p.outSize.z;
    p.sizeMinor = (p.outSize.y + spec.tileOutH - 1) / spec.tileOutH * spec.tileOutH;
    p.loopMajor = (p.sizeMajor + 16384 - 1) / 16384;
    p.loopMinor = spec.loopMinor;
    p.loopX = 1;
    p.launchMinor = spec.launchMinor;

    dim3 blockSize(256, 1, 1);
    dim3 gridSize((p.sizeMinor + (p.launchMinor * blockSize.x) - 1) / (p.launchMinor * blockSize.x), (p.outSize.x + spec.tileOutW - 1) / spec.tileOutW, p.loopMajor);
    void* args[] = {&p};
    check_status(cudaLaunchKernel(spec.kernel, gridSize, blockSize, args, 0, at::cuda::getCurrentCUDAStream()));

    return y;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m)
{
    m.def("upfirdn2d", &upfirdn2d);
}