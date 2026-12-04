import os
import torch
from setuptools import setup
from torch.utils.cpp_extension import BuildExtension, CUDAExtension

# 强制设置架构为 5090 (Blackwell)
os.environ["TORCH_CUDA_ARCH_LIST"] = "12.0"

setup(
    name='upfirdn2d_plugin',
    ext_modules=[
        CUDAExtension(
            name='upfirdn2d_plugin',
            sources=[
                'upfirdn2d.cpp',       # 确保当前目录下有这个文件
                'upfirdn2d_kernel.cu'  # 确保当前目录下有这个文件
            ],
            extra_compile_args={
                'cxx': [],
                'nvcc': ['--use_fast_math']
            }
        )
    ],
    cmdclass={
        'build_ext': BuildExtension
    }
)