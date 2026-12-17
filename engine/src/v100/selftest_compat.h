// Force-included into selftest.cu on CUDA (Makefile.v100): the four hip* calls the test harness makes, as their CUDA twins.
// The tests, their references and their tolerances are selftest.cu's.
#pragma once
#include <cuda_runtime.h>
#define hipMemsetAsync cudaMemsetAsync
#define hipMemcpyAsync cudaMemcpyAsync
#define hipMemcpyHostToDevice cudaMemcpyHostToDevice
#define hipMemcpyDeviceToHost cudaMemcpyDeviceToHost
#define hipStreamSynchronize cudaStreamSynchronize
