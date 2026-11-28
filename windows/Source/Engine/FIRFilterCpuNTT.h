//
//  FIRFilterCpuNTT.h
//  TrueOversample
//
//  Copyright (c) 2026 AEAX
//  https://github.com/AEAX-Dev
//

#pragma once
#include <cstdint>
#include <functional>
#include <string>
#include <vector>
#include "TrueOversampleAPI.h"

struct NTTFilterDataCpu {
    // [7 phases][4 primes][nttLen] in standard form with L^{-1} pre-absorbed
    std::vector<uint32_t> filterStd;
    std::vector<uint32_t> filterShoup;
    // [4 primes][nttLen] in standard form + Shoup precomputed quotients
    std::vector<uint32_t> twFwdStd;
    std::vector<uint32_t> twFwdShoup;
    std::vector<uint32_t> twInvStd;
    std::vector<uint32_t> twInvShoup;
    uint32_t nttLen = 0;
    uint32_t strideJ = 0;
    uint32_t dDiv8 = 0;
    int32_t windowType = TOE_WINDOW_HANN;
};

namespace cpu_ntt {

// Runtime CPU capability detection
bool supportsAvx2();
uint32_t defaultThreadCount();
std::wstring queryCpuInfoText();

// AVX2-accelerated low-level kernels (compiled in a dedicated /arch:AVX2 translation unit)
void forwardNttAvx2(
    uint32_t* data,
    const uint32_t* twStd,
    const uint32_t* twShoup,
    size_t len,
    uint32_t prime);

void inverseNttAvx2(
    uint32_t* data,
    const uint32_t* twStd,
    const uint32_t* twShoup,
    size_t len,
    uint32_t prime);

void pointwiseMulAvx2(
    const uint32_t* inNTT,
    const uint32_t* filterStd,
    const uint32_t* filterShoup,
    uint32_t* outWork,
    size_t len,
    uint32_t prime);

} // namespace cpu_ntt

class FIRFilterCpuNTT {
public:
    FIRFilterCpuNTT();

    bool useAvx2() const { return useAvx2_; }
    uint32_t threadCount() const { return threadCount_; }

    bool prepareNTTFilter(
        int tapNum,
        int32_t windowType,
        size_t origFrames,
        NTTFilterDataCpu& outData,
        volatile int32_t* cancelFlag,
        std::wstring& errorMsg);

    bool applyFilterNTT(
        const std::vector<int32_t>& input,
        const NTTFilterDataCpu& nttData,
        bool isFloatOutput,
        std::vector<int32_t>& out,
        const std::function<void(double)>& onProgress,
        volatile int32_t* cancelFlag,
        std::wstring& errorMsg);

private:
    bool useAvx2_ = false;
    uint32_t threadCount_ = 1;
};
