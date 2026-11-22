//
//  FIRFilterEngine.h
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
#include <cuda_runtime.h>
#include "TrueOversampleAPI.h"
#include "FilterCoeffs.h"

template <typename T>
class CudaBuffer {
public:
    CudaBuffer() = default;
    ~CudaBuffer() { reset(); }

    CudaBuffer(const CudaBuffer&) = delete;
    CudaBuffer& operator=(const CudaBuffer&) = delete;

    CudaBuffer(CudaBuffer&& other) noexcept : ptr_(other.ptr_), count_(other.count_) {
        other.ptr_ = nullptr;
        other.count_ = 0;
    }
    CudaBuffer& operator=(CudaBuffer&& other) noexcept {
        if (this != &other) {
            reset();
            ptr_ = other.ptr_;
            count_ = other.count_;
            other.ptr_ = nullptr;
            other.count_ = 0;
        }
        return *this;
    }

    cudaError_t allocate(size_t count) {
        reset();
        if (count == 0) return cudaSuccess;
        cudaError_t err = cudaMalloc(reinterpret_cast<void**>(&ptr_), count * sizeof(T));
        if (err == cudaSuccess) {
            count_ = count;
        } else {
            ptr_ = nullptr;
            count_ = 0;
        }
        return err;
    }

    void reset() {
        if (ptr_) {
            cudaFree(ptr_);
            ptr_ = nullptr;
            count_ = 0;
        }
    }

    T* get() const { return ptr_; }
    size_t count() const { return count_; }
    size_t bytes() const { return count_ * sizeof(T); }
    explicit operator bool() const { return ptr_ != nullptr; }

private:
    T* ptr_ = nullptr;
    size_t count_ = 0;
};

struct PackedCoeffsGpu {
    CudaBuffer<FilterCoeff> packedUltra;
    CudaBuffer<FilterCoeff> centerUltra;
    CudaBuffer<BalancedCoeff> packedBalanced;
    CudaBuffer<BalancedCoeff> centerBalanced;
    uint32_t strideJ = 0;
    uint32_t dDiv8 = 0;
    ToePrecisionMode mode = TOE_PRECISION_ULTRA;
};

struct NTTFilterDataGpu {
    CudaBuffer<uint32_t> filterNTT;
    CudaBuffer<uint32_t> twFwd;
    CudaBuffer<uint32_t> twInv;
    uint32_t nttLen = 0;
    uint32_t strideJ = 0;
    uint32_t dDiv8 = 0;
    int32_t windowType = TOE_WINDOW_HANN;
};

class FIRFilterEngine {
public:
    FIRFilterEngine();
    ~FIRFilterEngine();

    bool initialize(std::wstring& errorMsg);
    std::wstring deviceName() const { return deviceName_; }

    static uint32_t recommendedNTTLength(int tapNum, size_t origFrames);

    bool preparePackedUltra(const std::vector<FilterCoeff>& coeffs, PackedCoeffsGpu& outPacked, std::wstring& errorMsg);
    bool preparePackedBalanced(const std::vector<BalancedCoeff>& coeffs, PackedCoeffsGpu& outPacked, std::wstring& errorMsg);
    bool prepareNTTFilter(
        int tapNum,
        int32_t windowType,
        size_t origFrames,
        NTTFilterDataGpu& outData,
        volatile int32_t* cancelFlag,
        std::wstring& errorMsg);

    bool applyFilterPacked(
        const std::vector<int16_t>& inputL,
        const std::vector<int16_t>* inputR,
        const PackedCoeffsGpu& packed,
        uint32_t segmentSize,
        bool isFloatOutput,
        std::vector<int32_t>& outL,
        std::vector<int32_t>& outR,
        const std::function<void(double)>& onProgress,
        volatile int32_t* cancelFlag,
        std::wstring& errorMsg);

    bool applyFilterBlockSum(
        const std::vector<int16_t>& input,
        const std::vector<FilterCoeff>& coeffs,
        uint32_t segmentSize,
        bool isFloatOutput,
        std::vector<int32_t>& out,
        const std::function<void(double)>& onProgress,
        volatile int32_t* cancelFlag,
        std::wstring& errorMsg);

    bool applyFilterNTT(
        const std::vector<int32_t>& input,
        const NTTFilterDataGpu& nttData,
        bool isFloatOutput,
        std::vector<int32_t>& out,
        const std::function<void(double)>& onProgress,
        volatile int32_t* cancelFlag,
        std::wstring& errorMsg);

private:
    cudaStream_t stream_ = nullptr;
    std::wstring deviceName_;
};
