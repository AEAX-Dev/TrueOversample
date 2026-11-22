//
//  FIRFilterEngine.cpp
//  TrueOversample
//
//  Copyright (c) 2026 AEAX
//  https://github.com/AEAX-Dev
//

#include "FIRFilterEngine.h"
#include "FIRFilterKernel.cuh"
#include "Localization.h"

#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <Windows.h>
#include <algorithm>
#include <sstream>

namespace {

std::wstring utf8OrAsciiToWide(const char* s) {
    if (!s || !s[0]) return L"";
    int needed = MultiByteToWideChar(CP_UTF8, 0, s, -1, nullptr, 0);
    if (needed <= 1) return L"";
    std::wstring res(static_cast<size_t>(needed - 1), L'\0');
    MultiByteToWideChar(CP_UTF8, 0, s, -1, &res[0], needed);
    return res;
}

std::wstring formatCudaError(const wchar_t* context, cudaError_t err) {
    std::wostringstream oss;
    oss << context << L": " << utf8OrAsciiToWide(cudaGetErrorString(err)) << L" (code=" << static_cast<int>(err) << L")";
    return oss.str();
}

inline bool isCancelled(volatile int32_t* cancelFlag) {
    return cancelFlag != nullptr && (*cancelFlag != 0);
}

} // namespace

// ============================================================================
// FIRFilterEngine
// ============================================================================

FIRFilterEngine::FIRFilterEngine() = default;

FIRFilterEngine::~FIRFilterEngine() {
    if (stream_) {
        cudaStreamDestroy(stream_);
        stream_ = nullptr;
    }
}

bool FIRFilterEngine::initialize(std::wstring& errorMsg) {
    int count = 0;
    cudaError_t err = cudaGetDeviceCount(&count);
    if (err != cudaSuccess || count <= 0) {
        errorMsg = std::wstring(toe_l10n::tr(
            L"No available NVIDIA CUDA GPU found (",
            L"利用可能な NVIDIA CUDA GPU が見つかりません ("))
            + utf8OrAsciiToWide(cudaGetErrorString(err)) + L")";
        return false;
    }

    err = cudaSetDevice(0);
    if (err != cudaSuccess) {
        errorMsg = formatCudaError(toe_l10n::tr(L"Failed to select CUDA device", L"CUDA デバイスの選択に失敗しました"), err);
        return false;
    }

    cudaDeviceProp prop{};
    err = cudaGetDeviceProperties(&prop, 0);
    if (err != cudaSuccess) {
        errorMsg = formatCudaError(toe_l10n::tr(L"Failed to query CUDA device properties", L"CUDA デバイス情報の取得に失敗しました"), err);
        return false;
    }
    deviceName_ = utf8OrAsciiToWide(prop.name);

    err = cudaStreamCreate(&stream_);
    if (err != cudaSuccess) {
        errorMsg = formatCudaError(toe_l10n::tr(L"Failed to create CUDA stream", L"CUDA ストリームの作成に失敗しました"), err);
        return false;
    }
    return true;
}

uint32_t FIRFilterEngine::recommendedNTTLength(int tapNum, size_t origFrames) {
    if (tapNum < 17 || ((tapNum - 1) % 16) != 0) return 0;
    size_t strideJ = static_cast<size_t>((tapNum - 2) / 8 + 1);
    size_t minL = std::max<size_t>(2048, strideJ * 2);
    size_t pow2 = 2048;
    while (pow2 < minL) pow2 <<= 1;
    minL = pow2;

    size_t preferredMaxL = std::min<size_t>(1u << 20, std::max<size_t>(8192, strideJ * 4));
    size_t nttLen = minL;
    while (nttLen < preferredMaxL && (nttLen - strideJ) < origFrames) {
        nttLen <<= 1;
    }
    return static_cast<uint32_t>(nttLen);
}

bool FIRFilterEngine::preparePackedUltra(
    const std::vector<FilterCoeff>& coeffs,
    PackedCoeffsGpu& outPacked,
    std::wstring& errorMsg)
{
    int tapNum = static_cast<int>(coeffs.size());
    if (tapNum < 17 || ((tapNum - 1) % 16) != 0) {
        errorMsg = toe_l10n::tr(L"Invalid tap count", L"タップ数が不正です");
        return false;
    }
    int d = (tapNum - 1) / 2;
    size_t strideJ = static_cast<size_t>((tapNum - 2) / 8 + 1);

    std::vector<FilterCoeff> hostPacked(7 * strideJ, FilterCoeff{ 0, 0.0f, 0 });
    for (int p = 1; p <= 7; ++p) {
        size_t phaseOffset = static_cast<size_t>(p - 1) * strideJ;
        for (size_t j = 0; j < strideJ; ++j) {
            int idx = static_cast<int>(8 * j + p);
            if (idx < tapNum) {
                hostPacked[phaseOffset + j] = coeffs[static_cast<size_t>(idx)];
            }
        }
    }

    cudaError_t err = outPacked.packedUltra.allocate(hostPacked.size());
    if (err != cudaSuccess) {
        errorMsg = formatCudaError(toe_l10n::tr(L"Failed to allocate GPU filter coefficient buffer", L"フィルタ係数GPUバッファの確保に失敗しました"), err);
        return false;
    }
    err = outPacked.centerUltra.allocate(1);
    if (err != cudaSuccess) {
        errorMsg = formatCudaError(toe_l10n::tr(L"Failed to allocate GPU center coefficient buffer", L"中心係数GPUバッファの確保に失敗しました"), err);
        return false;
    }

    err = cudaMemcpy(outPacked.packedUltra.get(), hostPacked.data(), outPacked.packedUltra.bytes(), cudaMemcpyHostToDevice);
    if (err == cudaSuccess) {
        err = cudaMemcpy(outPacked.centerUltra.get(), &coeffs[static_cast<size_t>(d)], sizeof(FilterCoeff), cudaMemcpyHostToDevice);
    }
    if (err != cudaSuccess) {
        errorMsg = formatCudaError(toe_l10n::tr(L"Failed to transfer FIR filter coefficients to GPU", L"フィルタ係数のGPU転送に失敗しました"), err);
        return false;
    }

    outPacked.strideJ = static_cast<uint32_t>(strideJ);
    outPacked.dDiv8 = static_cast<uint32_t>(d / 8);
    outPacked.mode = TOE_PRECISION_ULTRA;
    return true;
}

bool FIRFilterEngine::preparePackedBalanced(
    const std::vector<BalancedCoeff>& coeffs,
    PackedCoeffsGpu& outPacked,
    std::wstring& errorMsg)
{
    int tapNum = static_cast<int>(coeffs.size());
    if (tapNum < 17 || ((tapNum - 1) % 16) != 0) {
        errorMsg = toe_l10n::tr(L"Invalid tap count", L"タップ数が不正です");
        return false;
    }
    int d = (tapNum - 1) / 2;
    size_t strideJ = static_cast<size_t>((tapNum - 2) / 8 + 1);

    std::vector<BalancedCoeff> hostPacked(7 * strideJ, BalancedCoeff{ 0, 0.0f });
    for (int p = 1; p <= 7; ++p) {
        size_t phaseOffset = static_cast<size_t>(p - 1) * strideJ;
        for (size_t j = 0; j < strideJ; ++j) {
            int idx = static_cast<int>(8 * j + p);
            if (idx < tapNum) {
                hostPacked[phaseOffset + j] = coeffs[static_cast<size_t>(idx)];
            }
        }
    }

    cudaError_t err = outPacked.packedBalanced.allocate(hostPacked.size());
    if (err != cudaSuccess) {
        errorMsg = formatCudaError(toe_l10n::tr(L"Failed to allocate GPU balanced coefficient buffer", L"バランス係数GPUバッファの確保に失敗しました"), err);
        return false;
    }
    err = outPacked.centerBalanced.allocate(1);
    if (err != cudaSuccess) {
        errorMsg = formatCudaError(toe_l10n::tr(L"Failed to allocate GPU center coefficient buffer", L"中心係数GPUバッファの確保に失敗しました"), err);
        return false;
    }

    err = cudaMemcpy(outPacked.packedBalanced.get(), hostPacked.data(), outPacked.packedBalanced.bytes(), cudaMemcpyHostToDevice);
    if (err == cudaSuccess) {
        err = cudaMemcpy(outPacked.centerBalanced.get(), &coeffs[static_cast<size_t>(d)], sizeof(BalancedCoeff), cudaMemcpyHostToDevice);
    }
    if (err != cudaSuccess) {
        errorMsg = formatCudaError(toe_l10n::tr(L"Failed to transfer balanced coefficients to GPU", L"バランス係数のGPU転送に失敗しました"), err);
        return false;
    }

    outPacked.strideJ = static_cast<uint32_t>(strideJ);
    outPacked.dDiv8 = static_cast<uint32_t>(d / 8);
    outPacked.mode = TOE_PRECISION_BALANCED;
    return true;
}

bool FIRFilterEngine::prepareNTTFilter(
    int tapNum,
    int32_t windowType,
    size_t origFrames,
    NTTFilterDataGpu& outData,
    volatile int32_t* cancelFlag,
    std::wstring& errorMsg)
{
    if (isCancelled(cancelFlag)) {
        errorMsg = toe_l10n::tr(L"Processing cancelled", L"処理がキャンセルされました");
        return false;
    }
    uint32_t nttLenU32 = recommendedNTTLength(tapNum, origFrames);
    if (nttLenU32 == 0) {
        errorMsg = toe_l10n::tr(L"Failed to calculate NTT filter length", L"NTTフィルタ長の計算に失敗しました");
        return false;
    }
    int d = (tapNum - 1) / 2;
    uint32_t dDiv8 = static_cast<uint32_t>(d / 8);
    uint32_t strideJ = static_cast<uint32_t>((tapNum - 2) / 8 + 1);
    size_t nttLen = static_cast<size_t>(nttLenU32);

    std::vector<uint32_t> hostTwFwd(4 * nttLen, 0);
    std::vector<uint32_t> hostTwInv(4 * nttLen, 0);
    if (!fillNTTTwiddles(nttLenU32, hostTwFwd.data(), hostTwInv.data(), cancelFlag)) {
        errorMsg = isCancelled(cancelFlag)
            ? toe_l10n::tr(L"Processing cancelled", L"処理がキャンセルされました")
            : toe_l10n::tr(L"Failed to generate NTT twiddle factors", L"NTT回転因子の生成に失敗しました");
        return false;
    }

    std::vector<uint32_t> hostFilter(7 * 4 * nttLen, 0);
    if (!createFilterCoeffNTT(tapNum, windowType, nttLenU32, hostFilter.data(), cancelFlag)) {
        errorMsg = isCancelled(cancelFlag)
            ? toe_l10n::tr(L"Processing cancelled", L"処理がキャンセルされました")
            : toe_l10n::tr(L"Failed to generate NTT filter coefficients", L"NTTフィルタ係数の生成に失敗しました");
        return false;
    }

    if (isCancelled(cancelFlag)) {
        errorMsg = toe_l10n::tr(L"Processing cancelled", L"処理がキャンセルされました");
        return false;
    }

    cudaError_t err = outData.twFwd.allocate(hostTwFwd.size());
    if (err == cudaSuccess) err = outData.twInv.allocate(hostTwInv.size());
    if (err == cudaSuccess) err = outData.filterNTT.allocate(hostFilter.size());
    if (err != cudaSuccess) {
        errorMsg = formatCudaError(toe_l10n::tr(L"Failed to allocate GPU NTT filter buffer", L"NTTフィルタGPUバッファの確保に失敗しました"), err);
        return false;
    }

    err = cudaMemcpy(outData.twFwd.get(), hostTwFwd.data(), outData.twFwd.bytes(), cudaMemcpyHostToDevice);
    if (err == cudaSuccess) err = cudaMemcpy(outData.twInv.get(), hostTwInv.data(), outData.twInv.bytes(), cudaMemcpyHostToDevice);
    if (err == cudaSuccess) err = cudaMemcpy(outData.filterNTT.get(), hostFilter.data(), outData.filterNTT.bytes(), cudaMemcpyHostToDevice);
    if (err != cudaSuccess) {
        errorMsg = formatCudaError(toe_l10n::tr(L"Failed to transfer NTT filter to GPU", L"NTTフィルタのGPU転送に失敗しました"), err);
        return false;
    }

    err = cuda_fir::launchForwardNTT(outData.filterNTT.get(), outData.twFwd.get(), nttLenU32, 28u, stream_);
    if (err == cudaSuccess) err = cudaStreamSynchronize(stream_);
    if (err != cudaSuccess) {
        errorMsg = formatCudaError(toe_l10n::tr(L"Failed to execute forward NTT on filter", L"NTTフィルタ順変換の実行に失敗しました"), err);
        return false;
    }

    outData.nttLen = nttLenU32;
    outData.strideJ = strideJ;
    outData.dDiv8 = dDiv8;
    outData.windowType = windowType;
    return true;
}

bool FIRFilterEngine::applyFilterPacked(
    const std::vector<int16_t>& inputL,
    const std::vector<int16_t>* inputR,
    const PackedCoeffsGpu& packed,
    uint32_t segmentSize,
    bool isFloatOutput,
    std::vector<int32_t>& outL,
    std::vector<int32_t>& outR,
    const std::function<void(double)>& onProgress,
    volatile int32_t* cancelFlag,
    std::wstring& errorMsg)
{
    const bool isStereo = (inputR != nullptr);
    const size_t origFrames = inputL.size();
    if (origFrames == 0) {
        errorMsg = toe_l10n::tr(L"Input audio data is empty", L"入力データが空です");
        return false;
    }
    const size_t outputSize = origFrames * 8;
    const size_t paddingCount = static_cast<size_t>(packed.dDiv8);
    const size_t paddedCount = origFrames + paddingCount;

    outL.resize(outputSize);
    if (isStereo) outR.resize(outputSize);
    else outR.clear();

    CudaBuffer<int16_t> d_inL, d_inR;
    cudaError_t err = d_inL.allocate(paddedCount);
    if (err != cudaSuccess) {
        errorMsg = formatCudaError(toe_l10n::tr(L"Failed to allocate GPU input buffer (L)", L"入力GPUバッファ(L)の確保に失敗しました"), err);
        return false;
    }
    err = cudaMemcpy(d_inL.get(), inputL.data(), origFrames * sizeof(int16_t), cudaMemcpyHostToDevice);
    if (err == cudaSuccess && paddingCount > 0) {
        err = cudaMemset(d_inL.get() + origFrames, 0, paddingCount * sizeof(int16_t));
    }
    if (err != cudaSuccess) {
        errorMsg = formatCudaError(toe_l10n::tr(L"Failed to transfer input data (L) to GPU", L"入力データ(L)のGPU転送に失敗しました"), err);
        return false;
    }

    if (isStereo) {
        err = d_inR.allocate(paddedCount);
        if (err != cudaSuccess) {
            errorMsg = formatCudaError(toe_l10n::tr(L"Failed to allocate GPU input buffer (R)", L"入力GPUバッファ(R)の確保に失敗しました"), err);
            return false;
        }
        err = cudaMemcpy(d_inR.get(), inputR->data(), origFrames * sizeof(int16_t), cudaMemcpyHostToDevice);
        if (err == cudaSuccess && paddingCount > 0) {
            err = cudaMemset(d_inR.get() + origFrames, 0, paddingCount * sizeof(int16_t));
        }
        if (err != cudaSuccess) {
            errorMsg = formatCudaError(toe_l10n::tr(L"Failed to transfer input data (R) to GPU", L"入力データ(R)のGPU転送に失敗しました"), err);
            return false;
        }
    }

    // Split execution into chunks scaled by tap count to avoid WDDM TDR timeouts and conserve VRAM
    uint32_t chunkFrames = 32768u;
    if (packed.strideJ > 1024u) {
        chunkFrames = std::max(256u, std::min(32768u, (32768u * 1024u) / packed.strideJ));
        chunkFrames &= ~1u;
        if (chunkFrames < 2u) chunkFrames = 2u;
    }

    CudaBuffer<int32_t> d_outLChunk, d_outRChunk;
    err = d_outLChunk.allocate(static_cast<size_t>(chunkFrames) * 8u);
    if (err != cudaSuccess) {
        errorMsg = formatCudaError(toe_l10n::tr(L"Failed to allocate GPU output chunk buffer (L)", L"出力チャンクGPUバッファ(L)の確保に失敗しました"), err);
        return false;
    }
    if (isStereo) {
        err = d_outRChunk.allocate(static_cast<size_t>(chunkFrames) * 8u);
        if (err != cudaSuccess) {
            errorMsg = formatCudaError(toe_l10n::tr(L"Failed to allocate GPU output chunk buffer (R)", L"出力チャンクGPUバッファ(R)の確保に失敗しました"), err);
            return false;
        }
    }

    const uint32_t origFramesU32 = static_cast<uint32_t>(origFrames);
    const uint32_t paddedSizeU32 = static_cast<uint32_t>(paddedCount);
    const uint32_t isFloatU32 = isFloatOutput ? 1u : 0u;

    uint32_t startFrame = 0;
    while (startFrame < origFramesU32) {
        if (isCancelled(cancelFlag)) {
            errorMsg = toe_l10n::tr(L"Processing cancelled", L"処理がキャンセルされました");
            return false;
        }
        uint32_t currentChunkFrames = std::min(chunkFrames, origFramesU32 - startFrame);

        if (packed.mode == TOE_PRECISION_ULTRA) {
            if (isStereo) {
                err = cuda_fir::launchFirUltraPackedStereo(
                    d_inL.get(), d_inR.get(), packed.packedUltra.get(), packed.centerUltra.get(),
                    d_outLChunk.get(), d_outRChunk.get(),
                    packed.strideJ, packed.dDiv8, paddedSizeU32, origFramesU32,
                    startFrame, currentChunkFrames, segmentSize, isFloatU32, stream_);
            } else {
                err = cuda_fir::launchFirUltraPackedMono(
                    d_inL.get(), packed.packedUltra.get(), packed.centerUltra.get(),
                    d_outLChunk.get(),
                    packed.strideJ, packed.dDiv8, paddedSizeU32, origFramesU32,
                    startFrame, currentChunkFrames, segmentSize, isFloatU32, stream_);
            }
        } else {
            if (isStereo) {
                err = cuda_fir::launchFirBalancedPackedStereo(
                    d_inL.get(), d_inR.get(), packed.packedBalanced.get(), packed.centerBalanced.get(),
                    d_outLChunk.get(), d_outRChunk.get(),
                    packed.strideJ, packed.dDiv8, paddedSizeU32, origFramesU32,
                    startFrame, currentChunkFrames, segmentSize, isFloatU32, stream_);
            } else {
                err = cuda_fir::launchFirBalancedPackedMono(
                    d_inL.get(), packed.packedBalanced.get(), packed.centerBalanced.get(),
                    d_outLChunk.get(),
                    packed.strideJ, packed.dDiv8, paddedSizeU32, origFramesU32,
                    startFrame, currentChunkFrames, segmentSize, isFloatU32, stream_);
            }
        }

        if (err == cudaSuccess) {
            size_t copyBytes = static_cast<size_t>(currentChunkFrames) * 8u * sizeof(int32_t);
            err = cudaMemcpyAsync(outL.data() + static_cast<size_t>(startFrame) * 8u, d_outLChunk.get(), copyBytes, cudaMemcpyDeviceToHost, stream_);
            if (err == cudaSuccess && isStereo) {
                err = cudaMemcpyAsync(outR.data() + static_cast<size_t>(startFrame) * 8u, d_outRChunk.get(), copyBytes, cudaMemcpyDeviceToHost, stream_);
            }
        }
        if (err == cudaSuccess) {
            err = cudaStreamSynchronize(stream_);
        }
        if (err != cudaSuccess) {
            errorMsg = formatCudaError(toe_l10n::tr(L"CUDA FIR filter kernel execution error", L"CUDA FIRフィルタカーネル実行エラー"), err);
            return false;
        }

        startFrame += currentChunkFrames;
        if (onProgress) {
            onProgress(static_cast<double>(startFrame) / static_cast<double>(origFrames));
        }
    }
    return true;
}

bool FIRFilterEngine::applyFilterBlockSum(
    const std::vector<int16_t>& input,
    const std::vector<FilterCoeff>& coeffs,
    uint32_t segmentSize,
    bool isFloatOutput,
    std::vector<int32_t>& out,
    const std::function<void(double)>& onProgress,
    volatile int32_t* cancelFlag,
    std::wstring& errorMsg)
{
    const uint32_t numTaps = static_cast<uint32_t>(coeffs.size());
    const uint32_t inputSize = static_cast<uint32_t>(input.size());
    const uint32_t outputSize = inputSize * 8u;
    const size_t paddingCount = static_cast<size_t>((numTaps - 1u + 15u) / 16u);
    const size_t paddedCount = input.size() + paddingCount;

    out.resize(outputSize);

    CudaBuffer<int16_t> d_in;
    CudaBuffer<FilterCoeff> d_coeffs;
    CudaBuffer<int32_t> d_outChunk;
    const uint32_t chunkSize = 65536u;

    cudaError_t err = d_in.allocate(paddedCount);
    if (err == cudaSuccess) err = d_coeffs.allocate(coeffs.size());
    if (err == cudaSuccess) err = d_outChunk.allocate(chunkSize);
    if (err != cudaSuccess) {
        errorMsg = formatCudaError(toe_l10n::tr(L"Failed to allocate GPU buffer", L"GPUバッファの確保に失敗しました"), err);
        return false;
    }

    err = cudaMemcpy(d_in.get(), input.data(), input.size() * sizeof(int16_t), cudaMemcpyHostToDevice);
    if (err == cudaSuccess && paddingCount > 0) err = cudaMemset(d_in.get() + input.size(), 0, paddingCount * sizeof(int16_t));
    if (err == cudaSuccess) err = cudaMemcpy(d_coeffs.get(), coeffs.data(), coeffs.size() * sizeof(FilterCoeff), cudaMemcpyHostToDevice);
    if (err != cudaSuccess) {
        errorMsg = formatCudaError(toe_l10n::tr(L"GPU transfer failed", L"GPU転送に失敗しました"), err);
        return false;
    }

    uint32_t startOut = 0;
    while (startOut < outputSize) {
        if (isCancelled(cancelFlag)) {
            errorMsg = toe_l10n::tr(L"Processing cancelled", L"処理がキャンセルされました");
            return false;
        }
        uint32_t currentChunk = std::min(chunkSize, outputSize - startOut);
        err = cuda_fir::launchFirBlockSum(
            d_in.get(), d_coeffs.get(), d_outChunk.get(),
            numTaps, static_cast<uint32_t>(paddedCount), startOut, currentChunk,
            segmentSize, isFloatOutput ? 1u : 0u, stream_);
        if (err == cudaSuccess) {
            err = cudaMemcpyAsync(out.data() + startOut, d_outChunk.get(), currentChunk * sizeof(int32_t), cudaMemcpyDeviceToHost, stream_);
        }
        if (err == cudaSuccess) {
            err = cudaStreamSynchronize(stream_);
        }
        if (err != cudaSuccess) {
            errorMsg = formatCudaError(toe_l10n::tr(L"CUDA BlockSum kernel execution error", L"CUDA BlockSum カーネル実行エラー"), err);
            return false;
        }
        startOut += currentChunk;
        if (onProgress) {
            onProgress(static_cast<double>(startOut) / static_cast<double>(outputSize));
        }
    }
    return true;
}

bool FIRFilterEngine::applyFilterNTT(
    const std::vector<int32_t>& input,
    const NTTFilterDataGpu& nttData,
    bool isFloatOutput,
    std::vector<int32_t>& out,
    const std::function<void(double)>& onProgress,
    volatile int32_t* cancelFlag,
    std::wstring& errorMsg)
{
    const size_t origFrames = input.size();
    if (origFrames == 0) {
        errorMsg = toe_l10n::tr(L"Input audio data is empty", L"入力データが空です");
        return false;
    }

    const size_t L = static_cast<size_t>(nttData.nttLen);
    const size_t M = static_cast<size_t>(nttData.strideJ);
    const size_t B = L - M;
    const size_t outputSize = origFrames * 8;
    const size_t totalBlocks = (origFrames + B - 1) / B;
    const size_t maxBatchBlocks = std::max<size_t>(1, std::min<size_t>(totalBlocks, (static_cast<size_t>(1) << 19) / L));

    out.resize(outputSize);

    CudaBuffer<int32_t> d_in;
    CudaBuffer<uint32_t> d_inNTT;
    CudaBuffer<uint32_t> d_work;
    CudaBuffer<int32_t> d_outChunk;

    cudaError_t err = d_in.allocate(origFrames);
    if (err == cudaSuccess) err = d_inNTT.allocate(maxBatchBlocks * 4 * L);
    if (err == cudaSuccess) err = d_work.allocate(maxBatchBlocks * 28 * L);
    if (err == cudaSuccess) err = d_outChunk.allocate(maxBatchBlocks * B * 8);
    if (err != cudaSuccess) {
        errorMsg = formatCudaError(toe_l10n::tr(L"Failed to allocate GPU NTT work buffer", L"NTT 処理用 GPU バッファの確保に失敗しました"), err);
        return false;
    }

    err = cudaMemcpy(d_in.get(), input.data(), origFrames * sizeof(int32_t), cudaMemcpyHostToDevice);
    if (err != cudaSuccess) {
        errorMsg = formatCudaError(toe_l10n::tr(L"Failed to transfer NTT input data to GPU", L"NTT 入力データの GPU 転送に失敗しました"), err);
        return false;
    }

    const uint32_t nttLenU = nttData.nttLen;
    const uint32_t strideJU = nttData.strideJ;
    const uint32_t dDiv8U = nttData.dDiv8;
    const uint32_t origFramesU = static_cast<uint32_t>(origFrames);
    const uint32_t validPerBlockU = static_cast<uint32_t>(B);
    const uint32_t isFloatU = isFloatOutput ? 1u : 0u;

    size_t blockStart = 0;
    while (blockStart < totalBlocks) {
        if (isCancelled(cancelFlag)) {
            errorMsg = toe_l10n::tr(L"Processing cancelled", L"処理がキャンセルされました");
            return false;
        }

        const uint32_t batchBlocks = static_cast<uint32_t>(std::min(maxBatchBlocks, totalBlocks - blockStart));
        const uint32_t startFrameU = static_cast<uint32_t>(blockStart * B);
        const size_t framesInBatch = std::min<size_t>(static_cast<size_t>(batchBlocks) * B, origFrames - static_cast<size_t>(startFrameU));

        // 1. Load input blocks (Overlap-Save, across 4 primes)
        err = cuda_fir::launchNttLoadInput(
            d_in.get(), d_inNTT.get(), nttLenU, strideJU, dDiv8U, origFramesU, startFrameU, validPerBlockU, batchBlocks, stream_);

        // 2. Forward NTT of input (batchBlocks * 4 rows)
        if (err == cudaSuccess) {
            err = cuda_fir::launchForwardNTT(d_inNTT.get(), nttData.twFwd.get(), nttLenU, batchBlocks * 4u, stream_);
        }

        // 3. Frequency-domain pointwise multiplication (all 7 phases)
        if (err == cudaSuccess) {
            err = cuda_fir::launchNttPointwiseMul(d_inNTT.get(), nttData.filterNTT.get(), d_work.get(), nttLenU, batchBlocks, stream_);
        }

        // 4. Inverse NTT (batchBlocks * 28 rows)
        if (err == cudaSuccess) {
            err = cuda_fir::launchInverseNTT(d_work.get(), nttData.twInv.get(), nttLenU, batchBlocks * 28u, stream_);
        }

        // 5. 4-prime Garner CRT reconstruction + Phase 0 + final rounding
        if (err == cudaSuccess) {
            err = cuda_fir::launchNttCrtFinalize(
                d_in.get(), d_work.get(), d_outChunk.get(),
                nttLenU, strideJU, origFramesU, startFrameU, validPerBlockU, batchBlocks, isFloatU, stream_);
        }

        // Copy chunk output back to host memory
        if (err == cudaSuccess) {
            err = cudaMemcpyAsync(
                out.data() + static_cast<size_t>(startFrameU) * 8u,
                d_outChunk.get(),
                framesInBatch * 8u * sizeof(int32_t),
                cudaMemcpyDeviceToHost,
                stream_);
        }
        if (err == cudaSuccess) {
            err = cudaStreamSynchronize(stream_);
        }
        if (err != cudaSuccess) {
            errorMsg = formatCudaError(toe_l10n::tr(L"CUDA NTT filter kernel execution error", L"CUDA NTT フィルタカーネル実行エラー"), err);
            return false;
        }

        blockStart += batchBlocks;
        size_t doneFrames = std::min(origFrames, blockStart * B);
        if (onProgress) {
            onProgress(static_cast<double>(doneFrames) / static_cast<double>(origFrames));
        }
    }
    return true;
}
