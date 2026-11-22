//
//  FIRFilterKernel.cuh
//  TrueOversample
//
//  Copyright (c) 2026 AEAX
//  https://github.com/AEAX-Dev
//

#pragma once
#include <cstdint>
#include <cuda_runtime.h>
#include "FilterCoeffs.h"

namespace cuda_fir {

cudaError_t launchFirUltraPackedStereo(
    const int16_t* d_inputL,
    const int16_t* d_inputR,
    const FilterCoeff* d_coeffsPacked,
    const FilterCoeff* d_centerCoeff,
    int32_t* d_outLChunk,
    int32_t* d_outRChunk,
    uint32_t strideJ,
    uint32_t dDiv8,
    uint32_t paddedInputSize,
    uint32_t origFrames,
    uint32_t startFrame,
    uint32_t chunkFrames,
    uint32_t segmentSize,
    uint32_t isFloatOutput,
    cudaStream_t stream);

cudaError_t launchFirUltraPackedMono(
    const int16_t* d_inputL,
    const FilterCoeff* d_coeffsPacked,
    const FilterCoeff* d_centerCoeff,
    int32_t* d_outLChunk,
    uint32_t strideJ,
    uint32_t dDiv8,
    uint32_t paddedInputSize,
    uint32_t origFrames,
    uint32_t startFrame,
    uint32_t chunkFrames,
    uint32_t segmentSize,
    uint32_t isFloatOutput,
    cudaStream_t stream);

cudaError_t launchFirBalancedPackedStereo(
    const int16_t* d_inputL,
    const int16_t* d_inputR,
    const BalancedCoeff* d_coeffsPacked,
    const BalancedCoeff* d_centerCoeff,
    int32_t* d_outLChunk,
    int32_t* d_outRChunk,
    uint32_t strideJ,
    uint32_t dDiv8,
    uint32_t paddedInputSize,
    uint32_t origFrames,
    uint32_t startFrame,
    uint32_t chunkFrames,
    uint32_t segmentSize,
    uint32_t isFloatOutput,
    cudaStream_t stream);

cudaError_t launchFirBalancedPackedMono(
    const int16_t* d_inputL,
    const BalancedCoeff* d_coeffsPacked,
    const BalancedCoeff* d_centerCoeff,
    int32_t* d_outLChunk,
    uint32_t strideJ,
    uint32_t dDiv8,
    uint32_t paddedInputSize,
    uint32_t origFrames,
    uint32_t startFrame,
    uint32_t chunkFrames,
    uint32_t segmentSize,
    uint32_t isFloatOutput,
    cudaStream_t stream);

cudaError_t launchFirBlockSum(
    const int16_t* d_input,
    const FilterCoeff* d_coeffs,
    int32_t* d_outChunk,
    uint32_t numTaps,
    uint32_t paddedInputSize,
    uint32_t startOutputIndex,
    uint32_t chunkOutputs,
    uint32_t segmentSize,
    uint32_t isFloatOutput,
    cudaStream_t stream);

cudaError_t launchNttLoadInput(
    const int32_t* d_input,
    uint32_t* d_inNTT,
    uint32_t nttLen,
    uint32_t strideJ,
    uint32_t dDiv8,
    uint32_t origFrames,
    uint32_t startFrame,
    uint32_t validPerBlock,
    uint32_t batchBlocks,
    cudaStream_t stream);

cudaError_t launchForwardNTT(
    uint32_t* d_data,
    const uint32_t* d_twFwd,
    uint32_t nttLen,
    uint32_t numRows,
    cudaStream_t stream);

cudaError_t launchNttPointwiseMul(
    const uint32_t* d_inNTT,
    const uint32_t* d_filterNTT,
    uint32_t* d_work,
    uint32_t nttLen,
    uint32_t batchBlocks,
    cudaStream_t stream);

cudaError_t launchInverseNTT(
    uint32_t* d_data,
    const uint32_t* d_twInv,
    uint32_t nttLen,
    uint32_t numRows,
    cudaStream_t stream);

cudaError_t launchNttCrtFinalize(
    const int32_t* d_input,
    const uint32_t* d_work,
    int32_t* d_outChunk,
    uint32_t nttLen,
    uint32_t strideJ,
    uint32_t origFrames,
    uint32_t startFrame,
    uint32_t validPerBlock,
    uint32_t batchBlocks,
    uint32_t isFloatOutput,
    cudaStream_t stream);

} // namespace cuda_fir
