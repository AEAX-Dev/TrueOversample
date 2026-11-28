//
//  TrueOversampleAPI.h
//  TrueOversample
//
//  Copyright (c) 2026 AEAX
//  https://github.com/AEAX-Dev
//

#pragma once
#include <cstdint>

#ifdef TRUE_OVERSAMPLE_ENGINE_EXPORTS
#define TOE_API __declspec(dllexport)
#else
#define TOE_API __declspec(dllimport)
#endif

extern "C" {

enum ToePrecisionMode : int32_t {
    TOE_PRECISION_DEFAULT      = 0, // Default (Ultra precision, GPU, NTT)
    TOE_PRECISION_COMPATIBLE   = 1, // Compatible (Ultra precision, CPU, NTT)
    TOE_PRECISION_CONVENTIONAL = 2  // Conventional (High precision, GPU, Multiply-Accumulate)
};

enum ToeFilterWindowType : int32_t {
    TOE_WINDOW_HANN     = 0, // Hann window (default)
    TOE_WINDOW_KAISER15 = 1, // Kaiser window (beta = 15.0)
    TOE_WINDOW_KAISER18 = 2, // Kaiser window (beta = 18.0)
    TOE_WINDOW_KAISER22 = 3  // Kaiser window (beta = 22.0)
};

enum ToeLanguage : int32_t {
    TOE_LANG_SYSTEM   = 0,
    TOE_LANG_ENGLISH  = 1,
    TOE_LANG_JAPANESE = 2
};

enum ToeFileState : int32_t {
    TOE_FILE_PENDING    = 0,
    TOE_FILE_PROCESSING = 1,
    TOE_FILE_COMPLETED  = 2,
    TOE_FILE_FAILED     = 3,
    TOE_FILE_CANCELLED  = 4
};

struct ToeBatchOptions {
    int32_t tapCount;                // e.g., 65537
    int32_t segmentSize;             // e.g., 1024
    int32_t isFloatOutput;           // 0 = Int32, 1 = Float32
    int32_t precisionMode;           // ToePrecisionMode
    int32_t useAdjacentTrackPadding; // 0 = OFF, 1 = ON
    int32_t windowType;              // ToeFilterWindowType
};

struct ToeWavFormatInfo {
    uint32_t sampleRate;
    uint16_t channels;
    uint16_t bitsPerSample;
    int32_t  isFloatPcm;             // 0 = Linear PCM Int, 1 = IEEE Float
    uint64_t totalFrames;
};

typedef void(__stdcall* ToeStatusCallback)(
    const wchar_t* statusMessage,
    const wchar_t* speedMessage,
    double overallProgress,
    void* userData);

typedef void(__stdcall* ToeFileStatusCallback)(
    int32_t fileIndex,
    int32_t state,
    double fileProgress,
    const wchar_t* detail,
    void* userData);

// Sets UI language for native engine messages (ToeLanguage)
TOE_API void __stdcall ToeSetLanguage(int32_t language);

// Retrieves CUDA GPU information (1 = available, 0 = unavailable)
TOE_API int32_t __stdcall ToeGetGpuInfo(wchar_t* outBuffer, int32_t bufferChars);

// Retrieves CPU engine information (2 = AVX2 available, 1 = scalar only)
TOE_API int32_t __stdcall ToeGetCpuInfo(wchar_t* outBuffer, int32_t bufferChars);

// Probes WAV file format information (1 = success, 0 = failure)
TOE_API int32_t __stdcall ToeProbeWavFormat(const wchar_t* inputPath, ToeWavFormatInfo* outInfo);

// Executes batch 8x oversampling for multiple WAV files
// Returns: 0 = all succeeded, >0 = number of failed files, -1 = fatal error, -2 = cancelled
TOE_API int32_t __stdcall ToeProcessBatch(
    const wchar_t* const* inputPaths,
    int32_t fileCount,
    const wchar_t* outputDir,
    const ToeBatchOptions* options,
    ToeStatusCallback onStatus,
    ToeFileStatusCallback onFileStatus,
    volatile int32_t* cancelFlag,
    void* userData,
    wchar_t* outSummaryMessage,
    int32_t summaryChars);

// Processes a single WAV file to the specified output path (for tests and CLI)
TOE_API int32_t __stdcall ToeProcessSingleFile(
    const wchar_t* inputPath,
    const wchar_t* outputPath,
    const ToeBatchOptions* options,
    ToeStatusCallback onStatus,
    void* userData,
    wchar_t* outErrorMessage,
    int32_t errorChars);

} // extern "C"
