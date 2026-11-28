//
//  TrueOversampleCore.cpp
//  TrueOversample
//
//  Copyright (c) 2026 AEAX
//  https://github.com/AEAX-Dev
//

#ifndef TRUE_OVERSAMPLE_ENGINE_EXPORTS
#define TRUE_OVERSAMPLE_ENGINE_EXPORTS
#endif
#include "TrueOversampleAPI.h"
#include "FIRFilterEngine.h"
#include "FIRFilterCpuNTT.h"
#include "Localization.h"
#include "WavAudioIO.h"

#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <Windows.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <cwctype>
#include <deque>
#include <filesystem>
#include <iomanip>
#include <memory>
#include <set>
#include <sstream>
#include <string>
#include <vector>

namespace fs = std::filesystem;

namespace {

std::wstring utf8OrAsciiToWide(const char* s) {
    if (!s || !s[0]) return L"";
    int needed = MultiByteToWideChar(CP_UTF8, 0, s, -1, nullptr, 0);
    if (needed <= 1) return L"";
    std::wstring res(static_cast<size_t>(needed - 1), L'\0');
    MultiByteToWideChar(CP_UTF8, 0, s, -1, &res[0], needed);
    return res;
}

void copyWideString(wchar_t* dst, int32_t dstChars, const std::wstring& src) {
    if (!dst || dstChars <= 0) return;
    size_t maxCopy = static_cast<size_t>(dstChars - 1);
    size_t len = std::min(maxCopy, src.size());
    if (len > 0) {
        std::wmemcpy(dst, src.data(), len);
    }
    dst[len] = L'\0';
}

std::wstring toLowerCopy(const std::wstring& s) {
    std::wstring out = s;
    std::transform(out.begin(), out.end(), out.begin(), [](wchar_t ch) {
        return static_cast<wchar_t>(std::towlower(ch));
    });
    return out;
}

std::wstring makeUniqueOutputPath(
    const fs::path& inputPath,
    const fs::path& outputDir,
    std::set<std::wstring>& usedLowerPaths)
{
    std::wstring stem = inputPath.stem().wstring();
    fs::path candidate = outputDir / (stem + L"_x8.wav");
    std::wstring key = toLowerCopy(candidate.lexically_normal().wstring());
    int suffix = 2;
    while (usedLowerPaths.count(key) > 0) {
        candidate = outputDir / (stem + L"_x8_" + std::to_wstring(suffix) + L".wav");
        key = toLowerCopy(candidate.lexically_normal().wstring());
        ++suffix;
    }
    usedLowerPaths.insert(key);
    return candidate.wstring();
}

inline bool isCancelled(volatile int32_t* cancelFlag) {
    return cancelFlag != nullptr && (*cancelFlag != 0);
}

std::wstring windowShortName(int32_t windowType) {
    switch (windowType) {
    case TOE_WINDOW_KAISER15:
        return toe_l10n::tr(L"Kaiser \u03B2=15.0", L"カイザー窓 \u03B2=15.0");
    case TOE_WINDOW_KAISER18:
        return toe_l10n::tr(L"Kaiser \u03B2=18.0", L"カイザー窓 \u03B2=18.0");
    case TOE_WINDOW_KAISER22:
        return toe_l10n::tr(L"Kaiser \u03B2=22.0", L"カイザー窓 \u03B2=22.0");
    default:
        return toe_l10n::tr(L"Hann", L"ハン窓");
    }
}

std::wstring formatSampleRateLabel(uint32_t rate) {
    std::wostringstream oss;
    if (rate % 1000u == 0u) {
        oss << (rate / 1000u) << L"kHz";
    } else if (rate % 100u == 0u) {
        oss << std::fixed << std::setprecision(1) << (static_cast<double>(rate) / 1000.0) << L"kHz";
    } else if (rate % 10u == 0u) {
        oss << std::fixed << std::setprecision(2) << (static_cast<double>(rate) / 1000.0) << L"kHz";
    } else if (rate >= 1000u) {
        oss << std::fixed << std::setprecision(3) << (static_cast<double>(rate) / 1000.0) << L"kHz";
    } else {
        oss << rate << L"Hz";
    }
    return oss.str();
}

std::vector<std::vector<int32_t>> collectAdjacentPadding(
    const std::vector<std::wstring>& allInputPaths,
    size_t currentIndex,
    bool fromPrevious,
    size_t padFrames,
    uint32_t sampleRate,
    uint16_t channels,
    volatile int32_t* cancelFlag)
{
    std::vector<std::vector<int32_t>> empty(channels);
    if (padFrames == 0 || channels == 0 || isCancelled(cancelFlag)) return empty;

    std::vector<std::vector<std::vector<int32_t>>> segments;
    size_t needed = padFrames;
    int64_t idx = fromPrevious ? (static_cast<int64_t>(currentIndex) - 1) : (static_cast<int64_t>(currentIndex) + 1);

    while (needed > 0 && idx >= 0 && idx < static_cast<int64_t>(allInputPaths.size())) {
        if (isCancelled(cancelFlag)) return empty;
        std::vector<std::vector<int32_t>> slice;
        if (!readWavEdgeFrames(allInputPaths[static_cast<size_t>(idx)], fromPrevious, needed, sampleRate, channels, slice)) {
            break;
        }
        if (slice.empty() || slice[0].empty()) break;
        size_t readCount = slice[0].size();
        segments.push_back(std::move(slice));
        needed = (readCount >= needed) ? 0 : (needed - readCount);
        idx += fromPrevious ? -1 : 1;
    }

    if (segments.empty() || isCancelled(cancelFlag)) return empty;
    if (fromPrevious) {
        std::reverse(segments.begin(), segments.end());
    }

    size_t totalCollected = 0;
    for (const auto& seg : segments) totalCollected += seg[0].size();

    std::vector<std::vector<int32_t>> combined(channels);
    for (uint16_t c = 0; c < channels; ++c) {
        combined[c].reserve(totalCollected);
        for (const auto& seg : segments) {
            combined[c].insert(combined[c].end(), seg[c].begin(), seg[c].end());
        }
    }
    return combined;
}

// ============================================================================
// Single File Processing Helper
// ============================================================================

bool processOneFile(
    int32_t fileIndex,
    int32_t totalFiles,
    const std::wstring& inputPath,
    const std::wstring& outputPath,
    const std::vector<std::wstring>& allInputPaths,
    const ToeBatchOptions& opts,
    FIRFilterEngine* gpuEngine,
    FIRFilterCpuNTT* cpuEngine,
    const std::vector<FilterCoeff>& ultraCoeffs,
    const PackedCoeffsGpu* packedCoeffs,
    std::unique_ptr<NTTFilterDataGpu>& cachedNTT,
    std::unique_ptr<NTTFilterDataCpu>& cachedCpuNTT,
    ToeStatusCallback onStatus,
    ToeFileStatusCallback onFileStatus,
    volatile int32_t* cancelFlag,
    void* userData,
    std::wstring& errorMsg)
{
    const std::wstring fileName = fs::path(inputPath).filename().wstring();
    std::wstring fileLabel = L"[" + std::to_wstring(fileIndex + 1) + L"/" + std::to_wstring(totalFiles) + L"] " + fileName;

    auto emitStatus = [&](const std::wstring& msg, const std::wstring& speed, double overallProg) {
        if (onStatus) onStatus(msg.c_str(), speed.c_str(), overallProg, userData);
    };
    auto emitFile = [&](ToeFileState st, double prog, const std::wstring& detail) {
        if (onFileStatus) onFileStatus(fileIndex, static_cast<int32_t>(st), prog, detail.c_str(), userData);
    };

    emitFile(TOE_FILE_PROCESSING, 0.0, L"");
    emitStatus(
        toe_l10n::isJapaneseUI()
            ? (fileLabel + L" を読み込み中...")
            : (L"Loading " + fileLabel + L"..."),
        L"", static_cast<double>(fileIndex) / totalFiles);

    WavAudioData audio;
    if (!readWavFileAsInt32(inputPath, audio, errorMsg)) {
        return false;
    }
    if (isCancelled(cancelFlag)) {
        errorMsg = toe_l10n::tr(L"Processing cancelled", L"処理がキャンセルされました");
        return false;
    }

    const bool usesNTT = (opts.precisionMode == TOE_PRECISION_DEFAULT || opts.precisionMode == TOE_PRECISION_COMPATIBLE);
    const bool useCpuBackend = (opts.precisionMode == TOE_PRECISION_COMPATIBLE);

    const bool fileRequiresNTT = (audio.formatTag == 3)
        || (audio.bitsPerSample > 16)
        || (audio.validBitsPerSample > 16);
    if (fileRequiresNTT && !usesNTT) {
        errorMsg = toe_l10n::tr(
            L"24-bit / 32-bit WAV files can only be processed in NTT mode (Default / Compatible)",
            L"24bit / 32bit WAVファイルは NTT モード (Default / Compatible) でのみ処理できます");
        return false;
    }

    const uint16_t channels = audio.channels;
    const size_t origFileFrames = static_cast<size_t>(audio.frameCount);
    const uint64_t targetSampleRate64 = static_cast<uint64_t>(std::llround(static_cast<double>(audio.sampleRate) * 8.0));
    const uint64_t byteRate64 = targetSampleRate64 * static_cast<uint64_t>(channels) * 4ULL;
    if (targetSampleRate64 == 0 || targetSampleRate64 > UINT32_MAX || byteRate64 > UINT32_MAX) {
        errorMsg = toe_l10n::tr(
            L"Output sample rate exceeds the WAV format limit",
            L"出力サンプリング周波数がWAV形式の上限を超えています");
        return false;
    }
    const uint32_t targetSampleRate = static_cast<uint32_t>(targetSampleRate64);
    size_t leftPadCount = 0;

    std::vector<std::vector<int32_t>> filterInputs32 = std::move(audio.channelSamples);
    if (opts.useAdjacentTrackPadding != 0 && totalFiles > 1) {
        size_t padFrames = static_cast<size_t>((opts.tapCount - 1) / 16);
        auto leftPad = collectAdjacentPadding(allInputPaths, static_cast<size_t>(fileIndex), true, padFrames, audio.sampleRate, channels, cancelFlag);
        if (isCancelled(cancelFlag)) {
            errorMsg = toe_l10n::tr(L"Processing cancelled", L"処理がキャンセルされました");
            return false;
        }
        auto rightPad = collectAdjacentPadding(allInputPaths, static_cast<size_t>(fileIndex), false, padFrames, audio.sampleRate, channels, cancelFlag);
        if (isCancelled(cancelFlag)) {
            errorMsg = toe_l10n::tr(L"Processing cancelled", L"処理がキャンセルされました");
            return false;
        }

        leftPadCount = leftPad.empty() ? 0 : leftPad[0].size();
        size_t rightPadCount = rightPad.empty() ? 0 : rightPad[0].size();
        if (leftPadCount > 0 || rightPadCount > 0) {
            std::vector<std::vector<int32_t>> combined(channels);
            for (uint16_t c = 0; c < channels; ++c) {
                combined[c].reserve(leftPadCount + origFileFrames + rightPadCount);
                if (leftPadCount > 0) combined[c].insert(combined[c].end(), leftPad[c].begin(), leftPad[c].end());
                combined[c].insert(combined[c].end(), filterInputs32[c].begin(), filterInputs32[c].end());
                if (rightPadCount > 0) combined[c].insert(combined[c].end(), rightPad[c].begin(), rightPad[c].end());
            }
            filterInputs32 = std::move(combined);
        }
    }

    const size_t filterFrameCount = filterInputs32[0].size();
    const double durationSec = static_cast<double>(filterFrameCount) / static_cast<double>(audio.sampleRate);

    // NTT mode (Default / Compatible): prepare NTT filter (reused when nttLen and windowType match)
    if (usesNTT) {
        uint32_t neededLen = FIRFilterEngine::recommendedNTTLength(opts.tapCount, filterFrameCount);
        if (neededLen == 0) {
            errorMsg = toe_l10n::tr(L"Failed to calculate NTT filter length", L"NTTフィルタ長の計算に失敗しました");
            return false;
        }
        if (useCpuBackend) {
            if (!cachedCpuNTT || cachedCpuNTT->nttLen != neededLen || cachedCpuNTT->windowType != opts.windowType) {
                cachedCpuNTT.reset();
                std::wstring prepMsg = toe_l10n::isJapaneseUI()
                    ? (fileLabel + L" 用 CPU NTTフィルタを準備中... (" + windowShortName(opts.windowType)
                        + L" / タップ数: " + std::to_wstring(opts.tapCount) + L")")
                    : (L"Preparing CPU NTT filter for " + fileLabel + L"... (" + windowShortName(opts.windowType)
                        + L" / Taps: " + std::to_wstring(opts.tapCount) + L")");
                emitStatus(prepMsg, L"", static_cast<double>(fileIndex) / totalFiles);
                auto prepared = std::make_unique<NTTFilterDataCpu>();
                if (!cpuEngine || !cpuEngine->prepareNTTFilter(opts.tapCount, opts.windowType, filterFrameCount, *prepared, cancelFlag, errorMsg)) {
                    return false;
                }
                cachedCpuNTT = std::move(prepared);
            }
        } else {
            if (!cachedNTT || cachedNTT->nttLen != neededLen || cachedNTT->windowType != opts.windowType) {
                cachedNTT.reset(); // Release old GPU buffers before allocating replacements
                std::wstring prepMsg = toe_l10n::isJapaneseUI()
                    ? (fileLabel + L" 用 NTTフィルタを準備中... (" + windowShortName(opts.windowType)
                        + L" / タップ数: " + std::to_wstring(opts.tapCount) + L")")
                    : (L"Preparing NTT filter for " + fileLabel + L"... (" + windowShortName(opts.windowType)
                        + L" / Taps: " + std::to_wstring(opts.tapCount) + L")");
                emitStatus(prepMsg, L"", static_cast<double>(fileIndex) / totalFiles);
                auto prepared = std::make_unique<NTTFilterDataGpu>();
                if (!gpuEngine || !gpuEngine->prepareNTTFilter(opts.tapCount, opts.windowType, filterFrameCount, *prepared, cancelFlag, errorMsg)) {
                    return false;
                }
                cachedNTT = std::move(prepared);
            }
        }
    }

    // Apply filter and track progress/realtime speed multiplier
    using Clock = std::chrono::steady_clock;
    auto filterStart = Clock::now();
    std::deque<std::pair<Clock::time_point, double>> progressHistory;
    progressHistory.emplace_back(filterStart, 0.0);
    double lastReportedProgress = -1.0;

    std::wstring filteringMsg = toe_l10n::isJapaneseUI()
        ? (fileLabel + L" フィルタ適用中 ("
            + formatSampleRateLabel(targetSampleRate) + L" / 全" + std::to_wstring(channels) + L"ch)...")
        : (L"Filtering " + fileLabel + L" ("
            + formatSampleRateLabel(targetSampleRate) + L" / " + std::to_wstring(channels) + L" ch)...");
    emitStatus(filteringMsg, L"", static_cast<double>(fileIndex) / totalFiles);

    auto reportFilterProgress = [&](double normalizedProgress) {
        if ((normalizedProgress - lastReportedProgress) < 0.01 && normalizedProgress < 1.0) {
            return;
        }
        lastReportedProgress = normalizedProgress;

        double fileProgress = normalizedProgress * 0.99;
        double overallProgress = (static_cast<double>(fileIndex) + fileProgress) / static_cast<double>(totalFiles);

        auto now = Clock::now();
        progressHistory.emplace_back(now, fileProgress);

        auto cutoff = now - std::chrono::milliseconds(3300);
        std::pair<Clock::time_point, double> boundary{};
        bool hasBoundary = false;
        while (!progressHistory.empty() && progressHistory.front().first < cutoff) {
            boundary = progressHistory.front();
            hasBoundary = true;
            progressHistory.pop_front();
        }
        if (hasBoundary) {
            progressHistory.push_front(boundary);
        }

        double elapsedSec = std::chrono::duration<double>(now - filterStart).count();
        std::wstring speedStr;
        if (elapsedSec >= 3.0) {
            double speed = 0.0;
            if (progressHistory.size() >= 2) {
                const auto& first = progressHistory.front();
                const auto& last = progressHistory.back();
                double dt = std::chrono::duration<double>(last.first - first.first).count();
                double dp = last.second - first.second;
                if (dt > 0.0) speed = (dp * durationSec) / dt;
            } else if (elapsedSec > 0.0) {
                speed = (fileProgress * durationSec) / elapsedSec;
            }
            std::wostringstream oss;
            oss << std::fixed << std::setprecision(2) << speed << L"x";
            speedStr = oss.str();
        }

        emitFile(TOE_FILE_PROCESSING, fileProgress, L"");
        emitStatus(filteringMsg, speedStr, overallProgress);
    };

    std::vector<std::vector<int32_t>> outputChannels(channels);
    const bool isFloat = (opts.isFloatOutput != 0);

    if (usesNTT) {
        for (uint16_t c = 0; c < channels; ++c) {
            auto chProgress = [&](double p) {
                double combined = (static_cast<double>(c) + p) / static_cast<double>(channels);
                reportFilterProgress(combined);
            };
            if (useCpuBackend) {
                if (!cpuEngine || !cpuEngine->applyFilterNTT(filterInputs32[c], *cachedCpuNTT, isFloat, outputChannels[c], chProgress, cancelFlag, errorMsg)) {
                    return false;
                }
            } else {
                if (!gpuEngine || !gpuEngine->applyFilterNTT(filterInputs32[c], *cachedNTT, isFloat, outputChannels[c], chProgress, cancelFlag, errorMsg)) {
                    return false;
                }
            }
        }
    } else {
        // Conventional mode is for <=16-bit PCM only (convert left-justified Int32 to Int16)
        std::vector<std::vector<int16_t>> filterInputs16(channels);
        for (uint16_t c = 0; c < channels; ++c) {
            filterInputs16[c].resize(filterFrameCount);
            const int32_t* src = filterInputs32[c].data();
            int16_t* dst = filterInputs16[c].data();
            for (size_t i = 0; i < filterFrameCount; ++i) {
                dst[i] = static_cast<int16_t>(src[i] >> 16);
            }
        }
        filterInputs32.clear();

        if (packedCoeffs != nullptr) {
            uint16_t ch = 0;
            while (ch < channels) {
                uint16_t cL = ch;
                bool hasR = (ch + 1 < channels);
                uint16_t groupCount = hasR ? 2 : 1;
                const std::vector<int16_t>* inRPtr = hasR ? &filterInputs16[cL + 1] : nullptr;
                std::vector<int32_t> dummyR;
                std::vector<int32_t>& outRRef = hasR ? outputChannels[cL + 1] : dummyR;

                auto pairProgress = [&](double p) {
                    double combined = (static_cast<double>(cL) + p * static_cast<double>(groupCount)) / static_cast<double>(channels);
                    reportFilterProgress(combined);
                };
                if (!gpuEngine || !gpuEngine->applyFilterPacked(
                        filterInputs16[cL], inRPtr, *packedCoeffs,
                        static_cast<uint32_t>(opts.segmentSize), isFloat,
                        outputChannels[cL], outRRef, pairProgress, cancelFlag, errorMsg)) {
                    return false;
                }
                ch += groupCount;
            }
        } else {
            for (uint16_t c = 0; c < channels; ++c) {
                auto chProgress = [&](double p) {
                    double combined = (static_cast<double>(c) + p) / static_cast<double>(channels);
                    reportFilterProgress(combined);
                };
                if (!gpuEngine || !gpuEngine->applyFilterBlockSum(
                        filterInputs16[c], ultraCoeffs, static_cast<uint32_t>(opts.segmentSize), isFloat,
                        outputChannels[c], chProgress, cancelFlag, errorMsg)) {
                    return false;
                }
            }
        }
    }

    // Write output WAV file
    emitFile(TOE_FILE_PROCESSING, 0.99, L"");
    emitStatus(
        toe_l10n::isJapaneseUI()
            ? (fileLabel + L" を保存中...")
            : (L"Saving " + fileLabel + L"..."),
        L"", (static_cast<double>(fileIndex) + 0.99) / static_cast<double>(totalFiles));

    if (!writeOversampledWav(outputPath, outputChannels, leftPadCount * 8, origFileFrames * 8, targetSampleRate, isFloat, errorMsg)) {
        return false;
    }

    return true;
}

} // namespace

// ============================================================================
// Exported C API
// ============================================================================

extern "C" {

TOE_API void __stdcall ToeSetLanguage(int32_t language) {
    toe_l10n::setLanguage(language);
}

TOE_API int32_t __stdcall ToeGetGpuInfo(wchar_t* outBuffer, int32_t bufferChars) {
    int count = 0;
    cudaError_t err = cudaGetDeviceCount(&count);
    if (err != cudaSuccess || count <= 0) {
        std::wstring msg = std::wstring(toe_l10n::tr(L"CUDA GPU not found (", L"CUDA GPU 未検出 ("))
            + utf8OrAsciiToWide(cudaGetErrorString(err)) + L")";
        copyWideString(outBuffer, bufferChars, msg);
        return 0;
    }
    cudaDeviceProp prop{};
    err = cudaGetDeviceProperties(&prop, 0);
    if (err != cudaSuccess) {
        copyWideString(outBuffer, bufferChars, toe_l10n::tr(L"Failed to query CUDA GPU info", L"CUDA GPU 情報取得失敗"));
        return 0;
    }
    int vramMB = static_cast<int>(prop.totalGlobalMem / (1024ULL * 1024ULL));
    std::wostringstream oss;
    oss << utf8OrAsciiToWide(prop.name) << L" (CUDA sm_" << prop.major << prop.minor << L", " << vramMB << L" MB)";
    copyWideString(outBuffer, bufferChars, oss.str());
    return 1;
}

TOE_API int32_t __stdcall ToeGetCpuInfo(wchar_t* outBuffer, int32_t bufferChars) {
    copyWideString(outBuffer, bufferChars, cpu_ntt::queryCpuInfoText());
    return cpu_ntt::supportsAvx2() ? 2 : 1;
}

TOE_API int32_t __stdcall ToeProbeWavFormat(const wchar_t* inputPath, ToeWavFormatInfo* outInfo) {
    if (!inputPath || !outInfo) return 0;
    std::memset(outInfo, 0, sizeof(ToeWavFormatInfo));
    WavHeaderInfo info;
    std::wstring dummyErr;
    if (!readWavHeader(inputPath, info, dummyErr)) {
        return 0;
    }
    outInfo->sampleRate = info.sampleRate;
    outInfo->channels = info.channels;
    outInfo->bitsPerSample = (info.validBitsPerSample > 0) ? info.validBitsPerSample : info.bitsPerSample;
    outInfo->isFloatPcm = (info.formatTag == 3) ? 1 : 0;
    outInfo->totalFrames = info.totalFrames;
    return 1;
}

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
    int32_t summaryChars)
{
    if (!inputPaths || fileCount <= 0 || !outputDir || !options) {
        copyWideString(outSummaryMessage, summaryChars, toe_l10n::tr(L"Error: Invalid parameters", L"エラー: パラメータが不正です"));
        return -1;
    }

    std::vector<std::wstring> paths;
    paths.reserve(static_cast<size_t>(fileCount));
    for (int32_t i = 0; i < fileCount; ++i) {
        paths.emplace_back(inputPaths[i] ? inputPaths[i] : L"");
    }

    fs::path outDirPath(outputDir);
    std::error_code ec;
    fs::create_directories(outDirPath, ec);
    if (ec) {
        copyWideString(outSummaryMessage, summaryChars, toe_l10n::tr(L"Error: Failed to create output folder", L"エラー: 出力先フォルダを作成できませんでした"));
        return -1;
    }

    const bool usesNTT = (options->precisionMode == TOE_PRECISION_DEFAULT || options->precisionMode == TOE_PRECISION_COMPATIBLE);
    const bool useCpuBackend = (options->precisionMode == TOE_PRECISION_COMPATIBLE);

    std::unique_ptr<FIRFilterEngine> gpuEngine;
    std::unique_ptr<FIRFilterCpuNTT> cpuEngine;
    if (useCpuBackend) {
        if (onStatus) onStatus(toe_l10n::tr(L"Initializing CPU NTT filter engine...", L"CPU NTT フィルタエンジンを初期化中..."), L"", 0.0, userData);
        cpuEngine = std::make_unique<FIRFilterCpuNTT>();
    } else {
        if (onStatus) onStatus(toe_l10n::tr(L"Initializing GPU filter engine...", L"GPUフィルタエンジンを初期化中..."), L"", 0.0, userData);
        gpuEngine = std::make_unique<FIRFilterEngine>();
        std::wstring initErr;
        if (!gpuEngine->initialize(initErr)) {
            copyWideString(outSummaryMessage, summaryChars, std::wstring(toe_l10n::tr(L"Error: ", L"エラー: ")) + initErr);
            return -1;
        }
    }

    std::vector<FilterCoeff> conventionalCoeffs;
    std::unique_ptr<PackedCoeffsGpu> packedCoeffs;
    std::unique_ptr<NTTFilterDataGpu> cachedNTT;
    std::unique_ptr<NTTFilterDataCpu> cachedCpuNTT;

    if (!usesNTT) {
        std::wstring msg = toe_l10n::isJapaneseUI()
            ? (L"FIRフィルタ係数を生成中... (" + windowShortName(options->windowType)
                + L" / タップ数: " + std::to_wstring(options->tapCount) + L")")
            : (L"Generating FIR filter coefficients... (" + windowShortName(options->windowType)
                + L" / Taps: " + std::to_wstring(options->tapCount) + L")");
        if (onStatus) onStatus(msg.c_str(), L"", 0.0, userData);

        conventionalCoeffs.resize(static_cast<size_t>(options->tapCount));
        if (!createFilterCoeff(options->tapCount, options->windowType, conventionalCoeffs.data(), cancelFlag)) {
            copyWideString(outSummaryMessage, summaryChars, toe_l10n::tr(L"Processing cancelled", L"処理を中止しました"));
            return -2;
        }
        auto packed = std::make_unique<PackedCoeffsGpu>();
        std::wstring packErr;
        if (gpuEngine->preparePackedConventional(conventionalCoeffs, *packed, packErr)) {
            packedCoeffs = std::move(packed);
        }
    }

    std::set<std::wstring> usedOutputPaths;
    int32_t successCount = 0;
    int32_t failCount = 0;
    std::wstring lastSavedName;

    auto formatCancelSummary = [&]() -> std::wstring {
        if (toe_l10n::isJapaneseUI()) {
            if (successCount == 0 && failCount == 0) {
                return L"処理を中止しました";
            } else if (failCount == 0) {
                return L"処理を中止しました (完了: " + std::to_wstring(successCount) + L"件)";
            } else {
                return L"処理を中止しました (完了: " + std::to_wstring(successCount)
                    + L"件 / エラー: " + std::to_wstring(failCount) + L"件)";
            }
        } else {
            if (successCount == 0 && failCount == 0) {
                return L"Processing cancelled";
            } else if (failCount == 0) {
                return L"Processing cancelled (Completed: " + std::to_wstring(successCount) + L")";
            } else {
                return L"Processing cancelled (Completed: " + std::to_wstring(successCount)
                    + L" / Errors: " + std::to_wstring(failCount) + L")";
            }
        }
    };

    for (int32_t i = 0; i < fileCount; ++i) {
        if (isCancelled(cancelFlag)) {
            copyWideString(outSummaryMessage, summaryChars, formatCancelSummary());
            return -2;
        }

        std::wstring outPath = makeUniqueOutputPath(fs::path(paths[static_cast<size_t>(i)]), outDirPath, usedOutputPaths);
        std::wstring outName = fs::path(outPath).filename().wstring();
        std::wstring errMsg;

        bool ok = processOneFile(
            i, fileCount, paths[static_cast<size_t>(i)], outPath, paths,
            *options, gpuEngine.get(), cpuEngine.get(), conventionalCoeffs, packedCoeffs.get(), cachedNTT, cachedCpuNTT,
            onStatus, onFileStatus, cancelFlag, userData, errMsg);

        if (ok) {
            ++successCount;
            lastSavedName = outName;
            if (onFileStatus) {
                onFileStatus(i, static_cast<int32_t>(TOE_FILE_COMPLETED), 1.0, outName.c_str(), userData);
            }
        } else {
            if (isCancelled(cancelFlag)) {
                if (onFileStatus) {
                    onFileStatus(i, static_cast<int32_t>(TOE_FILE_CANCELLED), 0.0, toe_l10n::tr(L"Processing cancelled", L"処理を中止しました"), userData);
                }
                copyWideString(outSummaryMessage, summaryChars, formatCancelSummary());
                return -2;
            }
            ++failCount;
            if (onFileStatus) {
                onFileStatus(i, static_cast<int32_t>(TOE_FILE_FAILED), 0.0, errMsg.c_str(), userData);
            }
        }

        double overall = static_cast<double>(i + 1) / static_cast<double>(fileCount);
        if (onStatus) onStatus(L"", L"", overall, userData);
    }

    std::wstring dirName = outDirPath.filename().wstring();
    if (dirName.empty()) dirName = outDirPath.wstring();

    std::wstring summary;
    if (toe_l10n::isJapaneseUI()) {
        if (failCount == 0) {
            if (fileCount == 1) {
                summary = L"処理完了! 保存先: " + dirName + L"/" + lastSavedName;
            } else {
                summary = L"処理完了! " + std::to_wstring(successCount) + L"件を " + dirName + L" に保存しました";
            }
        } else {
            summary = L"処理完了 (成功: " + std::to_wstring(successCount) + L"件 / エラー: " + std::to_wstring(failCount) + L"件)";
        }
    } else {
        if (failCount == 0) {
            if (fileCount == 1) {
                summary = L"Done! Saved to: " + dirName + L"/" + lastSavedName;
            } else {
                summary = L"Done! Saved " + std::to_wstring(successCount) + L" file(s) to " + dirName;
            }
        } else {
            summary = L"Done (Succeeded: " + std::to_wstring(successCount) + L" / Errors: " + std::to_wstring(failCount) + L")";
        }
    }
    copyWideString(outSummaryMessage, summaryChars, summary);
    return failCount;
}

TOE_API int32_t __stdcall ToeProcessSingleFile(
    const wchar_t* inputPath,
    const wchar_t* outputPath,
    const ToeBatchOptions* options,
    ToeStatusCallback onStatus,
    void* userData,
    wchar_t* outErrorMessage,
    int32_t errorChars)
{
    if (!inputPath || !outputPath || !options) {
        copyWideString(outErrorMessage, errorChars, toe_l10n::tr(L"Invalid parameters", L"パラメータが不正です"));
        return -1;
    }

    const bool usesNTT = (options->precisionMode == TOE_PRECISION_DEFAULT || options->precisionMode == TOE_PRECISION_COMPATIBLE);
    const bool useCpuBackend = (options->precisionMode == TOE_PRECISION_COMPATIBLE);

    std::unique_ptr<FIRFilterEngine> gpuEngine;
    std::unique_ptr<FIRFilterCpuNTT> cpuEngine;
    std::wstring errMsg;
    if (useCpuBackend) {
        cpuEngine = std::make_unique<FIRFilterCpuNTT>();
    } else {
        gpuEngine = std::make_unique<FIRFilterEngine>();
        if (!gpuEngine->initialize(errMsg)) {
            copyWideString(outErrorMessage, errorChars, errMsg);
            return -1;
        }
    }

    std::vector<FilterCoeff> conventionalCoeffs;
    std::unique_ptr<PackedCoeffsGpu> packedCoeffs;
    std::unique_ptr<NTTFilterDataGpu> cachedNTT;
    std::unique_ptr<NTTFilterDataCpu> cachedCpuNTT;

    if (!usesNTT) {
        conventionalCoeffs.resize(static_cast<size_t>(options->tapCount));
        if (!createFilterCoeff(options->tapCount, options->windowType, conventionalCoeffs.data(), nullptr)) {
            copyWideString(outErrorMessage, errorChars, toe_l10n::tr(L"Failed to prepare filter coefficients", L"フィルタ係数の生成に失敗しました"));
            return -1;
        }
        auto packed = std::make_unique<PackedCoeffsGpu>();
        if (gpuEngine->preparePackedConventional(conventionalCoeffs, *packed, errMsg)) {
            packedCoeffs = std::move(packed);
        }
    }

    std::vector<std::wstring> singleList{ inputPath };
    bool ok = processOneFile(
        0, 1, inputPath, outputPath, singleList,
        *options, gpuEngine.get(), cpuEngine.get(), conventionalCoeffs, packedCoeffs.get(), cachedNTT, cachedCpuNTT,
        onStatus, nullptr, nullptr, userData, errMsg);
    if (!ok) {
        copyWideString(outErrorMessage, errorChars, errMsg);
        return 1;
    }
    copyWideString(outErrorMessage, errorChars, L"");
    return 0;
}

} // extern "C"
