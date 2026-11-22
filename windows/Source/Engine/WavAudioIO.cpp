//
//  WavAudioIO.cpp
//  TrueOversample
//
//  Copyright (c) 2026 AEAX
//  https://github.com/AEAX-Dev
//

#include "WavAudioIO.h"
#include "Localization.h"

#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <Windows.h>
#include <algorithm>
#include <cmath>
#include <cstring>

namespace {

struct ScopedHandle {
    HANDLE h = INVALID_HANDLE_VALUE;
    explicit ScopedHandle(HANDLE handle) : h(handle) {}
    ~ScopedHandle() {
        if (h != INVALID_HANDLE_VALUE) {
            CloseHandle(h);
        }
    }
    ScopedHandle(const ScopedHandle&) = delete;
    ScopedHandle& operator=(const ScopedHandle&) = delete;
    bool valid() const { return h != INVALID_HANDLE_VALUE; }
};

bool seekExact(HANDLE h, uint64_t offset) {
    LARGE_INTEGER li;
    li.QuadPart = static_cast<LONGLONG>(offset);
    return SetFilePointerEx(h, li, nullptr, FILE_BEGIN) != FALSE;
}

bool readExact(HANDLE h, void* dst, size_t bytes) {
    uint8_t* ptr = static_cast<uint8_t*>(dst);
    size_t remaining = bytes;
    while (remaining > 0) {
        DWORD chunk = static_cast<DWORD>(std::min<size_t>(remaining, 64u * 1024u * 1024u));
        DWORD bytesRead = 0;
        if (!ReadFile(h, ptr, chunk, &bytesRead, nullptr) || bytesRead == 0) {
            return false;
        }
        ptr += bytesRead;
        remaining -= bytesRead;
    }
    return true;
}

bool writeExact(HANDLE h, const void* src, size_t bytes) {
    const uint8_t* ptr = static_cast<const uint8_t*>(src);
    size_t remaining = bytes;
    while (remaining > 0) {
        DWORD chunk = static_cast<DWORD>(std::min<size_t>(remaining, 64u * 1024u * 1024u));
        DWORD bytesWritten = 0;
        if (!WriteFile(h, ptr, chunk, &bytesWritten, nullptr) || bytesWritten != chunk) {
            return false;
        }
        ptr += bytesWritten;
        remaining -= bytesWritten;
    }
    return true;
}

inline uint16_t readU16LE(const uint8_t* p) {
    return static_cast<uint16_t>(p[0]) | (static_cast<uint16_t>(p[1]) << 8);
}

inline uint32_t readU32LE(const uint8_t* p) {
    return static_cast<uint32_t>(p[0])
        | (static_cast<uint32_t>(p[1]) << 8)
        | (static_cast<uint32_t>(p[2]) << 16)
        | (static_cast<uint32_t>(p[3]) << 24);
}

inline uint64_t readU64LE(const uint8_t* p) {
    return static_cast<uint64_t>(readU32LE(p)) | (static_cast<uint64_t>(readU32LE(p + 4)) << 32);
}

inline int32_t floatToInt32FullScale(double sample) {
    if (std::isnan(sample)) return 0;
    double scaled = sample * 2147483648.0;
    if (scaled <= -2147483648.0) return INT32_MIN;
    if (scaled >=  2147483647.0) return INT32_MAX;
    return static_cast<int32_t>(std::llround(scaled));
}

bool parseWavHeaderFromHandle(HANDLE h, WavHeaderInfo& info, std::wstring& errorMsg) {
    LARGE_INTEGER fileSizeLI{};
    if (!GetFileSizeEx(h, &fileSizeLI) || fileSizeLI.QuadPart < 44) {
        errorMsg = toe_l10n::tr(
            L"WAV file is too small or unreadable",
            L"WAVファイルが小さすぎるか読み取れません");
        return false;
    }
    const uint64_t fileSize = static_cast<uint64_t>(fileSizeLI.QuadPart);

    uint8_t top[12];
    if (!seekExact(h, 0) || !readExact(h, top, 12)) {
        errorMsg = toe_l10n::tr(
            L"Failed to read WAV header",
            L"WAVヘッダの読み込みに失敗しました");
        return false;
    }

    bool isRF64 = (std::memcmp(top, "RF64", 4) == 0);
    bool isRIFF = (std::memcmp(top, "RIFF", 4) == 0);
    if ((!isRIFF && !isRF64) || std::memcmp(top + 8, "WAVE", 4) != 0) {
        errorMsg = toe_l10n::tr(
            L"Not a valid WAV (RIFF/RF64) file",
            L"有効なWAV (RIFF/RF64) ファイルではありません");
        return false;
    }

    uint64_t pos = 12;
    bool foundFmt = false;
    bool foundData = false;
    bool hasDs64 = false;
    uint64_t ds64DataSize = 0;

    while (pos + 8 <= fileSize) {
        uint8_t chHdr[8];
        if (!seekExact(h, pos) || !readExact(h, chHdr, 8)) {
            break;
        }
        uint32_t chunkSize32 = readU32LE(chHdr + 4);
        uint64_t chunkDataStart = pos + 8;
        uint64_t chunkSize = chunkSize32;

        if (std::memcmp(chHdr, "ds64", 4) == 0 && chunkSize >= 28) {
            uint8_t ds[28];
            if (!readExact(h, ds, 28)) {
                errorMsg = toe_l10n::tr(
                    L"Failed to read RF64 ds64 chunk",
                    L"RF64 ds64 チャンクの読み込みに失敗しました");
                return false;
            }
            ds64DataSize = readU64LE(ds + 8);
            hasDs64 = true;
        } else if (std::memcmp(chHdr, "fmt ", 4) == 0 && chunkSize >= 16) {
            size_t readLen = static_cast<size_t>(std::min<uint64_t>(chunkSize, 64));
            std::vector<uint8_t> fmtBuf(readLen);
            if (!readExact(h, fmtBuf.data(), readLen)) {
                errorMsg = toe_l10n::tr(
                    L"Failed to read WAV fmt chunk",
                    L"WAV fmt チャンクの読み込みに失敗しました");
                return false;
            }
            uint16_t rawTag = readU16LE(fmtBuf.data() + 0);
            info.channels = readU16LE(fmtBuf.data() + 2);
            info.sampleRate = readU32LE(fmtBuf.data() + 4);
            info.blockAlign = readU16LE(fmtBuf.data() + 12);
            info.bitsPerSample = readU16LE(fmtBuf.data() + 14);
            info.validBitsPerSample = info.bitsPerSample;

            if (rawTag == 0xFFFE && readLen >= 40) {
                // WAVE_FORMAT_EXTENSIBLE: first 2 bytes of SubFormat GUID are 1 (PCM) or 3 (IEEE Float)
                uint16_t validBits = readU16LE(fmtBuf.data() + 18);
                if (validBits > 0 && validBits <= info.bitsPerSample) {
                    info.validBitsPerSample = validBits;
                }
                uint16_t subTag = readU16LE(fmtBuf.data() + 24);
                info.formatTag = subTag;
            } else {
                info.formatTag = rawTag;
            }
            foundFmt = true;
        } else if (std::memcmp(chHdr, "data", 4) == 0) {
            info.dataOffset = chunkDataStart;
            if (isRF64 && hasDs64 && chunkSize32 == 0xFFFFFFFFu) {
                info.dataSize = ds64DataSize;
            } else {
                info.dataSize = chunkSize;
            }
            if (info.dataOffset + info.dataSize > fileSize) {
                info.dataSize = fileSize - info.dataOffset;
            }
            foundData = true;
            if (foundFmt) {
                break;
            }
        }

        uint64_t advance = chunkSize + (chunkSize & 1ULL);
        if (std::memcmp(chHdr, "data", 4) == 0 && isRF64 && hasDs64 && chunkSize32 == 0xFFFFFFFFu) {
            advance = ds64DataSize + (ds64DataSize & 1ULL);
        }
        if (chunkDataStart + advance <= pos) {
            break;
        }
        pos = chunkDataStart + advance;
    }

    if (!foundFmt || !foundData) {
        errorMsg = toe_l10n::tr(
            L"WAV file is missing fmt or data chunk",
            L"WAVファイルに fmt または data チャンクが見つかりません");
        return false;
    }
    if (info.channels == 0 || info.sampleRate == 0 || info.blockAlign == 0) {
        errorMsg = toe_l10n::tr(
            L"Invalid WAV format header",
            L"WAVフォーマット情報が不正です");
        return false;
    }
    bool supported = false;
    if (info.formatTag == 1 && (info.bitsPerSample == 8 || info.bitsPerSample == 16 || info.bitsPerSample == 24 || info.bitsPerSample == 32)) {
        supported = true;
    } else if (info.formatTag == 3 && (info.bitsPerSample == 32 || info.bitsPerSample == 64)) {
        supported = true;
    }
    if (!supported) {
        errorMsg = toe_l10n::tr(
            L"Unsupported WAV format (only PCM 8/16/24/32-bit and IEEE Float 32/64-bit are supported)",
            L"未対応のWAVフォーマットです (PCM 8/16/24/32bit または IEEE Float 32/64bit のみ対応)");
        return false;
    }

    info.totalFrames = info.dataSize / info.blockAlign;
    if (info.totalFrames == 0) {
        errorMsg = toe_l10n::tr(
            L"WAV file is empty",
            L"WAVファイルが空です");
        return false;
    }
    return true;
}

bool decodeFramesRange(
    HANDLE h,
    const WavHeaderInfo& info,
    uint64_t startFrame,
    size_t frameCount,
    std::vector<std::vector<int32_t>>& outChannels,
    std::wstring& errorMsg)
{
    const uint16_t channels = info.channels;
    outChannels.assign(channels, std::vector<int32_t>());
    for (uint16_t c = 0; c < channels; ++c) {
        outChannels[c].resize(frameCount);
    }

    uint64_t byteOffset = info.dataOffset + startFrame * static_cast<uint64_t>(info.blockAlign);
    if (!seekExact(h, byteOffset)) {
        errorMsg = toe_l10n::tr(
            L"Failed to seek to WAV audio data",
            L"WAVデータ位置へのシークに失敗しました");
        return false;
    }

    const size_t chunkFrames = 65536;
    std::vector<uint8_t> rawBuf(std::min(frameCount, chunkFrames) * info.blockAlign);

    size_t done = 0;
    while (done < frameCount) {
        size_t n = std::min(chunkFrames, frameCount - done);
        size_t bytesToRead = n * info.blockAlign;
        if (!readExact(h, rawBuf.data(), bytesToRead)) {
            errorMsg = toe_l10n::tr(
                L"Failed to read WAV sample data",
                L"WAVサンプルデータの読み込みに失敗しました");
            return false;
        }

        const uint8_t* ptr = rawBuf.data();
        if (info.formatTag == 1 && info.bitsPerSample == 16) {
            const int16_t* s16 = reinterpret_cast<const int16_t*>(ptr);
            for (size_t i = 0; i < n; ++i) {
                for (uint16_t c = 0; c < channels; ++c) {
                    uint32_t u = static_cast<uint32_t>(static_cast<uint16_t>(s16[i * channels + c])) << 16;
                    outChannels[c][done + i] = static_cast<int32_t>(u);
                }
            }
        } else if (info.formatTag == 1 && info.bitsPerSample == 24) {
            for (size_t i = 0; i < n; ++i) {
                const uint8_t* framePtr = ptr + i * info.blockAlign;
                for (uint16_t c = 0; c < channels; ++c) {
                    const uint8_t* p = framePtr + c * 3;
                    uint32_t u = (static_cast<uint32_t>(p[0]) << 8)
                               | (static_cast<uint32_t>(p[1]) << 16)
                               | (static_cast<uint32_t>(p[2]) << 24);
                    outChannels[c][done + i] = static_cast<int32_t>(u);
                }
            }
        } else if (info.formatTag == 1 && info.bitsPerSample == 32) {
            const int32_t* s32 = reinterpret_cast<const int32_t*>(ptr);
            for (size_t i = 0; i < n; ++i) {
                for (uint16_t c = 0; c < channels; ++c) {
                    outChannels[c][done + i] = s32[i * channels + c];
                }
            }
        } else if (info.formatTag == 1 && info.bitsPerSample == 8) {
            for (size_t i = 0; i < n; ++i) {
                const uint8_t* framePtr = ptr + i * info.blockAlign;
                for (uint16_t c = 0; c < channels; ++c) {
                    uint32_t u = static_cast<uint32_t>(static_cast<uint8_t>(framePtr[c] ^ 0x80u)) << 24;
                    outChannels[c][done + i] = static_cast<int32_t>(u);
                }
            }
        } else if (info.formatTag == 3 && info.bitsPerSample == 32) {
            const float* f32 = reinterpret_cast<const float*>(ptr);
            for (size_t i = 0; i < n; ++i) {
                for (uint16_t c = 0; c < channels; ++c) {
                    outChannels[c][done + i] = floatToInt32FullScale(static_cast<double>(f32[i * channels + c]));
                }
            }
        } else if (info.formatTag == 3 && info.bitsPerSample == 64) {
            const double* f64 = reinterpret_cast<const double*>(ptr);
            for (size_t i = 0; i < n; ++i) {
                for (uint16_t c = 0; c < channels; ++c) {
                    outChannels[c][done + i] = floatToInt32FullScale(f64[i * channels + c]);
                }
            }
        } else {
            errorMsg = toe_l10n::tr(
                L"Unsupported WAV format",
                L"未対応のWAVフォーマットです");
            return false;
        }
        done += n;
    }
    return true;
}

template <typename T>
void appendLE(std::vector<uint8_t>& buf, T val) {
    const uint8_t* p = reinterpret_cast<const uint8_t*>(&val);
    buf.insert(buf.end(), p, p + sizeof(T));
}

void appendFourCC(std::vector<uint8_t>& buf, const char fourcc[4]) {
    buf.insert(buf.end(), fourcc, fourcc + 4);
}

} // namespace

bool readWavHeader(const std::wstring& path, WavHeaderInfo& outInfo, std::wstring& errorMsg) {
    ScopedHandle h(CreateFileW(path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr));
    if (!h.valid()) {
        errorMsg = toe_l10n::tr(L"Failed to open WAV file", L"WAVファイルを開けませんでした");
        return false;
    }
    return parseWavHeaderFromHandle(h.h, outInfo, errorMsg);
}

bool readWavFileAsInt32(const std::wstring& path, WavAudioData& outAudio, std::wstring& errorMsg) {
    ScopedHandle h(CreateFileW(path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL | FILE_FLAG_SEQUENTIAL_SCAN, nullptr));
    if (!h.valid()) {
        errorMsg = toe_l10n::tr(L"Failed to open WAV file", L"WAVファイルを開けませんでした");
        return false;
    }
    WavHeaderInfo info;
    if (!parseWavHeaderFromHandle(h.h, info, errorMsg)) {
        return false;
    }
    outAudio.formatTag = info.formatTag;
    outAudio.sampleRate = info.sampleRate;
    outAudio.channels = info.channels;
    outAudio.bitsPerSample = info.bitsPerSample;
    outAudio.validBitsPerSample = info.validBitsPerSample;
    outAudio.frameCount = info.totalFrames;
    return decodeFramesRange(h.h, info, 0, static_cast<size_t>(info.totalFrames), outAudio.channelSamples, errorMsg);
}

bool readWavEdgeFrames(
    const std::wstring& path,
    bool fromEnd,
    size_t maxFrames,
    uint32_t expectedSampleRate,
    uint16_t expectedChannels,
    std::vector<std::vector<int32_t>>& outChannels)
{
    if (maxFrames == 0) return false;
    ScopedHandle h(CreateFileW(path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr));
    if (!h.valid()) return false;

    WavHeaderInfo info;
    std::wstring dummyErr;
    if (!parseWavHeaderFromHandle(h.h, info, dummyErr)) return false;
    if (info.channels != expectedChannels || info.sampleRate != expectedSampleRate || info.totalFrames == 0) {
        return false;
    }

    size_t framesToRead = static_cast<size_t>(std::min<uint64_t>(maxFrames, info.totalFrames));
    uint64_t startFrame = fromEnd ? (info.totalFrames - framesToRead) : 0;
    return decodeFramesRange(h.h, info, startFrame, framesToRead, outChannels, dummyErr);
}

bool writeOversampledWav(
    const std::wstring& outputPath,
    const std::vector<std::vector<int32_t>>& outputChannels,
    size_t outputStartFrame,
    size_t numFrames,
    uint32_t targetSampleRate,
    bool isFloatOutput,
    std::wstring& errorMsg)
{
    const size_t channels = outputChannels.size();
    if (channels == 0 || numFrames == 0) {
        errorMsg = toe_l10n::tr(L"Output audio data is empty", L"出力オーディオデータが空です");
        return false;
    }
    for (size_t c = 0; c < channels; ++c) {
        if (outputChannels[c].size() < outputStartFrame + numFrames) {
            errorMsg = toe_l10n::tr(L"Insufficient output frame count", L"出力フレーム数が不足しています");
            return false;
        }
    }

    const uint32_t bytesPerSample = 4u;
    const uint64_t dataSize = static_cast<uint64_t>(numFrames) * static_cast<uint64_t>(channels) * static_cast<uint64_t>(bytesPerSample);
    const bool useRF64 = (36ULL + dataSize) > static_cast<uint64_t>(UINT32_MAX);

    std::vector<uint8_t> header;
    header.reserve(useRF64 ? 80 : 44);

    const uint16_t formatCode = isFloatOutput ? 3u : 1u;
    const uint32_t byteRate = targetSampleRate * static_cast<uint32_t>(channels) * bytesPerSample;
    const uint16_t blockAlign = static_cast<uint16_t>(channels * bytesPerSample);

    if (useRF64) {
        appendFourCC(header, "RF64");
        appendLE<uint32_t>(header, UINT32_MAX);
        appendFourCC(header, "WAVE");

        appendFourCC(header, "ds64");
        appendLE<uint32_t>(header, 28u);
        appendLE<uint64_t>(header, 72ULL + dataSize);
        appendLE<uint64_t>(header, dataSize);
        appendLE<uint64_t>(header, static_cast<uint64_t>(numFrames));
        appendLE<uint32_t>(header, 0u);
    } else {
        appendFourCC(header, "RIFF");
        appendLE<uint32_t>(header, static_cast<uint32_t>(36ULL + dataSize));
        appendFourCC(header, "WAVE");
    }

    appendFourCC(header, "fmt ");
    appendLE<uint32_t>(header, 16u);
    appendLE<uint16_t>(header, formatCode);
    appendLE<uint16_t>(header, static_cast<uint16_t>(channels));
    appendLE<uint32_t>(header, targetSampleRate);
    appendLE<uint32_t>(header, byteRate);
    appendLE<uint16_t>(header, blockAlign);
    appendLE<uint16_t>(header, 32u);

    appendFourCC(header, "data");
    appendLE<uint32_t>(header, useRF64 ? UINT32_MAX : static_cast<uint32_t>(dataSize));

    ScopedHandle h(CreateFileW(outputPath.c_str(), GENERIC_WRITE, 0, nullptr, CREATE_ALWAYS, FILE_ATTRIBUTE_NORMAL, nullptr));
    if (!h.valid()) {
        errorMsg = toe_l10n::tr(L"Failed to create output file", L"出力ファイルの作成に失敗しました");
        return false;
    }

    bool ok = writeExact(h.h, header.data(), header.size());
    if (ok) {
        const size_t chunkFrames = 524288;
        std::vector<uint8_t> chunkBuf(std::min(chunkFrames, numFrames) * channels * bytesPerSample);

        size_t frameOffset = 0;
        while (frameOffset < numFrames && ok) {
            size_t framesThisChunk = std::min(chunkFrames, numFrames - frameOffset);
            size_t bytesThisChunk = framesThisChunk * channels * bytesPerSample;

            if (isFloatOutput) {
                float* dst = reinterpret_cast<float*>(chunkBuf.data());
                size_t idx = 0;
                for (size_t i = 0; i < framesThisChunk; ++i) {
                    size_t srcIdx = outputStartFrame + frameOffset + i;
                    for (size_t c = 0; c < channels; ++c) {
                        int32_t rawBits = outputChannels[c][srcIdx];
                        float f = 0.0f;
                        std::memcpy(&f, &rawBits, sizeof(float));
                        dst[idx++] = std::max(-1.0f, std::min(1.0f, f));
                    }
                }
            } else {
                int32_t* dst = reinterpret_cast<int32_t*>(chunkBuf.data());
                size_t idx = 0;
                for (size_t i = 0; i < framesThisChunk; ++i) {
                    size_t srcIdx = outputStartFrame + frameOffset + i;
                    for (size_t c = 0; c < channels; ++c) {
                        dst[idx++] = outputChannels[c][srcIdx];
                    }
                }
            }

            ok = writeExact(h.h, chunkBuf.data(), bytesThisChunk);
            frameOffset += framesThisChunk;
        }
    }

    if (!ok) {
        CloseHandle(h.h);
        h.h = INVALID_HANDLE_VALUE;
        DeleteFileW(outputPath.c_str());
        errorMsg = toe_l10n::tr(L"An error occurred while writing the output WAV file", L"出力WAVの書き込み中にエラーが発生しました");
        return false;
    }
    return true;
}
