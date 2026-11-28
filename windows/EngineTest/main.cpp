//
//  main.cpp
//  TrueOversample
//
//  Copyright (c) 2026 AEAX
//  https://github.com/AEAX-Dev
//

#include "TrueOversampleAPI.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

namespace fs = std::filesystem;

namespace {

constexpr double kPi = 3.14159265358979323846;

template <typename T>
void appendLE(std::vector<uint8_t>& buf, T val) {
    const uint8_t* p = reinterpret_cast<const uint8_t*>(&val);
    buf.insert(buf.end(), p, p + sizeof(T));
}

bool writePcmWav(
    const std::wstring& path,
    uint16_t formatTag,
    uint16_t channels,
    uint32_t sampleRate,
    uint16_t bitsPerSample,
    const std::vector<uint8_t>& pcmBytes)
{
    uint32_t dataSize = static_cast<uint32_t>(pcmBytes.size());
    uint16_t blockAlign = static_cast<uint16_t>(channels * (bitsPerSample / 8));
    uint32_t byteRate = sampleRate * blockAlign;

    std::vector<uint8_t> header;
    header.reserve(44);
    const char riff[4] = { 'R', 'I', 'F', 'F' };
    const char wave[4] = { 'W', 'A', 'V', 'E' };
    const char fmt[4]  = { 'f', 'm', 't', ' ' };
    const char data[4] = { 'd', 'a', 't', 'a' };
    header.insert(header.end(), riff, riff + 4);
    appendLE<uint32_t>(header, 36u + dataSize);
    header.insert(header.end(), wave, wave + 4);
    header.insert(header.end(), fmt, fmt + 4);
    appendLE<uint32_t>(header, 16u);
    appendLE<uint16_t>(header, formatTag);
    appendLE<uint16_t>(header, channels);
    appendLE<uint32_t>(header, sampleRate);
    appendLE<uint32_t>(header, byteRate);
    appendLE<uint16_t>(header, blockAlign);
    appendLE<uint16_t>(header, bitsPerSample);
    header.insert(header.end(), data, data + 4);
    appendLE<uint32_t>(header, dataSize);

    std::ofstream ofs(path, std::ios::binary);
    if (!ofs) return false;
    ofs.write(reinterpret_cast<const char*>(header.data()), static_cast<std::streamsize>(header.size()));
    ofs.write(reinterpret_cast<const char*>(pcmBytes.data()), static_cast<std::streamsize>(pcmBytes.size()));
    return ofs.good();
}

std::vector<uint8_t> readAllBytes(const std::wstring& path) {
    std::ifstream ifs(path, std::ios::binary | std::ios::ate);
    if (!ifs) return {};
    auto sz = ifs.tellg();
    ifs.seekg(0, std::ios::beg);
    std::vector<uint8_t> buf(static_cast<size_t>(sz));
    ifs.read(reinterpret_cast<char*>(buf.data()), sz);
    return buf;
}

int64_t compareInt32Wav(const std::wstring& label, const std::wstring& actualPath, const std::wstring& refPath) {
    auto a = readAllBytes(actualPath);
    auto r = readAllBytes(refPath);
    if (a.size() != r.size() || a.size() < 44) {
        std::wcout << L"[" << label << L"] Size mismatch: actual=" << a.size() << L" ref=" << r.size() << L"\n";
        return -1;
    }
    size_t n = (a.size() - 44) / 4;
    const int32_t* pa = reinterpret_cast<const int32_t*>(a.data() + 44);
    const int32_t* pr = reinterpret_cast<const int32_t*>(r.data() + 44);
    int64_t maxDiff = 0;
    size_t diffCount = 0;
    for (size_t i = 0; i < n; ++i) {
        int64_t d = std::llabs(static_cast<int64_t>(pa[i]) - static_cast<int64_t>(pr[i]));
        if (d != 0) {
            ++diffCount;
            if (d > maxDiff) maxDiff = d;
        }
    }
    std::wcout << L"[" << label << L"] Int32 samples=" << n << L" diffCount=" << diffCount << L" maxAbsDiff=" << maxDiff << L"\n";
    return maxDiff;
}

double compareFloat32Wav(const std::wstring& label, const std::wstring& actualPath, const std::wstring& refPath) {
    auto a = readAllBytes(actualPath);
    auto r = readAllBytes(refPath);
    if (a.size() != r.size() || a.size() < 44) {
        std::wcout << L"[" << label << L"] Size mismatch: actual=" << a.size() << L" ref=" << r.size() << L"\n";
        return -1.0;
    }
    size_t n = (a.size() - 44) / 4;
    const float* pa = reinterpret_cast<const float*>(a.data() + 44);
    const float* pr = reinterpret_cast<const float*>(r.data() + 44);
    double maxDiff = 0.0;
    size_t diffCount = 0;
    for (size_t i = 0; i < n; ++i) {
        double d = std::fabs(static_cast<double>(pa[i]) - static_cast<double>(pr[i]));
        if (d != 0.0) {
            ++diffCount;
            if (d > maxDiff) maxDiff = d;
        }
    }
    std::wcout << L"[" << label << L"] Float32 samples=" << n << L" diffCount=" << diffCount
               << L" maxAbsDiff=" << std::scientific << maxDiff << std::defaultfloat << L"\n";
    return maxDiff;
}

// Verifies interpolation accuracy (steady-state SNR in dB) of a 1 kHz sine wave and Phase 0 alignment
bool verifySineOversampling(
    const std::wstring& label,
    const std::wstring& outPath,
    bool isFloatOutput,
    uint32_t inSampleRate,
    size_t inFrames,
    double freqHz,
    double amp,
    int32_t tapCount,
    double minExpectedSnrDb)
{
    auto bytes = readAllBytes(outPath);
    const size_t expectedSamples = inFrames * 8;
    if (bytes.size() != 44 + expectedSamples * 4) {
        std::wcout << L"[FAIL] " << label << L": unexpected file size " << bytes.size() << L"\n";
        return false;
    }

    const size_t margin = static_cast<size_t>((tapCount - 1) / 2) + 64;
    if (margin * 2 >= expectedSamples) {
        std::wcout << L"[FAIL] " << label << L": buffer too short for margin\n";
        return false;
    }

    double sigPower = 0.0;
    double errPower = 0.0;
    double maxAbsErr = 0.0;
    const double outRate = static_cast<double>(inSampleRate) * 8.0;

    if (isFloatOutput) {
        const float* out = reinterpret_cast<const float*>(bytes.data() + 44);
        for (size_t k = margin; k < expectedSamples - margin; ++k) {
            double expected = amp * std::sin(2.0 * kPi * freqHz * static_cast<double>(k) / outRate);
            double actual = static_cast<double>(out[k]);
            double e = actual - expected;
            sigPower += expected * expected;
            errPower += e * e;
            maxAbsErr = std::max(maxAbsErr, std::fabs(e));
        }
    } else {
        const int32_t* out = reinterpret_cast<const int32_t*>(bytes.data() + 44);
        for (size_t k = margin; k < expectedSamples - margin; ++k) {
            double expected = amp * std::sin(2.0 * kPi * freqHz * static_cast<double>(k) / outRate);
            double actual = static_cast<double>(out[k]) / 2147483648.0;
            double e = actual - expected;
            sigPower += expected * expected;
            errPower += e * e;
            maxAbsErr = std::max(maxAbsErr, std::fabs(e));
        }
    }

    double snrDb = (errPower > 0.0) ? (10.0 * std::log10(sigPower / errPower)) : 999.0;
    std::wcout << L"[" << label << L"] SNR=" << std::fixed << std::setprecision(2) << snrDb
               << L" dB, maxAbsErr=" << std::scientific << maxAbsErr << std::defaultfloat << L"\n";
    if (snrDb < minExpectedSnrDb) {
        std::wcout << L"[FAIL] " << label << L": SNR " << snrDb << L" < " << minExpectedSnrDb << L" dB\n";
        return false;
    }
    return true;
}

bool runSyntheticFormatAndWindowTests(const std::wstring& outDir) {
    std::wcout << L"\n=== Synthetic Format (16/24/32bit Int & 32bit Float) + Window (Hann / Kaiser15 / Kaiser22) Tests ===\n";
    fs::create_directories(outDir);

    const uint32_t sr = 48000;
    const size_t frames = 4096; // 8x -> 32768 samples (fits well with 4097 taps -> margin ~2112)
    const double freq = 1000.0;
    const double amp = 0.75;
    const int32_t taps = 4097;

    std::vector<uint8_t> pcm16, pcm24, pcm32, flt32;
    pcm16.reserve(frames * 2);
    pcm24.reserve(frames * 3);
    pcm32.reserve(frames * 4);
    flt32.reserve(frames * 4);

    for (size_t n = 0; n < frames; ++n) {
        double s = amp * std::sin(2.0 * kPi * freq * static_cast<double>(n) / static_cast<double>(sr));

        int16_t v16 = static_cast<int16_t>(std::llround(s * 32768.0));
        appendLE<int16_t>(pcm16, v16);

        int32_t v24 = static_cast<int32_t>(std::llround(s * 8388608.0));
        pcm24.push_back(static_cast<uint8_t>(v24 & 0xFF));
        pcm24.push_back(static_cast<uint8_t>((v24 >> 8) & 0xFF));
        pcm24.push_back(static_cast<uint8_t>((v24 >> 16) & 0xFF));

        int32_t v32 = static_cast<int32_t>(std::llround(s * 2147483648.0));
        appendLE<int32_t>(pcm32, v32);

        float vf = static_cast<float>(s);
        appendLE<float>(flt32, vf);
    }

    const std::wstring in16 = outDir + L"\\syn_16bit.wav";
    const std::wstring in24 = outDir + L"\\syn_24bit.wav";
    const std::wstring in32 = outDir + L"\\syn_32bit_int.wav";
    const std::wstring inF32 = outDir + L"\\syn_32bit_float.wav";

    if (!writePcmWav(in16, 1, 1, sr, 16, pcm16)
        || !writePcmWav(in24, 1, 1, sr, 24, pcm24)
        || !writePcmWav(in32, 1, 1, sr, 32, pcm32)
        || !writePcmWav(inF32, 3, 1, sr, 32, flt32)) {
        std::wcout << L"[FAIL] Failed to generate synthetic input WAVs\n";
        return false;
    }

    // 1. Verify ToeProbeWavFormat
    auto checkProbe = [&](const std::wstring& path, uint32_t expSr, uint16_t expBits, int32_t expFloat) -> bool {
        ToeWavFormatInfo info{};
        if (!ToeProbeWavFormat(path.c_str(), &info)) {
            std::wcout << L"[FAIL] ToeProbeWavFormat failed for " << path << L"\n";
            return false;
        }
        if (info.sampleRate != expSr || info.bitsPerSample != expBits || info.isFloatPcm != expFloat || info.totalFrames != frames) {
            std::wcout << L"[FAIL] ToeProbeWavFormat mismatch for " << path
                       << L" sr=" << info.sampleRate << L" bits=" << info.bitsPerSample
                       << L" float=" << info.isFloatPcm << L" frames=" << info.totalFrames << L"\n";
            return false;
        }
        return true;
    };
    if (!checkProbe(in16, sr, 16, 0)
        || !checkProbe(in24, sr, 24, 0)
        || !checkProbe(in32, sr, 32, 0)
        || !checkProbe(inF32, sr, 32, 1)) {
        return false;
    }
    std::wcout << L"[PASS] ToeProbeWavFormat verified for 16bit / 24bit / 32bit Int / 32bit Float\n";

    // 2. Verify that 24-bit / 32-bit Int and 32-bit Float are rejected in Conventional mode
    for (const auto& hiResPath : { in24, in32, inF32 }) {
        ToeBatchOptions opts{};
        opts.tapCount = taps;
        opts.segmentSize = 1024;
        opts.isFloatOutput = 0;
        opts.precisionMode = TOE_PRECISION_CONVENTIONAL;
        opts.useAdjacentTrackPadding = 0;
        opts.windowType = TOE_WINDOW_KAISER15;
        wchar_t errBuf[512]{};
        std::wstring tmpOut = outDir + L"\\should_fail.wav";
        int32_t rc = ToeProcessSingleFile(hiResPath.c_str(), tmpOut.c_str(), &opts, nullptr, nullptr, errBuf, 512);
        if (rc == 0) {
            std::wcout << L"[FAIL] Expected Conventional mode rejection for " << hiResPath << L"\n";
            return false;
        }
    }
    std::wcout << L"[PASS] Conventional mode properly rejects 24bit / 32bit Int / 32bit Float\n";

    // 3. Cross-check Default (GPU NTT) vs Conventional for 16-bit input across Hann / Kaiser15 / Kaiser18 / Kaiser22
    struct WinSpec { int32_t id; const wchar_t* name; };
    const WinSpec windows[] = {
        { TOE_WINDOW_HANN,     L"Hann" },
        { TOE_WINDOW_KAISER15, L"Kaiser15" },
        { TOE_WINDOW_KAISER18, L"Kaiser18" },
        { TOE_WINDOW_KAISER22, L"Kaiser22" }
    };

    for (const auto& w : windows) {
        std::wstring defInt  = outDir + L"\\syn16_" + w.name + L"_def_i32.wav";
        std::wstring convInt = outDir + L"\\syn16_" + w.name + L"_conv_i32.wav";
        std::wstring defFlt  = outDir + L"\\syn16_" + w.name + L"_def_f32.wav";
        std::wstring convFlt = outDir + L"\\syn16_" + w.name + L"_conv_f32.wav";

        auto runOne = [&](int32_t mode, int32_t isFlt, const std::wstring& outP) -> bool {
            ToeBatchOptions opts{};
            opts.tapCount = taps;
            opts.segmentSize = 1024;
            opts.isFloatOutput = isFlt;
            opts.precisionMode = mode;
            opts.useAdjacentTrackPadding = 0;
            opts.windowType = w.id;
            wchar_t errBuf[512]{};
            int32_t rc = ToeProcessSingleFile(in16.c_str(), outP.c_str(), &opts, nullptr, nullptr, errBuf, 512);
            if (rc != 0) {
                std::wcout << L"[FAIL] " << w.name << L" mode=" << mode << L" flt=" << isFlt << L" err=" << errBuf << L"\n";
                return false;
            }
            return true;
        };

        if (!runOne(TOE_PRECISION_DEFAULT, 0, defInt)
            || !runOne(TOE_PRECISION_CONVENTIONAL, 0, convInt)
            || !runOne(TOE_PRECISION_DEFAULT, 1, defFlt)
            || !runOne(TOE_PRECISION_CONVENTIONAL, 1, convFlt)) {
            return false;
        }

        int64_t diffConv = compareInt32Wav(std::wstring(w.name) + L" Default vs Conventional (Int32)", defInt, convInt);
        double diffFlt   = compareFloat32Wav(std::wstring(w.name) + L" Default vs Conventional (Float32)", defFlt, convFlt);
        if (diffConv < 0 || diffConv > 1 || diffFlt < 0.0 || diffFlt > 1e-6) {
            std::wcout << L"[FAIL] Cross-mode precision check failed for " << w.name << L"\n";
            return false;
        }
        if (!verifySineOversampling(std::wstring(L"16bit_") + w.name + L"_Int32", defInt, false, sr, frames, freq, amp, taps, 95.0)) {
            return false;
        }
    }

    // Verify window functions produce distinct outputs (Hann != Kaiser15 != Kaiser18 != Kaiser22)
    int64_t dHK15 = compareInt32Wav(L"Hann vs Kaiser15 (expect > 0)", outDir + L"\\syn16_Hann_def_i32.wav", outDir + L"\\syn16_Kaiser15_def_i32.wav");
    int64_t dK15K18 = compareInt32Wav(L"Kaiser15 vs Kaiser18 (expect > 0)", outDir + L"\\syn16_Kaiser15_def_i32.wav", outDir + L"\\syn16_Kaiser18_def_i32.wav");
    int64_t dK18K22 = compareInt32Wav(L"Kaiser18 vs Kaiser22 (expect > 0)", outDir + L"\\syn16_Kaiser18_def_i32.wav", outDir + L"\\syn16_Kaiser22_def_i32.wav");
    if (dHK15 <= 0 || dK15K18 <= 0 || dK18K22 <= 0) {
        std::wcout << L"[FAIL] Window functions produced identical outputs!\n";
        return false;
    }

    // 4. High-precision Default (GPU NTT) interpolation tests for 24-bit PCM / 32-bit PCM / 32-bit Float
    struct HiResCase {
        const wchar_t* label;
        std::wstring inPath;
        int32_t win;
        int32_t isFlt;
        double minSnrDb;
    };
    const HiResCase hiResCases[] = {
        { L"24bit_Kaiser15_Int32",     in24,  TOE_WINDOW_KAISER15, 0, 140.0 },
        { L"24bit_Kaiser15_Float32",   in24,  TOE_WINDOW_KAISER15, 1, 140.0 },
        { L"24bit_Kaiser18_Int32",     in24,  TOE_WINDOW_KAISER18, 0, 140.0 },
        { L"32bitInt_Kaiser18_Int32",  in32,  TOE_WINDOW_KAISER18, 0, 165.0 },
        { L"32bitInt_Kaiser22_Int32",  in32,  TOE_WINDOW_KAISER22, 0, 175.0 },
        { L"32bitInt_Kaiser22_Float32",in32,  TOE_WINDOW_KAISER22, 1, 140.0 },
        { L"32bitFlt_Kaiser22_Int32",  inF32, TOE_WINDOW_KAISER22, 0, 140.0 },
        { L"32bitFlt_Kaiser22_Float32",inF32, TOE_WINDOW_KAISER22, 1, 140.0 }
    };

    for (const auto& hc : hiResCases) {
        ToeBatchOptions opts{};
        opts.tapCount = taps;
        opts.segmentSize = 1024;
        opts.isFloatOutput = hc.isFlt;
        opts.precisionMode = TOE_PRECISION_DEFAULT;
        opts.useAdjacentTrackPadding = 0;
        opts.windowType = hc.win;

        std::wstring outP = outDir + L"\\" + hc.label + L".wav";
        wchar_t errBuf[512]{};
        int32_t rc = ToeProcessSingleFile(hc.inPath.c_str(), outP.c_str(), &opts, nullptr, nullptr, errBuf, 512);
        if (rc != 0) {
            std::wcout << L"[FAIL] " << hc.label << L" err=" << errBuf << L"\n";
            return false;
        }
        if (!verifySineOversampling(hc.label, outP, hc.isFlt != 0, sr, frames, freq, amp, taps, hc.minSnrDb)) {
            return false;
        }
    }

    // 5. Bit-exact Phase 0 verification (32-bit Int -> Int32 output, 32-bit Float -> Float32 output)
    {
        auto out32IntBytes = readAllBytes(outDir + L"\\32bitInt_Kaiser22_Int32.wav");
        const int32_t* in32Ptr = reinterpret_cast<const int32_t*>(pcm32.data());
        const int32_t* out32Ptr = reinterpret_cast<const int32_t*>(out32IntBytes.data() + 44);
        size_t p0Mismatch = 0;
        for (size_t n = 0; n < frames; ++n) {
            if (out32Ptr[n * 8] != in32Ptr[n]) ++p0Mismatch;
        }
        std::wcout << L"[Phase0 32bitInt->Int32] mismatches=" << p0Mismatch << L"\n";
        if (p0Mismatch != 0) return false;

        auto outF32Bytes = readAllBytes(outDir + L"\\32bitFlt_Kaiser22_Float32.wav");
        const float* inF32Ptr = reinterpret_cast<const float*>(flt32.data());
        const float* outF32Ptr = reinterpret_cast<const float*>(outF32Bytes.data() + 44);
        double maxP0FloatErr = 0.0;
        for (size_t n = 0; n < frames; ++n) {
            maxP0FloatErr = std::max(maxP0FloatErr, std::fabs(static_cast<double>(outF32Ptr[n * 8]) - static_cast<double>(inF32Ptr[n])));
        }
        std::wcout << L"[Phase0 32bitFloat->Float32] maxAbsErr=" << std::scientific << maxP0FloatErr << std::defaultfloat << L"\n";
        if (maxP0FloatErr > 1e-7) return false;
    }

    std::wcout << L"[PASS] All synthetic format & window tests passed!\n";
    return true;
}

bool runCpuNttTests(const std::wstring& outDir, bool hasGpu) {
    std::wcout << L"\n=== CPU NTT (Compatible) Mode Tests (Accuracy, Bit-Exactness vs CUDA, Multi-block & Edge Cases) ===\n";
    fs::create_directories(outDir);

    // 1. Compare CPU NTT (Compatible) vs CUDA NTT (Default) on synthetic 32-bit Int & 32-bit Float (4097 taps, L=2048, intra-block path)
    //    and on a larger 65537-tap signal (L=32768, block-parallel path + extreme INT32_MIN/MAX values)
    const uint32_t sr = 48000;
    const size_t longFrames = 48000 * 4; // 4 seconds -> ~8 blocks at L=32768, strideJ=8192, B=24576
    const double freq = 1000.0;
    const double amp = 0.75;
    std::vector<uint8_t> longPcm32;
    longPcm32.reserve(longFrames * 4);
    for (size_t n = 0; n < longFrames; ++n) {
        int32_t v = 0;
        if (n == 17) {
            v = INT32_MIN;
        } else if (n == 18) {
            v = INT32_MAX;
        } else if (n == 19) {
            v = -1;
        } else if (n == 20) {
            v = 1;
        } else {
            double s = amp * std::sin(2.0 * kPi * freq * static_cast<double>(n) / static_cast<double>(sr));
            v = static_cast<int32_t>(std::llround(s * 2147483648.0));
        }
        appendLE<int32_t>(longPcm32, v);
    }
    const std::wstring longIn = outDir + L"\\cpu_test_long32.wav";
    if (!writePcmWav(longIn, 1, 1, sr, 32, longPcm32)) {
        std::wcout << L"[FAIL] Failed to write long 32-bit synthetic WAV\n";
        return false;
    }

    struct CpuCase {
        const wchar_t* label;
        std::wstring inPath;
        int32_t taps;
        int32_t win;
        int32_t isFlt;
        bool checkSine;
        size_t frames;
        double minSnrDb;
    };

    const CpuCase cases[] = {
        { L"CPU_4097_Hann_Int32",       outDir + L"\\syn_32bit_int.wav",   4097,  TOE_WINDOW_HANN,     0, true,  4096,       95.0 },
        { L"CPU_4097_Kaiser22_Int32",   outDir + L"\\syn_32bit_int.wav",   4097,  TOE_WINDOW_KAISER22, 0, true,  4096,       175.0 },
        { L"CPU_4097_Kaiser22_Float32", outDir + L"\\syn_32bit_float.wav", 4097,  TOE_WINDOW_KAISER22, 1, true,  4096,       140.0 },
        { L"CPU_65537_Kaiser15_Int32",  longIn,                            65537, TOE_WINDOW_KAISER15, 0, false, longFrames, 0.0 },
        { L"CPU_65537_Kaiser22_Float32",longIn,                            65537, TOE_WINDOW_KAISER22, 1, false, longFrames, 0.0 }
    };

    for (const auto& c : cases) {
        if (!fs::exists(c.inPath)) continue;

        ToeBatchOptions cpuOpts{};
        cpuOpts.tapCount = c.taps;
        cpuOpts.segmentSize = 1024;
        cpuOpts.isFloatOutput = c.isFlt;
        cpuOpts.precisionMode = TOE_PRECISION_COMPATIBLE;
        cpuOpts.windowType = c.win;

        std::wstring cpuOut = outDir + L"\\" + c.label + L".wav";
        wchar_t errBuf[512]{};
        auto t0 = std::chrono::steady_clock::now();
        int32_t rc = ToeProcessSingleFile(c.inPath.c_str(), cpuOut.c_str(), &cpuOpts, nullptr, nullptr, errBuf, 512);
        auto t1 = std::chrono::steady_clock::now();
        double cpuMs = std::chrono::duration<double, std::milli>(t1 - t0).count();
        if (rc != 0) {
            std::wcout << L"[FAIL] " << c.label << L" err=" << errBuf << L"\n";
            return false;
        }
        std::wcout << L"[" << c.label << L"] CPU time=" << std::fixed << std::setprecision(1) << cpuMs << L" ms\n";

        if (c.checkSine) {
            if (!verifySineOversampling(c.label, cpuOut, c.isFlt != 0, sr, c.frames, freq, amp, c.taps, c.minSnrDb)) {
                return false;
            }
        }

        if (hasGpu) {
            ToeBatchOptions gpuOpts = cpuOpts;
            gpuOpts.precisionMode = TOE_PRECISION_DEFAULT;
            std::wstring gpuOut = outDir + L"\\" + c.label + L"_cuda.wav";
            auto g0 = std::chrono::steady_clock::now();
            rc = ToeProcessSingleFile(c.inPath.c_str(), gpuOut.c_str(), &gpuOpts, nullptr, nullptr, errBuf, 512);
            auto g1 = std::chrono::steady_clock::now();
            double gpuMs = std::chrono::duration<double, std::milli>(g1 - g0).count();
            if (rc != 0) {
                std::wcout << L"[FAIL] CUDA ref for " << c.label << L" err=" << errBuf << L"\n";
                return false;
            }
            std::wcout << L"[" << c.label << L"] CUDA time=" << std::fixed << std::setprecision(1) << gpuMs << L" ms\n";

            // Verify 100% bit-exact binary identity between CPU NTT and CUDA NTT!
            auto cpuBytes = readAllBytes(cpuOut);
            auto gpuBytes = readAllBytes(gpuOut);
            if (cpuBytes != gpuBytes) {
                if (c.isFlt) {
                    compareFloat32Wav(std::wstring(c.label) + L" CPU vs CUDA", cpuOut, gpuOut);
                } else {
                    compareInt32Wav(std::wstring(c.label) + L" CPU vs CUDA", cpuOut, gpuOut);
                }
                std::wcout << L"[FAIL] Bit-exact mismatch between CPU NTT and CUDA NTT for " << c.label << L"\n";
                return false;
            }
            std::wcout << L"[PASS] " << c.label << L": 100% bit-exact match with CUDA NTT!\n";
        }
    }

    std::wcout << L"[PASS] All CPU NTT tests passed!\n";
    return true;
}

} // namespace

int wmain(int argc, wchar_t* argv[]) {
    wchar_t gpuBuf[256]{};
    int32_t hasGpu = ToeGetGpuInfo(gpuBuf, 256);
    std::wcout << L"CUDA GPU (" << hasGpu << L"): " << gpuBuf << L"\n";

    wchar_t cpuBuf[256]{};
    int32_t cpuCaps = ToeGetCpuInfo(cpuBuf, 256);
    std::wcout << L"CPU (" << cpuCaps << L"): " << cpuBuf << L"\n";

    std::wstring refDir = (argc >= 2) ? argv[1] : L"";
    std::wstring outDir = (argc >= 3) ? argv[2] : (fs::temp_directory_path() / L"TrueOversampleTest").wstring();

    if (hasGpu) {
        if (!runSyntheticFormatAndWindowTests(outDir)) {
            return 3;
        }
    } else {
        std::wcout << L"(No CUDA GPU available; skipping CUDA-only synthetic tests.)\n";
    }

    if (!runCpuNttTests(outDir, hasGpu != 0)) {
        return 4;
    }

    if (!hasGpu) {
        return 0;
    }

    if (refDir.empty()) {
        std::wcout << L"\n(No reference directory specified; skipping reference file comparison.)\n";
        return 0;
    }

    std::wstring inWav = refDir + L"\\test_input.wav";
    if (!fs::exists(inWav)) {
        std::wcout << L"\n(Reference WAV not found at " << inWav << L"; skipping reference comparison.)\n";
        return 0;
    }

    std::wcout << L"\n=== Reference File Tests (" << inWav << L") ===\n";

    struct TestCase {
        const wchar_t* name;
        int32_t mode;
        int32_t isFloat;
        int32_t taps;
        int32_t windowType;
        const wchar_t* outFile;
    };

    const TestCase cases[] = {
        { L"Default_Int32_65537_Hann",        TOE_PRECISION_DEFAULT,      0, 65537, TOE_WINDOW_HANN,     L"default_int32.wav" },
        { L"Default_Float32_65537_Hann",      TOE_PRECISION_DEFAULT,      1, 65537, TOE_WINDOW_HANN,     L"default_float32.wav" },
        { L"Default_Int32_65537_Kaiser15",    TOE_PRECISION_DEFAULT,      0, 65537, TOE_WINDOW_KAISER15, L"default_int32_k15.wav" },
        { L"Default_Int32_65537_Kaiser18",    TOE_PRECISION_DEFAULT,      0, 65537, TOE_WINDOW_KAISER18, L"default_int32_k18.wav" },
        { L"Default_Int32_65537_Kaiser22",    TOE_PRECISION_DEFAULT,      0, 65537, TOE_WINDOW_KAISER22, L"default_int32_k22.wav" },
        { L"Conventional_Int32_65537_Hann",   TOE_PRECISION_CONVENTIONAL, 0, 65537, TOE_WINDOW_HANN,     L"conventional_int32.wav" },
        { L"Conventional_Float32_65537_Hann", TOE_PRECISION_CONVENTIONAL, 1, 65537, TOE_WINDOW_HANN,     L"conventional_float32.wav" }
    };

    for (const auto& tc : cases) {
        ToeBatchOptions opts{};
        opts.tapCount = tc.taps;
        opts.segmentSize = 1024;
        opts.isFloatOutput = tc.isFloat;
        opts.precisionMode = tc.mode;
        opts.useAdjacentTrackPadding = 0;
        opts.windowType = tc.windowType;

        std::wstring outPath = outDir + L"\\" + tc.outFile;
        wchar_t errBuf[512]{};
        auto t0 = std::chrono::steady_clock::now();
        int32_t rc = ToeProcessSingleFile(inWav.c_str(), outPath.c_str(), &opts, nullptr, nullptr, errBuf, 512);
        auto t1 = std::chrono::steady_clock::now();
        double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        std::wcout << tc.name << L" -> rc=" << rc << L" time=" << std::fixed << std::setprecision(1) << ms << L" ms";
        if (rc != 0) std::wcout << L" err=" << errBuf;
        std::wcout << L"\n";
        if (rc != 0) return 2;
    }

    compareInt32Wav(L"Default vs Conventional (Int32)", outDir + L"\\default_int32.wav", outDir + L"\\conventional_int32.wav");
    compareFloat32Wav(L"Default vs Conventional (Float32)", outDir + L"\\default_float32.wav", outDir + L"\\conventional_float32.wav");
    if (fs::exists(refDir + L"\\test_output_pcm.wav")) {
        compareInt32Wav(L"Default vs Mac test_output_pcm.wav", outDir + L"\\default_int32.wav", refDir + L"\\test_output_pcm.wav");
    }
    if (fs::exists(refDir + L"\\test_output.wav")) {
        compareFloat32Wav(L"Default vs Mac test_output.wav", outDir + L"\\default_float32.wav", refDir + L"\\test_output.wav");
    }
    return 0;
}
