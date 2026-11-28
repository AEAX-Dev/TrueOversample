//
//  TrueOversampleCore.swift
//  TrueOversample
//
//  Copyright (c) 2026 AEAX
//  https://github.com/AEAX-Dev
//

import Foundation
import SwiftUI
import AppKit
import UniformTypeIdentifiers

enum OutputFormatOption {
    case int32
    case float32
}

enum FileProcessStatus: Equatable {
    case pending
    case processing(Double)
    case completed(String)
    case cancelled
    case failed(String)

    var isProcessing: Bool {
        if case .processing = self { return true }
        return false
    }
}

struct AudioFileItem: Identifiable, Equatable {
    let id = UUID()
    let url: URL
    let sampleRate: Int?
    let bitDepth: Int?
    let isFloatPCM: Bool
    var status: FileProcessStatus = .pending

    var requiresNTT: Bool {
        isFloatPCM || (bitDepth ?? 0) > 16
    }

    var sampleRateLabel: String? {
        guard let sampleRate = sampleRate else { return nil }
        return Self.formatSampleRate(sampleRate)
    }

    var outputSampleRateHelp: String? {
        guard let sampleRate = sampleRate else { return nil }
        return localized("In: %@ → Out: %@", Self.formatSampleRate(sampleRate), Self.formatSampleRate(sampleRate * 8))
    }

    var bitDepthLabel: String? {
        guard let bitDepth = bitDepth else { return nil }
        return isFloatPCM ? "\(bitDepth)bit Float" : "\(bitDepth)bit"
    }

    static func formatSampleRate(_ rate: Int) -> String {
        if rate % 1000 == 0 {
            return "\(rate / 1000)kHz"
        } else if rate % 100 == 0 {
            return String(format: "%.1fkHz", Double(rate) / 1000.0)
        } else if rate % 10 == 0 {
            return String(format: "%.2fkHz", Double(rate) / 1000.0)
        } else if rate >= 1000 {
            return String(format: "%.3fkHz", Double(rate) / 1000.0)
        } else {
            return "\(rate)Hz"
        }
    }
}

class TrueOversampleCore: ObservableObject {
    @Published var fileItems: [AudioFileItem] = []
    @Published var outputDirectoryUrl: URL? = nil
    @Published var selectedTapCountIndex: Int = 2 // Default: 2^16 + 1
    @Published var selectedWindowOption: FilterWindowOption = .hann
    @Published var selectedSegmentSizeIndex: Int = 6 // Default: 1024 (1,024)
    @Published var selectedOutputFormat: OutputFormatOption = .int32
    @Published var selectedPrecisionMode: PrecisionMode = .defaultGPU {
        didSet {
            if requiresNTTMode && !selectedPrecisionMode.usesNTT {
                selectedPrecisionMode = .defaultGPU
            }
        }
    }
    @Published var useAdjacentTrackPadding: Bool = false {
        didSet {
            if isGaplessDisabled && useAdjacentTrackPadding {
                useAdjacentTrackPadding = false
            }
        }
    }
    @Published var progress: Double = 0.0
    @Published var speedMessage: String = ""
    @Published var statusMessage: String = localized("Drop WAV files here or click Select")
    private var statusMessageProvider: () -> String = { localized("Drop WAV files here or click Select") }
    @Published var isProcessing: Bool = false
    @Published var isCancelling: Bool = false
    private var cancellationToken: CancellationToken? = nil

    private func setStatusMessage(_ provider: @escaping () -> String) {
        statusMessageProvider = provider
        statusMessage = provider()
    }

    func refreshLocalizedMessages() {
        statusMessage = statusMessageProvider()
    }

    func cancelOversampling() {
        guard isProcessing, !isCancelling else { return }
        isCancelling = true
        cancellationToken?.cancel()
        speedMessage = ""
        setStatusMessage { localized("Stopping processing...") }
    }

    var requiresNTTMode: Bool {
        fileItems.contains { $0.requiresNTT }
    }

    var hasMixedBitDepths: Bool {
        let formats = Set(fileItems.compactMap { $0.bitDepthLabel })
        return formats.count > 1
    }

    var hasMixedSampleRates: Bool {
        let rates = Set(fileItems.compactMap { $0.sampleRate })
        return rates.count > 1
    }

    var isGaplessDisabled: Bool {
        hasMixedBitDepths || hasMixedSampleRates
    }

    var gaplessDisabledReason: String? {
        switch (hasMixedSampleRates, hasMixedBitDepths) {
        case (true, true):
            return localized("Disabled due to mixed sample rates and bit depths")
        case (true, false):
            return localized("Disabled due to mixed sample rates")
        case (false, true):
            return localized("Disabled due to mixed bit depths")
        case (false, false):
            return nil
        }
    }

    private func enforceConstraintsIfNeeded() {
        if requiresNTTMode && !selectedPrecisionMode.usesNTT {
            selectedPrecisionMode = .defaultGPU
        }
        if isGaplessDisabled {
            useAdjacentTrackPadding = false
        }
    }

    let tapOptions: [Int] = [
        16385,      // 2^14 + 1
        32769,      // 2^15 + 1
        65537,      // 2^16 + 1
        131073,     // 2^17 + 1
        262145,     // 2^18 + 1
        524289,     // 2^19 + 1
        1048577,    // 2^20 + 1
        2097153     // 2^21 + 1
    ]

    let segmentSizeOptions: [Int] = [16, 32, 64, 128, 256, 512, 1024, 2048, 4096]

    func selectFiles() {
        let panel = NSOpenPanel()
        panel.allowedContentTypes = [.wav]
        panel.allowsMultipleSelection = true
        panel.canChooseDirectories = false
        panel.canChooseFiles = true
        panel.prompt = localized("Add")
        panel.message = localized("Select WAV files to oversample (multiple selection allowed)")

        if panel.runModal() == .OK {
            self.addFiles(from: panel.urls)
        }
    }

    func addFiles(from urls: [URL]) {
        guard !isProcessing else { return }

        var existingUrls = Set(fileItems.map { $0.url.standardizedFileURL })
        var addedCount = 0
        var duplicateCount = 0
        var skippedCount = 0

        func tryAddFile(_ fileUrl: URL) {
            guard fileUrl.pathExtension.lowercased() == "wav" else {
                skippedCount += 1
                return
            }
            let normalized = fileUrl.standardizedFileURL
            if existingUrls.contains(normalized) {
                duplicateCount += 1
                return
            }
            existingUrls.insert(normalized)
            let wavFormat = WavAudioIO.detectWavFormat(url: fileUrl)
            fileItems.append(AudioFileItem(
                url: fileUrl,
                sampleRate: wavFormat.sampleRate,
                bitDepth: wavFormat.bitDepth,
                isFloatPCM: wavFormat.isFloatPCM
            ))
            addedCount += 1
        }

        for url in urls {
            let isDirectory = (try? url.resourceValues(forKeys: [.isDirectoryKey]))?.isDirectory ?? false
            if isDirectory {
                if let enumerator = FileManager.default.enumerator(
                    at: url,
                    includingPropertiesForKeys: [.isRegularFileKey],
                    options: [.skipsHiddenFiles, .skipsPackageDescendants]
                ) {
                    var wavUrls: [URL] = []
                    for case let childUrl as URL in enumerator {
                        if childUrl.pathExtension.lowercased() == "wav" {
                            wavUrls.append(childUrl)
                        }
                    }
                    wavUrls.sort { $0.path.localizedStandardCompare($1.path) == .orderedAscending }
                    if wavUrls.isEmpty {
                        skippedCount += 1
                    } else {
                        for wavUrl in wavUrls {
                            tryAddFile(wavUrl)
                        }
                    }
                } else {
                    skippedCount += 1
                }
            } else {
                tryAddFile(url)
            }
        }

        enforceConstraintsIfNeeded()

        if addedCount > 0 {
            let totalCount = fileItems.count
            let finalAdded = addedCount
            let finalSkipped = skippedCount
            setStatusMessage {
                var message = localized("Added %ld file(s) (Total: %ld)", finalAdded, totalCount)
                if finalSkipped > 0 {
                    message += localized(" · Skipped %ld non-WAV file(s)", finalSkipped)
                }
                return message
            }
        } else if duplicateCount > 0 {
            setStatusMessage { localized("The selected file(s) are already in the list") }
        } else if skippedCount > 0 {
            setStatusMessage { localized("Error: Only WAV files can be added") }
        }
    }

    func removeFile(id: UUID) {
        guard !isProcessing else { return }
        fileItems.removeAll { $0.id == id }
        enforceConstraintsIfNeeded()
        if fileItems.isEmpty {
            setStatusMessage { localized("Drop WAV files here or click Select") }
        } else {
            let count = fileItems.count
            setStatusMessage { localized("Target files: %ld", count) }
        }
    }

    func moveFile(from index: Int, offset: Int) {
        guard !isProcessing else { return }
        let targetIndex = index + offset
        guard fileItems.indices.contains(index), fileItems.indices.contains(targetIndex) else { return }
        fileItems.swapAt(index, targetIndex)
    }

    func sortFilesByName() {
        guard !isProcessing, fileItems.count > 1 else { return }
        fileItems.sort {
            $0.url.lastPathComponent.localizedStandardCompare($1.url.lastPathComponent) == .orderedAscending
        }
    }

    func clearFiles() {
        guard !isProcessing else { return }
        fileItems.removeAll()
        progress = 0.0
        speedMessage = ""
        setStatusMessage { localized("Drop WAV files here or click Select") }
    }

    @discardableResult
    func selectOutputDirectory() -> Bool {
        let panel = NSOpenPanel()
        panel.canChooseFiles = false
        panel.canChooseDirectories = true
        panel.allowsMultipleSelection = false
        panel.canCreateDirectories = true
        panel.prompt = localized("Select")
        panel.message = localized("Select an output folder")
        if let current = outputDirectoryUrl {
            panel.directoryURL = current
        } else if let firstInputDir = fileItems.first?.url.deletingLastPathComponent() {
            panel.directoryURL = firstInputDir
        }

        if panel.runModal() == .OK, let url = panel.url {
            self.outputDirectoryUrl = url
            return true
        }
        return false
    }

    private func updateFileStatus(id: UUID, status: FileProcessStatus) {
        if let idx = fileItems.firstIndex(where: { $0.id == id }) {
            fileItems[idx].status = status
        }
    }

    private func makeUniqueOutputUrl(for inputUrl: URL, in outputDir: URL, usedUrls: inout Set<URL>) -> URL {
        let baseName = inputUrl.deletingPathExtension().lastPathComponent
        var candidate = outputDir.appendingPathComponent("\(baseName)_x8.wav")
        var suffix = 2
        while usedUrls.contains(candidate.standardizedFileURL) {
            candidate = outputDir.appendingPathComponent("\(baseName)_x8_\(suffix).wav")
            suffix += 1
        }
        usedUrls.insert(candidate.standardizedFileURL)
        return candidate
    }

    private func processSingleFile(
        itemId: UUID,
        inputUrl: URL,
        outputUrl: URL,
        fileIndex: Int,
        allInputUrls: [URL],
        useAdjacentTrackPadding: Bool,
        engine: FIRFilterEngine?,
        tapCount: Int,
        windowOption: FilterWindowOption,
        segmentSize: Int,
        isFloat: Bool,
        precisionMode: PrecisionMode,
        packedCoeffs: PackedCoeffs?,
        cachedNTTFilterData: inout NTTFilterData?,
        cachedCPUNTTFilterData: inout CPUNTTFilterData?,
        cancellationToken: CancellationToken
    ) throws {
        if cancellationToken.isCancelled { throw ProcessingCancelledError() }
        let totalFiles = allInputUrls.count
        let fileLabel = "[\(fileIndex + 1)/\(totalFiles)] \(inputUrl.lastPathComponent)"

        // 1. Read WAV file directly into GPU-shared MTLBuffers (or CPU Int32 arrays for CPU NTT mode)
        DispatchQueue.main.async {
            guard !cancellationToken.isCancelled else { return }
            self.updateFileStatus(id: itemId, status: .processing(0.0))
            self.setStatusMessage { localized("Loading %@...", fileLabel) }
            self.speedMessage = ""
        }

        let useNTTInput32 = precisionMode.usesNTT
        if !useNTTInput32 && packedCoeffs == nil {
            throw NSError(domain: "TrueOversample", code: 3, userInfo: [NSLocalizedDescriptionKey: localized("Failed to prepare filter coefficients")])
        }
        let tailZeroPad = useNTTInput32 ? 0 : Int(packedCoeffs!.dDiv8)

        let loaded = try WavAudioIO.loadInputBuffers(
            inputUrl: inputUrl,
            fileIndex: fileIndex,
            allInputUrls: allInputUrls,
            useAdjacentTrackPadding: useAdjacentTrackPadding,
            tapCount: tapCount,
            precisionMode: precisionMode,
            tailZeroPad: tailZeroPad,
            engine: engine,
            cancellationToken: cancellationToken
        )

        if cancellationToken.isCancelled { throw ProcessingCancelledError() }

        let duration = Double(loaded.frameCount) / loaded.sampleRate

        // 2. Prepare NTT filter (reuse if nttLen matches; release old buffers first when replacing)
        var nttFilterData: NTTFilterData? = nil
        var cpuNTTFilterData: CPUNTTFilterData? = nil
        if precisionMode == .defaultGPU {
            guard let engine = engine,
                  let neededLen = engine.recommendedNTTLength(tapNum: tapCount, origFrames: loaded.frameCount) else {
                throw NSError(domain: "TrueOversample", code: 3, userInfo: [NSLocalizedDescriptionKey: localized("Failed to calculate NTT filter length")])
            }
            if let cached = cachedNTTFilterData, cached.nttLen == neededLen && cached.windowOption == windowOption {
                nttFilterData = cached
            } else {
                cachedNTTFilterData = nil
                DispatchQueue.main.async {
                    guard !cancellationToken.isCancelled else { return }
                    self.setStatusMessage { localized("Preparing NTT filter for %@... (%@ / Taps: %ld)", fileLabel, windowOption.shortName, tapCount) }
                }
                guard let prepared = engine.prepareNTTFilter(tapNum: tapCount, origFrames: loaded.frameCount, windowOption: windowOption, cancellationToken: cancellationToken) else {
                    if cancellationToken.isCancelled { throw ProcessingCancelledError() }
                    throw NSError(domain: "TrueOversample", code: 3, userInfo: [NSLocalizedDescriptionKey: localized("Failed to prepare NTT filter")])
                }
                if cancellationToken.isCancelled { throw ProcessingCancelledError() }
                cachedNTTFilterData = prepared
                nttFilterData = prepared
            }
        } else if precisionMode == .compatible {
            guard let neededLen = CPUNTTFilterEngine.recommendedNTTLength(tapNum: tapCount, origFrames: loaded.frameCount) else {
                throw NSError(domain: "TrueOversample", code: 3, userInfo: [NSLocalizedDescriptionKey: localized("Failed to calculate NTT filter length")])
            }
            if let cached = cachedCPUNTTFilterData, cached.nttLen == neededLen && cached.windowOption == windowOption {
                cpuNTTFilterData = cached
            } else {
                cachedCPUNTTFilterData = nil
                DispatchQueue.main.async {
                    guard !cancellationToken.isCancelled else { return }
                    self.setStatusMessage { localized("Preparing NTT filter for %@... (%@ / Taps: %ld)", fileLabel, windowOption.shortName, tapCount) }
                }
                guard let prepared = CPUNTTFilterEngine.prepareNTTFilter(tapNum: tapCount, origFrames: loaded.frameCount, windowOption: windowOption, cancellationToken: cancellationToken) else {
                    if cancellationToken.isCancelled { throw ProcessingCancelledError() }
                    throw NSError(domain: "TrueOversample", code: 3, userInfo: [NSLocalizedDescriptionKey: localized("Failed to prepare NTT filter")])
                }
                if cancellationToken.isCancelled { throw ProcessingCancelledError() }
                cachedCPUNTTFilterData = prepared
                cpuNTTFilterData = prepared
            }
        }

        if cancellationToken.isCancelled { throw ProcessingCancelledError() }

        // 3. Create output WAV file and write header (UInt32 WAV for >2GB, RF64 for >4GB)
        let writer = try StreamingWavWriter(
            outputUrl: outputUrl,
            sourceSampleRate: loaded.sampleRate,
            channels: loaded.channels,
            sourceFrameCount: loaded.frameCount,
            isFloat: isFloat,
            cancellationToken: cancellationToken
        )
        defer {
            writer.cleanupIfNeeded()
        }

        // 4. 8x oversampling & filtering + sequential chunked file output
        let filterStartTime = Date()
        var progressHistory: [(time: Date, progress: Double)] = [(filterStartTime, 0.0)]
        let historyLock = NSLock()
        var lastReportedProgress = 0.0

        let targetRateLabel = AudioFileItem.formatSampleRate(Int(writer.targetSampleRate))
        DispatchQueue.main.async {
            guard !cancellationToken.isCancelled else { return }
            self.setStatusMessage { localized("Filtering & saving %@ (%@ / %ld ch)...", fileLabel, targetRateLabel, loaded.channels) }
        }

        let onProgressHandler: (Double) -> Void = { chunkProgress in
            guard !cancellationToken.isCancelled else { return }
            historyLock.lock()
            let shouldReport = (chunkProgress - lastReportedProgress) >= 0.01 || chunkProgress >= 1.0
            if shouldReport {
                lastReportedProgress = chunkProgress
            }
            historyLock.unlock()
            guard shouldReport else { return }

            DispatchQueue.main.async {
                guard !cancellationToken.isCancelled else { return }
                let fileProgress = chunkProgress * 0.99
                let overallProgress = (Double(fileIndex) + fileProgress) / Double(totalFiles)
                self.progress = overallProgress
                self.updateFileStatus(id: itemId, status: .processing(fileProgress))

                // Compute realtime speed multiplier
                let now = Date()
                historyLock.lock()
                progressHistory.append((now, fileProgress))

                let cutoff = now.addingTimeInterval(-3.3)
                let oldElements = progressHistory.filter { $0.time < cutoff }
                var newHistory = progressHistory.filter { $0.time >= cutoff }
                if let boundary = oldElements.last {
                    newHistory.insert(boundary, at: 0)
                }
                progressHistory = newHistory
                historyLock.unlock()

                let elapsedSinceStart = now.timeIntervalSince(filterStartTime)
                if elapsedSinceStart >= 3.0 {
                    if progressHistory.count >= 2 {
                        let first = progressHistory.first!
                        let last = progressHistory.last!
                        let dt = last.time.timeIntervalSince(first.time)
                        let dp = last.progress - first.progress
                        if dt > 0 {
                            let speed = (dp * duration) / dt
                            self.speedMessage = String(format: "%.2fx", speed)
                        }
                    } else if elapsedSinceStart > 0 {
                        let speed = (fileProgress * duration) / elapsedSinceStart
                        self.speedMessage = String(format: "%.2fx", speed)
                    }
                } else {
                    self.speedMessage = ""
                }
            }
        }

        let onChunk: ([UnsafePointer<Int32>], Int) throws -> Void = { channelPtrs, outFrames in
            try writer.writeInterleavedChunk(
                channelPtrs: channelPtrs,
                outFrames: outFrames,
                cancellationToken: cancellationToken
            )
        }

        if let cpuNTTData = cpuNTTFilterData {
            try CPUNTTFilterEngine.processFilterNTT(
                inputChannels: loaded.cpuInputChannels,
                totalInputFrames: loaded.totalInputFrames,
                validStartFrame: loaded.leftPadCount,
                frameCount: loaded.frameCount,
                nttData: cpuNTTData,
                isFloatOutput: isFloat,
                cancellationToken: cancellationToken,
                onProgress: onProgressHandler,
                onChunk: onChunk
            )
        } else if let nttData = nttFilterData, let engine = engine {
            try engine.processFilterNTT(
                inputBuffers: loaded.inputBuffers,
                totalInputFrames: loaded.totalInputFrames,
                validStartFrame: loaded.leftPadCount,
                frameCount: loaded.frameCount,
                nttData: nttData,
                isFloatOutput: isFloat,
                cancellationToken: cancellationToken,
                onProgress: onProgressHandler,
                onChunk: onChunk
            )
        } else if let packedCoeffs = packedCoeffs, let engine = engine {
            try engine.processFilterPacked(
                inputBuffers: loaded.inputBuffers,
                paddedInputSize: UInt32(loaded.totalInputFrames + tailZeroPad),
                validStartFrame: loaded.leftPadCount,
                frameCount: loaded.frameCount,
                packed: packedCoeffs,
                segmentSize: UInt32(segmentSize),
                isFloatOutput: isFloat,
                cancellationToken: cancellationToken,
                onProgress: onProgressHandler,
                onChunk: onChunk
            )
        } else {
            throw NSError(domain: "TrueOversample", code: 3, userInfo: [NSLocalizedDescriptionKey: localized("Failed to prepare filter coefficients")])
        }

        try writer.finish(cancellationToken: cancellationToken)
    }

    func startOversampling() {
        guard !isProcessing else { return }
        guard !fileItems.isEmpty else {
            self.setStatusMessage { localized("Error: No files selected") }
            return
        }

        if outputDirectoryUrl == nil {
            if !selectOutputDirectory() {
                self.setStatusMessage { localized("Output folder selection was cancelled") }
                return
            }
        }

        guard let outputDir = outputDirectoryUrl else {
            self.setStatusMessage { localized("No output folder selected") }
            return
        }

        for i in fileItems.indices {
            fileItems[i].status = .pending
        }
        let itemsToProcess = fileItems.map { (id: $0.id, url: $0.url) }
        let allInputUrls = itemsToProcess.map { $0.url }
        let totalFiles = itemsToProcess.count

        enforceConstraintsIfNeeded()

        let token = CancellationToken()
        self.cancellationToken = token
        self.isCancelling = false
        self.isProcessing = true
        self.progress = 0.0
        self.speedMessage = ""
        let tapCount = tapOptions[selectedTapCountIndex]
        let windowOption = self.selectedWindowOption
        let segmentSize = segmentSizeOptions[selectedSegmentSizeIndex]
        let isFloat = self.selectedOutputFormat == .float32
        let precisionMode: PrecisionMode = (requiresNTTMode && !self.selectedPrecisionMode.usesNTT) ? .defaultGPU : self.selectedPrecisionMode
        let useAdjacentTrackPadding = isGaplessDisabled ? false : self.useAdjacentTrackPadding

        ProcessingCoordinator.shared.beginWork(token: token) { [weak self] in
            self?.cancelOversampling()
        }

        // Run heavy processing on a background queue
        DispatchQueue.global(qos: .userInitiated).async {
            defer {
                ProcessingCoordinator.shared.endWork(token: token)
            }
            do {
                if token.isCancelled { throw ProcessingCancelledError() }
                try FileManager.default.createDirectory(at: outputDir, withIntermediateDirectories: true)

                let engine: FIRFilterEngine?
                if precisionMode == .compatible {
                    engine = nil
                } else {
                    DispatchQueue.main.async {
                        guard !token.isCancelled else { return }
                        self.setStatusMessage { localized("Initializing GPU filter engine...") }
                    }
                    engine = try FIRFilterEngine()
                }
                if token.isCancelled { throw ProcessingCancelledError() }

                var packedCoeffs: PackedCoeffs? = nil
                var cachedNTTFilterData: NTTFilterData? = nil
                var cachedCPUNTTFilterData: CPUNTTFilterData? = nil

                if !precisionMode.usesNTT {
                    guard let engine = engine else {
                        throw NSError(domain: "TrueOversample", code: 3, userInfo: [NSLocalizedDescriptionKey: localized("Failed to prepare filter coefficients")])
                    }
                    DispatchQueue.main.async {
                        guard !token.isCancelled else { return }
                        self.setStatusMessage { localized("Generating FIR filter coefficients... (%@ / Taps: %ld)", windowOption.shortName, tapCount) }
                    }
                    switch precisionMode {
                    case .conventional:
                        var coeffs = Array(repeating: FilterCoeff(hi: 0, lo: 0.0, padding: 0), count: tapCount)
                        guard createFilterCoeff(Int32(tapCount), windowOption.rawValue, &coeffs, token.rawPointer), !token.isCancelled else {
                            throw ProcessingCancelledError()
                        }
                        guard let prepared = engine.preparePackedCoeffs(coeffs: coeffs, zero: FilterCoeff(hi: 0, lo: 0, padding: 0), mode: .conventional) else {
                            throw NSError(domain: "TrueOversample", code: 3, userInfo: [NSLocalizedDescriptionKey: localized("Failed to transfer FIR filter coefficients to GPU")])
                        }
                        packedCoeffs = prepared
                    case .defaultGPU, .compatible:
                        break
                    }
                    if token.isCancelled { throw ProcessingCancelledError() }
                }

                var usedOutputUrls = Set<URL>()
                var successCount = 0
                var failCount = 0
                var lastSavedName = ""
                var wasCancelled = false

                for (index, item) in itemsToProcess.enumerated() {
                    if token.isCancelled {
                        wasCancelled = true
                        break
                    }
                    let outputUrl = self.makeUniqueOutputUrl(for: item.url, in: outputDir, usedUrls: &usedOutputUrls)
                    autoreleasepool {
                        do {
                            try self.processSingleFile(
                                itemId: item.id,
                                inputUrl: item.url,
                                outputUrl: outputUrl,
                                fileIndex: index,
                                allInputUrls: allInputUrls,
                                useAdjacentTrackPadding: useAdjacentTrackPadding,
                                engine: engine,
                                tapCount: tapCount,
                                windowOption: windowOption,
                                segmentSize: segmentSize,
                                isFloat: isFloat,
                                precisionMode: precisionMode,
                                packedCoeffs: packedCoeffs,
                                cachedNTTFilterData: &cachedNTTFilterData,
                                cachedCPUNTTFilterData: &cachedCPUNTTFilterData,
                                cancellationToken: token
                            )
                            successCount += 1
                            lastSavedName = outputUrl.lastPathComponent
                            DispatchQueue.main.async {
                                self.updateFileStatus(id: item.id, status: .completed(outputUrl.lastPathComponent))
                                self.progress = Double(index + 1) / Double(totalFiles)
                            }
                        } catch is ProcessingCancelledError {
                            wasCancelled = true
                            DispatchQueue.main.async {
                                self.updateFileStatus(id: item.id, status: .cancelled)
                            }
                        } catch {
                            if token.isCancelled {
                                wasCancelled = true
                                DispatchQueue.main.async {
                                    self.updateFileStatus(id: item.id, status: .cancelled)
                                }
                            } else {
                                failCount += 1
                                DispatchQueue.main.async {
                                    self.updateFileStatus(id: item.id, status: .failed(error.localizedDescription))
                                    self.progress = Double(index + 1) / Double(totalFiles)
                                }
                            }
                        }
                    }
                    if wasCancelled || token.isCancelled {
                        wasCancelled = true
                        break
                    }
                }

                DispatchQueue.main.async {
                    if wasCancelled || token.isCancelled {
                        if successCount == 0 && failCount == 0 {
                            self.setStatusMessage { localized("Processing cancelled") }
                        } else if failCount == 0 {
                            self.setStatusMessage { localized("Processing cancelled (Completed: %ld)", successCount) }
                        } else {
                            self.setStatusMessage { localized("Processing cancelled (Completed: %ld / Errors: %ld)", successCount, failCount) }
                        }
                    } else if failCount == 0 {
                        if totalFiles == 1 {
                            self.setStatusMessage { localized("Done! Saved to: %@/%@", outputDir.lastPathComponent, lastSavedName) }
                        } else {
                            self.setStatusMessage { localized("Done! Saved %ld file(s) to %@", successCount, outputDir.lastPathComponent) }
                        }
                        self.progress = 1.0
                    } else {
                        self.setStatusMessage { localized("Done (Succeeded: %ld / Errors: %ld)", successCount, failCount) }
                        self.progress = successCount > 0 ? 1.0 : 0.0
                    }
                    self.speedMessage = ""
                    self.isCancelling = false
                    self.isProcessing = false
                    self.cancellationToken = nil
                }
            } catch is ProcessingCancelledError {
                DispatchQueue.main.async {
                    self.setStatusMessage { localized("Processing cancelled") }
                    self.speedMessage = ""
                    self.isCancelling = false
                    self.isProcessing = false
                    self.cancellationToken = nil
                }
            } catch {
                DispatchQueue.main.async {
                    if token.isCancelled {
                        self.setStatusMessage { localized("Processing cancelled") }
                    } else {
                        let errorDesc = error.localizedDescription
                        self.setStatusMessage { localized("An error occurred: %@", errorDesc) }
                        self.progress = 0.0
                    }
                    self.speedMessage = ""
                    self.isCancelling = false
                    self.isProcessing = false
                    self.cancellationToken = nil
                }
            }
        }
    }
}
