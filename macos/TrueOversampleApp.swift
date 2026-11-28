//
//  TrueOversampleApp.swift
//  TrueOversample
//
//  Copyright (c) 2026 AEAX
//  https://github.com/AEAX-Dev
//

import SwiftUI
import AppKit
import UniformTypeIdentifiers

enum AppLanguage: String, CaseIterable, Identifiable {
    case english = "en"
    case japanese = "ja"

    var id: String { rawValue }

    var displayName: String {
        switch self {
        case .english: return "English"
        case .japanese: return "日本語"
        }
    }

    var locale: Locale {
        Locale(identifier: rawValue)
    }
}

final class LanguageManager: ObservableObject {
    static let shared = LanguageManager()

    private static let languageKey = "AppLanguage"

    private let lock = NSLock()
    private var currentBundle: Bundle
    private var currentLocale: Locale

    @Published var currentLanguage: AppLanguage {
        willSet {
            guard newValue != currentLanguage else { return }
            let bundle = Self.bundle(for: newValue)
            let locale = newValue.locale
            lock.lock()
            currentBundle = bundle
            currentLocale = locale
            lock.unlock()
            UserDefaults.standard.set(newValue.rawValue, forKey: Self.languageKey)
            UserDefaults.standard.set([newValue.rawValue], forKey: "AppleLanguages")
        }
    }

    private init() {
        let initialLanguage = Self.resolveInitialLanguage()
        self.currentBundle = Self.bundle(for: initialLanguage)
        self.currentLocale = initialLanguage.locale
        self.currentLanguage = initialLanguage
    }

    private static func resolveInitialLanguage() -> AppLanguage {
        if let saved = UserDefaults.standard.string(forKey: languageKey),
           let language = AppLanguage(rawValue: saved) {
            return language
        }
        if let preferred = Locale.preferredLanguages.first,
           preferred.lowercased().hasPrefix("ja") {
            return .japanese
        }
        return .english
    }

    private static func bundle(for language: AppLanguage) -> Bundle {
        if let path = Bundle.main.path(forResource: language.rawValue, ofType: "lproj"),
           let bundle = Bundle(path: path) {
            return bundle
        }
        return Bundle.main
    }

    func localizedString(forKey key: String) -> String {
        lock.lock()
        let bundle = currentBundle
        lock.unlock()
        return bundle.localizedString(forKey: key, value: key, table: nil)
    }

    func localizedString(forKey key: String, arguments: [CVarArg]) -> String {
        lock.lock()
        let bundle = currentBundle
        let locale = currentLocale
        lock.unlock()
        let format = bundle.localizedString(forKey: key, value: key, table: nil)
        return String(format: format, locale: locale, arguments: arguments)
    }
}

func localized(_ key: String) -> String {
    LanguageManager.shared.localizedString(forKey: key)
}

func localized(_ key: String, _ args: CVarArg...) -> String {
    LanguageManager.shared.localizedString(forKey: key, arguments: args)
}

struct ProcessingCancelledError: Error {}

final class CancellationToken {
    private let flagPtr: UnsafeMutablePointer<UInt8>

    init() {
        flagPtr = .allocate(capacity: 1)
        flagPtr.initialize(to: 0)
    }

    deinit {
        flagPtr.deinitialize(count: 1)
        flagPtr.deallocate()
    }

    var isCancelled: Bool {
        cancelFlagLoad(flagPtr)
    }

    var rawPointer: UnsafePointer<UInt8> {
        UnsafePointer(flagPtr)
    }

    func cancel() {
        cancelFlagSet(flagPtr, true)
    }
}

final class ProcessingCoordinator {
    static let shared = ProcessingCoordinator()

    private struct ActiveWork {
        let token: CancellationToken
        let onCancel: () -> Void
    }

    private let lock = NSLock()
    private var activeWorks: [ObjectIdentifier: ActiveWork] = [:]
    private var incompleteFileUrls: Set<URL> = []
    private var pendingTerminationReply: (() -> Void)? = nil
    private var skipNextTerminationPrompt: Bool = false
    private var signalSources: [DispatchSourceSignal] = []

    private init() {}

    func installSignalHandlers() {
        lock.lock()
        let alreadyInstalled = !signalSources.isEmpty
        lock.unlock()
        guard !alreadyInstalled else { return }

        var sources: [DispatchSourceSignal] = []
        for sig in [SIGTERM, SIGINT] {
            signal(sig, SIG_IGN)
            let source = DispatchSource.makeSignalSource(signal: sig, queue: .main)
            source.setEventHandler { [weak self] in
                self?.requestTerminationWithoutPrompt()
            }
            source.resume()
            sources.append(source)
        }
        lock.lock()
        signalSources = sources
        lock.unlock()
    }

    func requestTerminationWithoutPrompt() {
        lock.lock()
        skipNextTerminationPrompt = true
        lock.unlock()
        DispatchQueue.main.async {
            NSApp.terminate(nil)
        }
    }

    func confirmAbortAlert(actionTitle: String, messageText: String) -> Bool {
        let alert = NSAlert()
        alert.alertStyle = .warning
        alert.messageText = messageText
        alert.informativeText = localized("Oversampling is currently in progress. Aborting will cancel processing and delete incomplete output files.")
        let continueButton = alert.addButton(withTitle: localized("Continue Converting"))
        let abortButton = alert.addButton(withTitle: actionTitle)
        abortButton.hasDestructiveAction = true
        continueButton.keyEquivalent = "\r"
        return alert.runModal() == .alertSecondButtonReturn
    }

    func beginWork(token: CancellationToken, onCancel: @escaping () -> Void) {
        lock.lock()
        activeWorks[ObjectIdentifier(token)] = ActiveWork(token: token, onCancel: onCancel)
        lock.unlock()
    }

    func endWork(token: CancellationToken) {
        lock.lock()
        activeWorks.removeValue(forKey: ObjectIdentifier(token))
        let reply = activeWorks.isEmpty ? pendingTerminationReply : nil
        if reply != nil {
            pendingTerminationReply = nil
        }
        lock.unlock()

        if let reply = reply {
            DispatchQueue.main.async {
                reply()
            }
        }
    }

    func registerIncompleteFile(_ url: URL) {
        lock.lock()
        incompleteFileUrls.insert(url)
        lock.unlock()
    }

    func unregisterIncompleteFile(_ url: URL) {
        lock.lock()
        incompleteFileUrls.remove(url)
        lock.unlock()
    }

    func cleanupAllIncompleteFiles() {
        lock.lock()
        let urls = incompleteFileUrls
        incompleteFileUrls.removeAll()
        lock.unlock()

        for url in urls {
            try? FileManager.default.removeItem(at: url)
        }
    }

    func handleApplicationShouldTerminate(_ sender: NSApplication) -> NSApplication.TerminateReply {
        lock.lock()
        let skipPrompt = skipNextTerminationPrompt
        skipNextTerminationPrompt = false
        let hasActiveWork = !activeWorks.isEmpty
        let allAlreadyCancelled = hasActiveWork && activeWorks.values.allSatisfy { $0.token.isCancelled }
        lock.unlock()

        if !hasActiveWork {
            cleanupAllIncompleteFiles()
            return .terminateNow
        }

        if !skipPrompt && !allAlreadyCancelled {
            let shouldAbort = confirmAbortAlert(
                actionTitle: localized("Abort and Quit"),
                messageText: localized("Abort conversion and quit?")
            )
            if !shouldAbort {
                return .terminateCancel
            }
        }

        lock.lock()
        let works = Array(activeWorks.values)
        if works.isEmpty {
            lock.unlock()
            cleanupAllIncompleteFiles()
            return .terminateNow
        }

        for work in works {
            work.token.cancel()
        }

        var replied = false
        let replyOnce: () -> Void = { [weak self] in
            guard let self = self else { return }
            self.lock.lock()
            let shouldReply = !replied
            replied = true
            self.pendingTerminationReply = nil
            self.lock.unlock()
            guard shouldReply else { return }
            self.cleanupAllIncompleteFiles()
            sender.reply(toApplicationShouldTerminate: true)
        }
        pendingTerminationReply = replyOnce
        lock.unlock()

        for work in works {
            work.onCancel()
        }

        // Set a timeout so app termination does not hang if waiting for GPU work takes too long
        DispatchQueue.main.asyncAfter(deadline: .now() + 5.0) {
            replyOnce()
        }

        return .terminateLater
    }
}

final class AppDelegate: NSObject, NSApplicationDelegate {
    func applicationDidFinishLaunching(_ notification: Notification) {
        ProcessingCoordinator.shared.installSignalHandlers()
    }

    func applicationShouldTerminateAfterLastWindowClosed(_ sender: NSApplication) -> Bool {
        return true
    }

    func applicationShouldTerminate(_ sender: NSApplication) -> NSApplication.TerminateReply {
        return ProcessingCoordinator.shared.handleApplicationShouldTerminate(sender)
    }

    func applicationWillTerminate(_ notification: Notification) {
        ProcessingCoordinator.shared.cleanupAllIncompleteFiles()
    }
}

private final class WindowCloseDelegateProxy: NSObject, NSWindowDelegate {
    weak var originalDelegate: NSWindowDelegate?
    var shouldCloseHandler: ((NSWindow) -> Bool)?

    func windowShouldClose(_ sender: NSWindow) -> Bool {
        if let handler = shouldCloseHandler, !handler(sender) {
            return false
        }
        return originalDelegate?.windowShouldClose?(sender) ?? true
    }

    override func responds(to aSelector: Selector!) -> Bool {
        if super.responds(to: aSelector) {
            return true
        }
        return originalDelegate?.responds(to: aSelector) ?? false
    }

    override func forwardingTarget(for aSelector: Selector!) -> Any? {
        if let orig = originalDelegate, orig.responds(to: aSelector) {
            return orig
        }
        return super.forwardingTarget(for: aSelector)
    }
}

private struct WindowCloseInterceptor: NSViewRepresentable {
    final class HostingObserverView: NSView {
        var onWindowAttached: ((NSWindow) -> Void)?

        override func viewDidMoveToWindow() {
            super.viewDidMoveToWindow()
            if let window = window {
                onWindowAttached?(window)
            }
        }
    }

    let shouldClose: (NSWindow) -> Bool

    func makeCoordinator() -> WindowCloseDelegateProxy {
        WindowCloseDelegateProxy()
    }

    func makeNSView(context: Context) -> HostingObserverView {
        let view = HostingObserverView()
        let proxy = context.coordinator
        view.onWindowAttached = { window in
            attach(to: window, proxy: proxy)
        }
        return view
    }

    func updateNSView(_ nsView: HostingObserverView, context: Context) {
        let proxy = context.coordinator
        proxy.shouldCloseHandler = shouldClose
        nsView.onWindowAttached = { window in
            attach(to: window, proxy: proxy)
        }
        if let window = nsView.window {
            attach(to: window, proxy: proxy)
        }
    }

    private func attach(to window: NSWindow, proxy: WindowCloseDelegateProxy) {
        proxy.shouldCloseHandler = shouldClose
        if window.delegate !== proxy {
            proxy.originalDelegate = window.delegate
            window.delegate = proxy
        }
    }
}

private final class StyledPopUpButtonCell: NSPopUpButtonCell {
    var compactMenuWidth: Bool = false

    override func attachPopUp(withFrame cellFrame: NSRect, in controlView: NSView) {
        if compactMenuWidth {
            menu?.minimumWidth = 0
            var adjusted = cellFrame
            adjusted.size.width = 1
            super.attachPopUp(withFrame: adjusted, in: controlView)
        } else {
            super.attachPopUp(withFrame: cellFrame, in: controlView)
        }
    }

    override func drawTitle(_ title: NSAttributedString, withFrame frame: NSRect, in controlView: NSView) -> NSRect {
        let mutable = NSMutableAttributedString(attributedString: title)
        let paragraphStyle = NSMutableParagraphStyle()
        paragraphStyle.alignment = alignment
        paragraphStyle.lineBreakMode = lineBreakMode
        mutable.addAttribute(.paragraphStyle, value: paragraphStyle, range: NSRange(location: 0, length: mutable.length))
        return super.drawTitle(mutable, withFrame: frame, in: controlView)
    }
}

private final class StyledNSPopUpButton: NSPopUpButton {
    override class var cellClass: AnyClass? {
        get { StyledPopUpButtonCell.self }
        set {}
    }
}

private struct StyledPopUpButton: NSViewRepresentable {
    let items: [String]
    @Binding var selection: Int
    var buttonAlignment: NSTextAlignment = .left
    var menuAlignment: NSTextAlignment = .left
    var usesMonospacedDigits: Bool = false
    var compactMenuWidth: Bool = false
    var fixedWidth: CGFloat? = nil
    @Environment(\.isEnabled) private var isEnabled

    private static func resolvedFont(usesMonospacedDigits: Bool) -> NSFont {
        usesMonospacedDigits
            ? NSFont.monospacedDigitSystemFont(ofSize: NSFont.systemFontSize, weight: .regular)
            : NSFont.systemFont(ofSize: NSFont.systemFontSize)
    }

    static func fittingWidth(for items: [String], usesMonospacedDigits: Bool = false) -> CGFloat {
        let button = StyledNSPopUpButton(frame: .zero, pullsDown: false)
        button.controlSize = .regular
        button.font = resolvedFont(usesMonospacedDigits: usesMonospacedDigits)
        button.addItems(withTitles: items)
        return ceil(button.fittingSize.width)
    }

    final class Coordinator: NSObject {
        var selection: Binding<Int>
        var currentItems: [String] = []
        var currentMenuAlignment: NSTextAlignment = .left
        var currentMonospaced: Bool = false

        init(selection: Binding<Int>) {
            self.selection = selection
        }

        @objc func selectionChanged(_ sender: NSPopUpButton) {
            let index = sender.indexOfSelectedItem
            if index >= 0, selection.wrappedValue != index {
                selection.wrappedValue = index
            }
        }
    }

    func makeCoordinator() -> Coordinator {
        Coordinator(selection: $selection)
    }

    func makeNSView(context: Context) -> NSPopUpButton {
        let button = StyledNSPopUpButton(frame: .zero, pullsDown: false)
        (button.cell as? StyledPopUpButtonCell)?.compactMenuWidth = compactMenuWidth
        button.alignment = buttonAlignment
        button.controlSize = .regular
        button.font = Self.resolvedFont(usesMonospacedDigits: usesMonospacedDigits)
        button.setContentHuggingPriority(.defaultHigh, for: .vertical)
        button.setContentCompressionResistancePriority(.required, for: .vertical)
        button.target = context.coordinator
        button.action = #selector(Coordinator.selectionChanged(_:))
        populateItems(on: button, coordinator: context.coordinator)
        selectCurrentItem(on: button)
        button.isEnabled = isEnabled
        return button
    }

    func updateNSView(_ nsView: NSPopUpButton, context: Context) {
        context.coordinator.selection = $selection
        (nsView.cell as? StyledPopUpButtonCell)?.compactMenuWidth = compactMenuWidth
        nsView.alignment = buttonAlignment
        nsView.font = Self.resolvedFont(usesMonospacedDigits: usesMonospacedDigits)
        if context.coordinator.currentItems != items
            || context.coordinator.currentMenuAlignment != menuAlignment
            || context.coordinator.currentMonospaced != usesMonospacedDigits {
            populateItems(on: nsView, coordinator: context.coordinator)
        }
        selectCurrentItem(on: nsView)
        nsView.isEnabled = isEnabled
    }

    func sizeThatFits(_ proposal: ProposedViewSize, nsView: NSPopUpButton, context: Context) -> CGSize? {
        let fitting = nsView.fittingSize
        let targetWidth = fixedWidth ?? fitting.width
        if let proposedWidth = proposal.width {
            return CGSize(width: min(proposedWidth, targetWidth), height: fitting.height)
        }
        return CGSize(width: targetWidth, height: fitting.height)
    }

    private func populateItems(on button: NSPopUpButton, coordinator: Coordinator) {
        button.removeAllItems()
        if menuAlignment != .left || usesMonospacedDigits {
            let paragraphStyle = NSMutableParagraphStyle()
            paragraphStyle.alignment = menuAlignment
            let attributes: [NSAttributedString.Key: Any] = [
                .font: Self.resolvedFont(usesMonospacedDigits: usesMonospacedDigits),
                .paragraphStyle: paragraphStyle
            ]
            for title in items {
                let item = NSMenuItem(title: title, action: nil, keyEquivalent: "")
                item.attributedTitle = NSAttributedString(string: title, attributes: attributes)
                button.menu?.addItem(item)
            }
        } else {
            button.addItems(withTitles: items)
        }
        button.invalidateIntrinsicContentSize()
        coordinator.currentItems = items
        coordinator.currentMenuAlignment = menuAlignment
        coordinator.currentMonospaced = usesMonospacedDigits
    }

    private func selectCurrentItem(on button: NSPopUpButton) {
        guard selection >= 0, selection < button.numberOfItems else { return }
        if button.indexOfSelectedItem != selection {
            button.selectItem(at: selection)
        }
    }
}

struct ContentView: View {
    private static var cachedSharedPickerWidth: [AppLanguage: CGFloat] = [:]

    @StateObject private var core = TrueOversampleCore()
    @ObservedObject private var languageManager = LanguageManager.shared
    @State private var isTargeted: Bool = false

    private var tapOptionTitles: [String] {
        core.tapOptions.map { String($0) }
    }

    private var windowOptionTitles: [String] {
        [
            localized("Hann (Default)"),
            localized("Kaiser (β=15.0)"),
            localized("Kaiser (β=18.0)"),
            localized("Kaiser (β=22.0)")
        ]
    }

    private var outputFormatTitles: [String] {
        [
            localized("32-bit Int (Default)"),
            localized("32-bit Float")
        ]
    }

    private var sharedPickerWidth: CGFloat {
        let lang = languageManager.currentLanguage
        if let cached = Self.cachedSharedPickerWidth[lang] {
            return cached
        }
        let width = max(
            StyledPopUpButton.fittingWidth(for: tapOptionTitles, usesMonospacedDigits: true),
            StyledPopUpButton.fittingWidth(for: windowOptionTitles),
            StyledPopUpButton.fittingWidth(for: outputFormatTitles)
        )
        Self.cachedSharedPickerWidth[lang] = width
        return width
    }

    private var windowOptionIndexBinding: Binding<Int> {
        let options = FilterWindowOption.allCases
        return Binding(
            get: { options.firstIndex(of: core.selectedWindowOption) ?? 0 },
            set: { index in
                if options.indices.contains(index) {
                    core.selectedWindowOption = options[index]
                }
            }
        )
    }

    private var outputFormatIndexBinding: Binding<Int> {
        let options: [OutputFormatOption] = [.int32, .float32]
        return Binding(
            get: { options.firstIndex(of: core.selectedOutputFormat) ?? 0 },
            set: { index in
                if options.indices.contains(index) {
                    core.selectedOutputFormat = options[index]
                }
            }
        )
    }
    
    private var startButtonTitle: String {
        if core.fileItems.count > 1 {
            return localized("Start 8x Oversampling (%ld files)", core.fileItems.count)
        }
        return localized("Start 8x Oversampling")
    }
    
    private func handleDrop(providers: [NSItemProvider]) -> Bool {
        guard !core.isProcessing, !providers.isEmpty else { return false }
        
        let group = DispatchGroup()
        let lock = NSLock()
        var results = Array<URL?>(repeating: nil, count: providers.count)
        var acceptedAny = false
        
        for (index, provider) in providers.enumerated() {
            guard provider.canLoadObject(ofClass: URL.self) else { continue }
            acceptedAny = true
            group.enter()
            _ = provider.loadObject(ofClass: URL.self) { url, _ in
                if let url = url {
                    lock.lock()
                    results[index] = url
                    lock.unlock()
                }
                group.leave()
            }
        }
        
        guard acceptedAny else { return false }
        
        group.notify(queue: .main) {
            let urls = results.compactMap { $0 }
            core.addFiles(from: urls)
        }
        return true
    }
    
    var body: some View {
        VStack(spacing: 16) {
            // Drag & drop / file list area
            Group {
                if core.fileItems.isEmpty {
                    VStack(spacing: 12) {
                        Image(systemName: "music.note.list")
                            .font(.system(size: 40))
                            .foregroundColor(isTargeted ? .cyan : .gray)
                            .scaleEffect(isTargeted ? 1.1 : 1.0)
                            .animation(.spring(response: 0.3, dampingFraction: 0.5), value: isTargeted)
                        
                        Text(localized("Drag & drop WAV files here (multiple files supported)"))
                            .font(.body)
                            .foregroundColor(.gray)
                        
                        Button(action: {
                            core.selectFiles()
                        }) {
                            Text(localized("Select Files..."))
                                .fontWeight(.medium)
                                .foregroundColor(.cyan)
                                .padding(.horizontal, 16)
                                .padding(.vertical, 6)
                                .background(
                                    RoundedRectangle(cornerRadius: 8)
                                        .stroke(Color.cyan, lineWidth: 1.5)
                                )
                        }
                        .buttonStyle(.plain)
                        .disabled(core.isProcessing)
                    }
                    .frame(maxWidth: .infinity, maxHeight: .infinity)
                } else {
                    VStack(spacing: 0) {
                        HStack(spacing: 8) {
                            Image(systemName: "music.note.list")
                                .foregroundColor(.cyan)
                            Text(localized("Target Files (%ld)", core.fileItems.count))
                                .font(.subheadline.weight(.semibold))
                                .foregroundColor(.primary)
                            
                            Spacer()
                            
                            if core.fileItems.count > 1 {
                                Button(action: {
                                    core.sortFilesByName()
                                }) {
                                    Label(localized("Sort by Name"), systemImage: "arrow.up.arrow.down")
                                        .font(.caption.weight(.medium))
                                        .foregroundColor(.secondary)
                                        .padding(.horizontal, 8)
                                        .padding(.vertical, 4)
                                        .background(
                                            RoundedRectangle(cornerRadius: 6)
                                                .stroke(Color.gray.opacity(0.45), lineWidth: 1)
                                        )
                                }
                                .buttonStyle(.plain)
                                .disabled(core.isProcessing)
                                .help(localized("Sort files in natural filename order"))
                            }
                            
                            Button(action: {
                                core.selectFiles()
                            }) {
                                Label(localized("Add"), systemImage: "plus")
                                    .font(.caption.weight(.medium))
                                    .foregroundColor(.cyan)
                                    .padding(.horizontal, 10)
                                    .padding(.vertical, 4)
                                    .background(
                                        RoundedRectangle(cornerRadius: 6)
                                            .stroke(Color.cyan.opacity(0.8), lineWidth: 1)
                                    )
                            }
                            .buttonStyle(.plain)
                            .disabled(core.isProcessing)
                            
                            Button(action: {
                                core.clearFiles()
                            }) {
                                Text(localized("Clear"))
                                    .font(.caption.weight(.medium))
                                    .foregroundColor(.secondary)
                                    .padding(.horizontal, 10)
                                    .padding(.vertical, 4)
                                    .background(
                                        RoundedRectangle(cornerRadius: 6)
                                            .stroke(Color.gray.opacity(0.45), lineWidth: 1)
                                    )
                            }
                            .buttonStyle(.plain)
                            .disabled(core.isProcessing)
                        }
                        .padding(.horizontal, 12)
                        .padding(.vertical, 8)
                        
                        Divider()
                            .background(Color.primary.opacity(0.1))
                        
                        ScrollView {
                            LazyVStack(spacing: 4) {
                                ForEach(Array(core.fileItems.enumerated()), id: \.element.id) { index, item in
                                    fileRow(item, index: index)
                                }
                            }
                            .padding(8)
                        }
                    }
                }
            }
            .frame(maxWidth: .infinity)
            .frame(height: 210)
            .background(
                RoundedRectangle(cornerRadius: 16)
                    .fill(
                        isTargeted
                        ? Color.cyan.opacity(0.08)
                        : Color(nsColor: .windowBackgroundColor).opacity(0.15)
                    )
                    .overlay(
                        RoundedRectangle(cornerRadius: 16)
                            .stroke(
                                isTargeted ? Color.cyan : Color.gray.opacity(0.4),
                                style: StrokeStyle(lineWidth: 2, dash: [6, 4])
                            )
                    )
            )
            .onDrop(of: [.fileURL], isTargeted: $isTargeted) { providers in
                handleDrop(providers: providers)
            }
            
            // Output directory setting
            HStack(spacing: 8) {
                Text(localized("Output Folder:"))
                    .font(.body)
                    .foregroundColor(.primary)
                
                Spacer()
                
                if let outputDir = core.outputDirectoryUrl {
                    HStack(spacing: 4) {
                        Image(systemName: "folder.fill")
                            .font(.caption)
                            .foregroundColor(.cyan)
                        Text(outputDir.lastPathComponent)
                            .font(.callout)
                            .foregroundColor(.primary)
                            .lineLimit(1)
                            .truncationMode(.middle)
                    }
                    .frame(maxWidth: 200, alignment: .trailing)
                    .help(outputDir.path)
                } else {
                    Text(localized("Not selected (prompt on start)"))
                        .font(.callout)
                        .foregroundColor(.secondary)
                }
                
                Button(action: {
                    core.selectOutputDirectory()
                }) {
                    Text(localized("Choose..."))
                        .font(.callout.weight(.medium))
                        .foregroundColor(.cyan)
                        .padding(.horizontal, 12)
                        .padding(.vertical, 4)
                        .background(
                            RoundedRectangle(cornerRadius: 6)
                                .stroke(Color.cyan, lineWidth: 1)
                        )
                }
                .buttonStyle(.plain)
                .disabled(core.isProcessing)
            }
            .padding(.horizontal, 8)
            
            // Filter tap count setting
            HStack {
                Text(localized("Filter Taps:"))
                    .font(.body)
                    .foregroundColor(.primary)
                
                Spacer()
                
                StyledPopUpButton(
                    items: tapOptionTitles,
                    selection: $core.selectedTapCountIndex,
                    buttonAlignment: .left,
                    menuAlignment: .right,
                    usesMonospacedDigits: true,
                    compactMenuWidth: true,
                    fixedWidth: sharedPickerWidth
                )
                .disabled(core.isProcessing)
            }
            .padding(.horizontal, 8)
            
            // Window function setting
            HStack {
                Text(localized("Window Function:"))
                    .font(.body)
                    .foregroundColor(.primary)
                
                Spacer()
                
                StyledPopUpButton(
                    items: windowOptionTitles,
                    selection: windowOptionIndexBinding,
                    fixedWidth: sharedPickerWidth
                )
                .disabled(core.isProcessing)
            }
            .padding(.horizontal, 8)
            .help(localized("Hann: standard / Kaiser β=15.0: ~-144 dB (~24-bit) / Kaiser β=18.0: ~-171 dB (~28-bit) / Kaiser β=22.0: ~-207 dB (~32-bit / FP32)"))
            
            // Output format setting
            HStack {
                Text(localized("Output Format:"))
                    .font(.body)
                    .foregroundColor(.primary)
                
                Spacer()
                
                StyledPopUpButton(
                    items: outputFormatTitles,
                    selection: outputFormatIndexBinding,
                    fixedWidth: sharedPickerWidth
                )
                .disabled(core.isProcessing)
            }
            .padding(.horizontal, 8)
            
            // Processing mode setting
            VStack(alignment: .leading, spacing: 2) {
                HStack {
                    Text(localized("Processing Mode:"))
                        .font(.body)
                        .foregroundColor(.primary)
                    
                    Spacer()
                    
                    Picker("", selection: $core.selectedPrecisionMode) {
                        Text("Default (Ultra precision, GPU, NTT)").tag(PrecisionMode.defaultGPU)
                        Text("Compatible (Ultra precision, CPU, NTT)").tag(PrecisionMode.compatible)
                        if !core.requiresNTTMode {
                            Text("Conventional (High precision, GPU, Multiply-Accumulate)").tag(PrecisionMode.conventional)
                        }
                    }
                    .labelsHidden()
                    .pickerStyle(.menu)
                    .frame(width: 380, alignment: .trailing)
                    .disabled(core.isProcessing)
                }
                if core.requiresNTTMode {
                    Text(localized("Restricted to NTT mode (Default / Compatible) because 24-bit / 32-bit WAV files are included"))
                        .font(.caption)
                        .foregroundColor(.cyan)
                }
            }
            .padding(.horizontal, 8)
            
            // Direct summation count setting
            HStack {
                Text(localized("Direct Sum Count:"))
                    .font(.body)
                    .foregroundColor(.primary)
                
                Spacer()
                
                Picker("", selection: $core.selectedSegmentSizeIndex) {
                    Text(localized("2 (Segment: 16 / Highest)")).tag(0)
                    Text(localized("4 (Segment: 32)")).tag(1)
                    Text(localized("8 (Segment: 64)")).tag(2)
                    Text(localized("16 (Segment: 128)")).tag(3)
                    Text(localized("32 (Segment: 256)")).tag(4)
                    Text(localized("64 (Segment: 512)")).tag(5)
                    Text(localized("128 (Segment: 1,024 / Recommended)")).tag(6)
                    Text(localized("256 (Segment: 2,048)")).tag(7)
                    Text(localized("512 (Segment: 4,096)")).tag(8)
                }
                .labelsHidden()
                .pickerStyle(.menu)
                .id(languageManager.currentLanguage)
                .frame(width: 240, alignment: .trailing)
                .disabled(core.isProcessing || core.selectedPrecisionMode.usesNTT)
            }
            .opacity(core.selectedPrecisionMode.usesNTT ? 0.45 : 1.0)
            .padding(.horizontal, 8)
            
            // Adjacent track referencing (gapless processing) setting
            HStack {
                VStack(alignment: .leading, spacing: 2) {
                    Text(localized("Adjacent Track Reference (Gapless):"))
                        .font(.body)
                        .foregroundColor(.primary)
                    if let disabledReason = core.gaplessDisabledReason {
                        Text(disabledReason)
                            .font(.caption)
                            .foregroundColor(.orange)
                    } else {
                        Text(localized("Reference adjacent tracks instead of zero-padding track edges"))
                            .font(.caption)
                            .foregroundColor(.secondary)
                    }
                }
                
                Spacer()
                
                Toggle("", isOn: $core.useAdjacentTrackPadding)
                    .labelsHidden()
                    .toggleStyle(.switch)
                    .controlSize(.small)
                    .disabled(core.isProcessing || core.isGaplessDisabled)
            }
            .padding(.horizontal, 8)
            .help(localized("When processing multiple files, pads the start with the previous track's end and the end with the next track's start"))
            
            Divider()
                .background(Color.primary.opacity(0.1))
            
            // Progress UI
            VStack(spacing: 10) {
                HStack {
                    Text(core.statusMessage)
                        .font(.callout)
                        .foregroundColor(.gray)
                        .lineLimit(2)
                    Spacer()
                    if core.isProcessing {
                        VStack(alignment: .trailing, spacing: 2) {
                            Text("\(Int(core.progress * 100))%")
                                .font(.body)
                                .foregroundColor(.cyan)
                            if !core.speedMessage.isEmpty {
                                Text(core.speedMessage)
                                    .font(.system(.caption, design: .monospaced))
                                    .foregroundColor(.gray)
                            }
                        }
                    }
                }
                
                // Neon-blue gradient progress bar
                GeometryReader { geo in
                    ZStack(alignment: .leading) {
                        Capsule()
                            .fill(Color.primary.opacity(0.10))
                            .frame(height: 8)
                        
                        Capsule()
                            .fill(
                                LinearGradient(
                                    gradient: Gradient(colors: core.isCancelling ? [.orange, .red] : [.cyan, .blue]),
                                    startPoint: .leading,
                                    endPoint: .trailing
                                )
                            )
                            .frame(width: geo.size.width * CGFloat(core.progress), height: 8)
                            .animation(.easeOut(duration: 0.15), value: core.progress)
                    }
                }
                .frame(height: 8)
            }
            
            // Start / Stop button
            if core.isProcessing {
                Button(action: {
                    core.cancelOversampling()
                }) {
                    HStack(spacing: 8) {
                        Image(systemName: "stop.fill")
                            .font(.subheadline.weight(.semibold))
                        Text(core.isCancelling ? localized("Stopping...") : localized("Stop Processing"))
                            .font(.headline)
                    }
                    .foregroundColor(core.isCancelling ? .secondary : .white)
                    .frame(maxWidth: .infinity)
                    .frame(height: 44)
                    .background(
                        RoundedRectangle(cornerRadius: 10)
                            .fill(
                                core.isCancelling
                                ? AnyShapeStyle(Color.gray.opacity(0.3))
                                : AnyShapeStyle(LinearGradient(colors: [.orange, .red], startPoint: .topLeading, endPoint: .bottomTrailing))
                            )
                    )
                }
                .buttonStyle(.plain)
                .disabled(core.isCancelling)
                .keyboardShortcut(".", modifiers: .command)
                .help(localized("Stop conversion in progress (⌘.)"))
                .padding(.bottom, 4)
            } else {
                Button(action: {
                    core.startOversampling()
                }) {
                    Text(startButtonTitle)
                        .font(.headline)
                        .foregroundColor(core.fileItems.isEmpty ? .secondary : .white)
                        .frame(maxWidth: .infinity)
                        .frame(height: 44)
                        .background(
                            RoundedRectangle(cornerRadius: 10)
                                .fill(
                                    core.fileItems.isEmpty
                                    ? AnyShapeStyle(Color.gray.opacity(0.3))
                                    : AnyShapeStyle(LinearGradient(colors: [.cyan, .blue], startPoint: .topLeading, endPoint: .bottomTrailing))
                                )
                        )
                }
                .buttonStyle(.plain)
                .disabled(core.fileItems.isEmpty)
                .padding(.bottom, 4)
            }
        }
        .padding(.horizontal, 24)
        .padding(.top, 32)
        .padding(.bottom, 24)
        .frame(width: 580)
        .fixedSize(horizontal: false, vertical: true)
        .background(
            ZStack {
                Color(nsColor: .windowBackgroundColor)
                
                // Gradient accent background
                LinearGradient(
                    gradient: Gradient(colors: [Color.cyan.opacity(0.05), Color.blue.opacity(0.08)]),
                    startPoint: .topLeading,
                    endPoint: .bottomTrailing
                )

                WindowCloseInterceptor { _ in
                    guard core.isProcessing else { return true }
                    let visibleWindows = NSApp.windows.filter { $0.isVisible && !$0.isSheet && $0.canBecomeMain }
                    let isLastWindow = visibleWindows.count <= 1
                    if isLastWindow {
                        if core.isCancelling {
                            ProcessingCoordinator.shared.requestTerminationWithoutPrompt()
                            return false
                        }
                        let shouldAbort = ProcessingCoordinator.shared.confirmAbortAlert(
                            actionTitle: localized("Abort and Quit"),
                            messageText: localized("Abort conversion and quit?")
                        )
                        if shouldAbort {
                            ProcessingCoordinator.shared.requestTerminationWithoutPrompt()
                        }
                        return false
                    } else {
                        if core.isCancelling {
                            return true
                        }
                        let shouldAbort = ProcessingCoordinator.shared.confirmAbortAlert(
                            actionTitle: localized("Abort and Close"),
                            messageText: localized("Abort conversion and close window?")
                        )
                        if shouldAbort {
                            core.cancelOversampling()
                            return true
                        }
                        return false
                    }
                }
                .frame(width: 0, height: 0)
            }
        )
        .onChange(of: languageManager.currentLanguage) { _ in
            core.refreshLocalizedMessages()
        }
        .onDisappear {
            core.cancelOversampling()
        }
    }
    
    @ViewBuilder
    private func fileRow(_ item: AudioFileItem, index: Int) -> some View {
        HStack(spacing: 8) {
            if core.fileItems.count > 1 {
                Text("\(index + 1)")
                    .font(.system(.caption, design: .monospaced))
                    .foregroundColor(core.useAdjacentTrackPadding ? .cyan : .secondary)
                    .frame(minWidth: 18, alignment: .trailing)
            }
            
            Group {
                switch item.status {
                case .pending:
                    Image(systemName: "waveform")
                        .foregroundColor(.secondary)
                case .processing:
                    ProgressView()
                        .controlSize(.small)
                        .scaleEffect(0.75)
                case .completed:
                    Image(systemName: "checkmark.circle.fill")
                        .foregroundColor(.green)
                case .cancelled:
                    Image(systemName: "stop.circle.fill")
                        .foregroundColor(.orange)
                case .failed:
                    Image(systemName: "exclamationmark.triangle.fill")
                        .foregroundColor(.red)
                }
            }
            .frame(width: 16, height: 16)
            
            Text(item.url.lastPathComponent)
                .font(.callout)
                .foregroundColor(.primary)
                .lineLimit(1)
                .truncationMode(.middle)
                .help(item.url.path)
            
            Spacer(minLength: 8)
            
            if let sampleRateLabel = item.sampleRateLabel {
                Text(sampleRateLabel)
                    .font(.system(.caption2, design: .monospaced))
                    .foregroundColor(core.hasMixedSampleRates ? .orange : .secondary)
                    .padding(.horizontal, 5)
                    .padding(.vertical, 1)
                    .background(
                        RoundedRectangle(cornerRadius: 4)
                            .fill(core.hasMixedSampleRates ? Color.orange.opacity(0.15) : Color.primary.opacity(0.06))
                    )
                    .fixedSize()
                    .help(item.outputSampleRateHelp ?? sampleRateLabel)
            }
            
            if let bitDepthLabel = item.bitDepthLabel {
                Text(bitDepthLabel)
                    .font(.system(.caption2, design: .monospaced))
                    .foregroundColor(item.requiresNTT ? .cyan : .secondary)
                    .padding(.horizontal, 5)
                    .padding(.vertical, 1)
                    .background(
                        RoundedRectangle(cornerRadius: 4)
                            .fill(item.requiresNTT ? Color.cyan.opacity(0.15) : Color.primary.opacity(0.06))
                    )
                    .fixedSize()
            }
            
            switch item.status {
            case .pending:
                EmptyView()
            case .processing(let prog):
                Text("\(Int(prog * 100))%")
                    .font(.system(.caption, design: .monospaced))
                    .foregroundColor(.cyan)
            case .completed(let outName):
                Text(localized("Done"))
                    .font(.caption)
                    .foregroundColor(.green)
                    .help(localized("Saved file: %@", outName))
            case .cancelled:
                Text(localized("Cancelled"))
                    .font(.caption)
                    .foregroundColor(.orange)
                    .help(localized("Processing cancelled"))
            case .failed(let message):
                Text(localized("Error"))
                    .font(.caption)
                    .foregroundColor(.red)
                    .help(message)
            }
            
            if !core.isProcessing {
                if core.fileItems.count > 1 {
                    HStack(spacing: 2) {
                        Button(action: {
                            core.moveFile(from: index, offset: -1)
                        }) {
                            Image(systemName: "chevron.up")
                                .font(.system(size: 10, weight: .semibold))
                                .foregroundColor(index == 0 ? .secondary.opacity(0.25) : .secondary.opacity(0.75))
                                .frame(width: 16, height: 16)
                        }
                        .buttonStyle(.plain)
                        .disabled(index == 0)
                        .help(localized("Move Up"))
                        
                        Button(action: {
                            core.moveFile(from: index, offset: 1)
                        }) {
                            Image(systemName: "chevron.down")
                                .font(.system(size: 10, weight: .semibold))
                                .foregroundColor(index == core.fileItems.count - 1 ? .secondary.opacity(0.25) : .secondary.opacity(0.75))
                                .frame(width: 16, height: 16)
                        }
                        .buttonStyle(.plain)
                        .disabled(index == core.fileItems.count - 1)
                        .help(localized("Move Down"))
                    }
                }
                
                Button(action: {
                    core.removeFile(id: item.id)
                }) {
                    Image(systemName: "xmark.circle.fill")
                        .font(.system(size: 13))
                        .foregroundColor(.secondary.opacity(0.7))
                }
                .buttonStyle(.plain)
                .help(localized("Remove from List"))
            }
        }
        .padding(.horizontal, 8)
        .padding(.vertical, 5)
        .background(
            RoundedRectangle(cornerRadius: 6)
                .fill(
                    item.status.isProcessing
                    ? Color.cyan.opacity(0.12)
                    : Color.primary.opacity(0.04)
                )
        )
    }
}

@main
struct TrueOversampleApp: App {
    @NSApplicationDelegateAdaptor(AppDelegate.self) private var appDelegate
    @ObservedObject private var languageManager = LanguageManager.shared

    var body: some Scene {
        WindowGroup {
            ContentView()
        }
        .windowStyle(.hiddenTitleBar)
        .windowResizability(.contentSize)
        .commands {
            CommandGroup(after: .appSettings) {
                Menu(localized("Language")) {
                    Picker("", selection: $languageManager.currentLanguage) {
                        ForEach(AppLanguage.allCases) { language in
                            Text(language.displayName).tag(language)
                        }
                    }
                    .pickerStyle(.inline)
                    .labelsHidden()
                }
            }
        }
    }
}
