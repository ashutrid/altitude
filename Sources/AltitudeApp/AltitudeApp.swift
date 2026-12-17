import AppKit
import AltitudeCore
import Carbon.HIToolbox
import SwiftUI

@main
struct AltitudeApp: App {
    @NSApplicationDelegateAdaptor(AppDelegate.self) var delegate
    @StateObject private var model = AppModel.shared

    init() {
        // `--render-logo <out.png> <pixels>`: the build script renders the app icon with the app's own logo code.
        let a = CommandLine.arguments
        if let i = a.firstIndex(of: "--render-logo"), i + 2 < a.count, let px = Int(a[i + 2]) {
            exit(AltitudeLogo.writePNG(a[i + 1], pixels: px) ? 0 : 1)
        }
    }

    var body: some Scene {
        Window("Altitude", id: "home") {
            HomeView().environmentObject(model)
                .frame(width: 520).fixedSize()
        }
        .windowResizability(.contentSize)
        .windowStyle(.hiddenTitleBar)
        .commands {
            CommandGroup(replacing: .appInfo) {
                Button("About Altitude") { NSApp.orderFrontStandardAboutPanel(options: [.applicationIcon: NSApp.applicationIconImage as Any]) }
            }
            WindowCommands(model: model)
            CommandMenu("Session") {
                Button("Open Altitude  (\(HotKey.describe(model.settings.hotkey)))") { OverlayController.shared.toggle() }
                Button("Type to Altitude") { OverlayController.shared.show(); OverlayController.shared.focusTyping() }.keyboardShortcut("l", modifiers: .command)
                Button(model.voiceMode ? "Switch to Typing" : "Switch to Voice") { model.toggleVoice() }.keyboardShortcut("d", modifiers: .command)
                Button("Stop Task") { model.stop() }.keyboardShortcut(".", modifiers: .command)
                Divider()
                Button("Clear Drawings") { model.clearDrawings() }.keyboardShortcut("k", modifiers: [.command, .shift])
            }
            CommandGroup(replacing: .help) {
                Button("Altitude Help") { NSWorkspace.shared.open(URL(string: "https://github.com/carbongotfound/altitude#readme")!) }
                Button("Send Feedback…") { AppDelegate.sendFeedback() }
            }
        }
        Settings {
            SettingsView().environmentObject(model)
        }
    }
}

/// Window › Altitude (⌘0). Also hands `openWindow` to the model, which AppKit code can't reach.
struct WindowCommands: Commands {
    let model: AppModel
    @Environment(\.openWindow) private var openWindow

    var body: some Commands {
        let _ = model.openHome = { [openWindow] in openWindow(id: "home") }
        CommandGroup(replacing: .newItem) {}
        CommandGroup(before: .windowList) {
            Button("Altitude") { model.showHome() }.keyboardShortcut("0", modifiers: .command)
            Divider()
        }
    }
}

final class AppDelegate: NSObject, NSApplicationDelegate {

    func applicationDidFinishLaunching(_ notification: Notification) {
        let start = ProcessInfo.processInfo.environment["ALTITUDE_LAUNCH_T0"].flatMap(Double.init)
        MainActor.assumeIsolated {
            OverlayController.shared.setUp()
            AnnotationController.shared.setUp()
            AppModel.shared.registerHotKey()
            if CommandLine.arguments.contains("--overlay") { OverlayController.shared.show(listen: CommandLine.arguments.contains("--listen")) }
            let args0 = CommandLine.arguments
            if args0.contains("--demo") { OverlayController.shared.show(); AppModel.shared.demo() }
            // `--settings <tab>`: open Settings on that tab; `--download <model file | voice>`: same as its Download button.
            if let i = args0.firstIndex(of: "--settings"), i + 1 < args0.count {
                UserDefaults.standard.set(args0[i + 1], forKey: "settingsTab")
                DispatchQueue.main.asyncAfter(deadline: .now() + 0.5) {
                    NSApp.activate()   // the app menu's own "Settings…" item (⌘,)
                    if let m = NSApp.mainMenu?.items.first?.submenu, let k = m.items.firstIndex(where: { $0.keyEquivalent == "," }) { m.performActionForItem(at: k) }
                }
            }
            if let i = args0.firstIndex(of: "--download"), i + 1 < args0.count {
                if args0[i + 1] == "voice" { AppModel.shared.downloadVoice() }
                else if let m = WhisperModel.all.first(where: { $0.id == args0[i + 1] }) { AppModel.shared.download(m) }
            }
            // `--hear <audio file>`: speak to Altitude with a recording instead of the microphone.
            if let i = CommandLine.arguments.firstIndex(of: "--hear"), i + 1 < CommandLine.arguments.count {
                OverlayController.shared.show()
                AppModel.shared.startListening(recording: URL(fileURLWithPath: CommandLine.arguments[i + 1]))
            }
            // `--run "instruction"`: open the overlay and start a task (scripting and end-to-end tests).
            let args = CommandLine.arguments
            // `--hide-others`: a clean desktop for recordings; everything comes back when Altitude quits.
            if args.contains("--hide-others") { NSApp.hideOtherApplications(nil); self.hidOthers = true }
            if let i = args.firstIndex(of: "--run"), i + 1 < args.count {
                OverlayController.shared.show()
                // `--delay N`: show "Listening" for N seconds first (demo recordings with a voice-over of the request).
                let delay = args.firstIndex(of: "--delay").flatMap { $0 + 1 < args.count ? Double(args[$0 + 1]) : nil } ?? 0
                if delay > 0 { AppModel.shared.status = "Listening" }
                DispatchQueue.main.asyncAfter(deadline: .now() + delay) { AppModel.shared.send(args[i + 1]) }
            }
            if args.contains(where: { ["--run", "--overlay", "--demo", "--hear", "--settings"].contains($0) }) {   // scripted: overlay only, no main window
                DispatchQueue.main.async { NSApp.windows.filter { $0.identifier?.rawValue.hasPrefix("home") == true }.forEach { $0.orderOut(nil) } }
            }
            // A plain launch always shows the window, even if it was closed when Altitude last quit.
            if !args.contains(where: { ["--run", "--overlay", "--demo", "--hear", "--settings"].contains($0) }) { AppModel.shared.showHome() }
        }
        if let start {   // startup benchmark hook: time from exec to a ready UI
            DispatchQueue.main.async {
                let ms = (Date().timeIntervalSince1970 - start) * 1000
                try? String(format: "%.0f", ms).write(toFile: NSTemporaryDirectory() + "altitude-startup-ms", atomically: true, encoding: .utf8)
            }
        }
    }

    func applicationShouldHandleReopen(_ sender: NSApplication, hasVisibleWindows flag: Bool) -> Bool {
        // Dock click: bring back the main window like any app. (`flag` is useless here: the overlay windows always count.)
        MainActor.assumeIsolated { AppModel.shared.showHome() }
        return false
    }

    func applicationDockMenu(_ sender: NSApplication) -> NSMenu? {
        let m = NSMenu()
        m.addItem(withTitle: "Open Altitude", action: #selector(openOverlay), keyEquivalent: "").target = self
        m.addItem(withTitle: "Send Feedback", action: #selector(feedback), keyEquivalent: "").target = self
        return m
    }

    private var hidOthers = false

    /// System Settings quits apps after a Screen Recording change; Altitude comes straight back instead of staying closed.
    /// Quits from you (menu, Dock, ⌘Q) or a logout are left alone.
    func applicationShouldTerminate(_ sender: NSApplication) -> NSApplication.TerminateReply {
        let settingsApps = ["com.apple.systempreferences", "com.apple.Settings"] + [ProcessInfo.processInfo.environment["ALTITUDE_RELAUNCH_SENDER"]].compactMap { $0 }
        if let e = NSAppleEventManager.shared().currentAppleEvent {
            let pid = e.attributeDescriptor(forKeyword: keySenderPIDAttr)?.int32Value ?? 0
            MainActor.assumeIsolated { AppModel.shared.log("terminate: \(String(e.eventID, radix: 16)) from \(pid) \(Self.processID(pid))") }
        }
        if let e = NSAppleEventManager.shared().currentAppleEvent, e.eventID == kAEQuitApplication,
           let pid = e.attributeDescriptor(forKeyword: keySenderPIDAttr)?.int32Value, pid != getpid(),
           settingsApps.contains(Self.processID(pid)) {
            let id = Self.processID(pid)
            MainActor.assumeIsolated { AppModel.shared.log("relaunch: quit by \(id)") }
            let p = Process()
            p.executableURL = URL(fileURLWithPath: "/bin/sh")
            p.arguments = ["-c", "sleep 1.5; /usr/bin/open \"$0\"", Bundle.main.bundlePath]
            try? p.run()
        }
        return .terminateNow
    }

    /// Bundle id of a process, or its executable name for plain tools.
    static func processID(_ pid: pid_t) -> String {
        if let id = NSRunningApplication(processIdentifier: pid)?.bundleIdentifier { return id }
        var buf = [CChar](repeating: 0, count: 256)
        return proc_name(pid, &buf, UInt32(buf.count)) > 0 ? String(cString: buf) : ""
    }

    func applicationWillTerminate(_ notification: Notification) {
        if hidOthers { NSApp.unhideAllApplications(nil) }
        MainActor.assumeIsolated { AppModel.shared.releaseVoice() }   // ggml's Metal teardown aborts if a Whisper context outlives exit()
        CLIModel.Pool.shared.drain()
    }

    @objc func openOverlay() { MainActor.assumeIsolated { OverlayController.shared.show(listen: true) } }
    @objc func feedback() { Self.sendFeedback() }
    static func sendFeedback() { NSWorkspace.shared.open(URL(string: "https://github.com/carbongotfound/altitude/issues/new")!) }
}

/// Global shortcut through Carbon's RegisterEventHotKey: needs no Accessibility permission.
final class HotKey {
    private var ref: EventHotKeyRef?
    private var handler: EventHandlerRef?
    private let action: () -> Void

    init?(keyCode: UInt32, modifiers: UInt32, action: @escaping () -> Void) {
        self.action = action
        var spec = EventTypeSpec(eventClass: OSType(kEventClassKeyboard), eventKind: UInt32(kEventHotKeyPressed))
        let me = Unmanaged.passUnretained(self).toOpaque()
        InstallEventHandler(GetApplicationEventTarget(), { _, _, ctx in
            guard let ctx else { return noErr }
            Unmanaged<HotKey>.fromOpaque(ctx).takeUnretainedValue().action()
            return noErr
        }, 1, &spec, me, &handler)
        let id = EventHotKeyID(signature: OSType(0x414C5444), id: 1)  // 'ALTD'
        guard RegisterEventHotKey(keyCode, modifiers, id, GetApplicationEventTarget(), 0, &ref) == noErr else { return nil }
    }
    deinit {
        if let ref { UnregisterEventHotKey(ref) }
        if let handler { RemoveEventHandler(handler) }
    }

    static func describe(_ h: Hotkey) -> String {
        var s = ""
        if h.modifiers & UInt32(controlKey) != 0 { s += "⌃" }
        if h.modifiers & UInt32(optionKey) != 0 { s += "⌥" }
        if h.modifiers & UInt32(shiftKey) != 0 { s += "⇧" }
        if h.modifiers & UInt32(cmdKey) != 0 { s += "⌘" }
        let names: [UInt32: String] = [49: "Space", 36: "Return", 48: "Tab", 53: "Esc", 122: "F1", 120: "F2", 99: "F3", 118: "F4", 96: "F5", 97: "F6"]
        if let n = names[h.keyCode] { return s + n }
        // Letters/digits: ask the current keyboard layout what this key types.
        let src = TISCopyCurrentKeyboardLayoutInputSource().takeRetainedValue()
        guard let data = TISGetInputSourceProperty(src, kTISPropertyUnicodeKeyLayoutData) else { return s + "Key \(h.keyCode)" }
        let layout = unsafeBitCast(data, to: CFData.self)
        var dead: UInt32 = 0; var len = 0; var chars = [UniChar](repeating: 0, count: 4)
        UCKeyTranslate(CFDataGetBytePtr(layout).withMemoryRebound(to: UCKeyboardLayout.self, capacity: 1) { $0 }, UInt16(h.keyCode),
                       UInt16(kUCKeyActionDisplay), 0, UInt32(LMGetKbdType()), OptionBits(kUCKeyTranslateNoDeadKeysBit), &dead, 4, &len, &chars)
        return s + String(utf16CodeUnits: chars, count: len).uppercased()
    }

    /// NSEvent modifier flags → Carbon modifier mask.
    static func carbonModifiers(_ f: NSEvent.ModifierFlags) -> UInt32 {
        var m: UInt32 = 0
        if f.contains(.control) { m |= UInt32(controlKey) }
        if f.contains(.option) { m |= UInt32(optionKey) }
        if f.contains(.shift) { m |= UInt32(shiftKey) }
        if f.contains(.command) { m |= UInt32(cmdKey) }
        return m
    }
}
