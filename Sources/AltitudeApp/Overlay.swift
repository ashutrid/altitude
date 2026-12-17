import AVFoundation
import AppKit
import AltitudeCore
import SwiftUI

/// Borderless, non-activating panel: it can take typing without pulling focus away from the app being driven.
final class OverlayPanel: NSPanel {
    override var canBecomeKey: Bool { true }
    override var canBecomeMain: Bool { false }
}

enum Anchor: String { case left, center, right }

/// Owns the top-of-screen overlay (orb + status pill + text field) and keeps it pinned below the menu bar/notch.
@MainActor
final class OverlayController: NSObject, NSWindowDelegate {
    static let shared = OverlayController()
    let model = AppModel.shared
    private(set) var panel: OverlayPanel!
    var anchor: Anchor = Anchor(rawValue: UserDefaults.standard.string(forKey: "overlayAnchor") ?? "") ?? .center
    private var lastEsc = Date.distantPast
    private var keyMonitor: Any?
    private var globalKeyMonitor: Any?
    var focusField: (() -> Void)?

    func setUp() {
        let host = NSHostingController(rootView: OverlayView(controller: self).environmentObject(model))
        // Not .preferredContentSize: SwiftUI then animates the window's frame from inside its own layout
        // pass, and on macOS 27 that re-entered layout until the main thread's stack overflowed whenever
        // the content changed with an animation (a reply arriving). OverlayView reports its size instead.
        host.sizingOptions = []
        let p = OverlayPanel(contentRect: NSRect(x: 0, y: 0, width: 420, height: 120),
                             styleMask: [.borderless, .nonactivatingPanel, .fullSizeContentView], backing: .buffered, defer: false)
        p.contentViewController = host
        p.isOpaque = false
        p.backgroundColor = .clear
        p.hasShadow = false
        p.level = .statusBar
        p.collectionBehavior = [.canJoinAllSpaces, .fullScreenAuxiliary, .stationary, .ignoresCycle]
        p.isMovableByWindowBackground = false
        p.hidesOnDeactivate = false
        p.becomesKeyOnlyIfNeeded = true
        p.delegate = self
        p.title = "Altitude"
        p.setAccessibilityLabel("Altitude overlay")
        panel = p
        keyMonitor = NSEvent.addLocalMonitorForEvents(matching: .keyDown) { [weak self] e in self?.handleKey(e) ?? e }
        // Works only with Accessibility; lets Esc-Esc stop a task while another app has focus.
        globalKeyMonitor = NSEvent.addGlobalMonitorForEvents(matching: .keyDown) { [weak self] e in
            if e.keyCode == 53 { Task { @MainActor in self?.escPressed() } }
        }
    }

    var isVisible: Bool { panel?.isVisible == true }

    func toggle() { isVisible ? hide() : show(listen: true) }

    /// `listen`: opened by you (shortcut, button, Dock), so start voice if that's on. Scripted opens stay quiet.
    func show(listen: Bool = false) {
        guard let panel else { return }
        model.overlayVisible = true
        reposition(animated: false)
        panel.alphaValue = 0
        panel.orderFrontRegardless()
        NSAnimationContext.runAnimationGroup { $0.duration = 0.18; panel.animator().alphaValue = 1 }
        model.log("overlay: show(listen: \(listen)) autoListen=\(model.settings.autoListen) mic=\(AVCaptureDevice.authorizationStatus(for: .audio).rawValue)")
        if listen && model.settings.autoListen && !model.voiceMode && AVCaptureDevice.authorizationStatus(for: .audio) != .denied {
            model.startListening()
        } else if model.settings.keepFocus { panel.makeKey(); focusField?() }
    }

    func hide() {
        guard let panel, panel.isVisible else { return }
        NSAnimationContext.runAnimationGroup({ $0.duration = 0.15; panel.animator().alphaValue = 0 }) { [weak self] in
            Task { @MainActor in self?.panel.orderOut(nil); self?.model.overlayClosed() }
        }
    }

    /// Clicking the pill or orb: switch from voice to typing.
    func focusTyping() {
        if model.voiceMode { model.stopListening() }
        panel.makeKey(); focusField?()
    }

    /// Top edge sits just under the menu bar; `visibleFrame` already excludes the notch area on MacBooks.
    func reposition(animated: Bool) {
        guard let panel else { return }
        let screen = NSScreen.screens.first { NSMouseInRect(NSEvent.mouseLocation, $0.frame, false) } ?? NSScreen.main ?? NSScreen.screens[0]
        let vf = screen.visibleFrame
        let size = panel.frame.size
        let margin: CGFloat = 14
        let x: CGFloat
        switch anchor {
        case .left: x = vf.minX + margin
        case .center: x = vf.midX - size.width / 2
        case .right: x = vf.maxX - size.width - margin
        }
        // With the menu bar hidden (full screen) visibleFrame reaches the top edge; the safe area keeps us below the notch.
        let top = min(vf.maxY, screen.frame.maxY - screen.safeAreaInsets.top)
        let frame = NSRect(x: x.rounded(), y: (top - size.height - 4).rounded(), width: size.width, height: size.height)
        guard panel.frame != frame else { return }
        repositioning = true
        defer { repositioning = false }
        // No forced display: this can run while the hosting view is laying out, and an immediate
        // redraw there re-entered layout until the stack overflowed (macOS 27, streaming replies).
        panel.setFrame(frame, display: false, animate: animated)
    }

    private var repositioning = false
    private var repositionQueued = false

    /// OverlayView's fitted size; the panel follows it on the next run-loop turn, without animation.
    func contentSizeChanged(_ s: CGSize) {
        let size = CGSize(width: s.width.rounded(.up), height: s.height.rounded(.up))
        guard size.width > 0, size.height > 0 else { return }
        DispatchQueue.main.async { [weak self] in
            guard let self, let panel = self.panel, panel.contentLayoutRect.size != size else { return }
            panel.setContentSize(size)
            self.reposition(animated: false)
        }
    }

    /// The panel resizes itself to its content (preferredContentSize) from inside a layout pass.
    /// Move it on the next turn of the run loop, once, instead of re-entering that layout.
    func windowDidResize(_ notification: Notification) {
        guard !repositioning, !repositionQueued else { return }
        repositionQueued = true
        DispatchQueue.main.async { [weak self] in
            guard let self else { return }
            self.repositionQueued = false
            self.reposition(animated: false)
        }
    }

    /// Drag the orb; on release it snaps to the nearest top anchor (left / center / right).
    func drag(to mouse: NSPoint, began: inout NSPoint?) {
        guard let panel else { return }
        if began == nil { began = NSPoint(x: mouse.x - panel.frame.minX, y: 0) }
        panel.setFrameOrigin(NSPoint(x: mouse.x - began!.x, y: panel.frame.minY))
    }

    func endDrag() {
        guard let panel, let screen = panel.screen ?? NSScreen.main else { return }
        let rel = (panel.frame.midX - screen.visibleFrame.minX) / screen.visibleFrame.width
        anchor = rel < 0.33 ? .left : rel > 0.67 ? .right : .center
        UserDefaults.standard.set(anchor.rawValue, forKey: "overlayAnchor")
        reposition(animated: true)
    }

    private func handleKey(_ e: NSEvent) -> NSEvent? {
        let mods = e.modifierFlags.intersection(.deviceIndependentFlagsMask)
        if mods == .command, e.charactersIgnoringModifiers == "d" { model.toggleVoice(); return nil }
        if e.keyCode == 53, model.userSpeaking { model.discardTurn(); return nil }
        if e.keyCode == 53 { escPressed(); return e }
        if e.keyCode == 36, model.confirmQuestion != nil, e.window == panel { model.confirm(true); return nil }
        if e.keyCode == 36, model.userSpeaking, e.window == panel { model.finishTurn(); return nil }
        return e
    }

    /// Esc twice within one second stops the task.
    func escPressed() {
        if Date().timeIntervalSince(lastEsc) < 1.0 { model.stop(); lastEsc = .distantPast } else { lastEsc = Date() }
    }
}

// MARK: - Views

/// Orb over a one-line pill; replies stack below as dark capsules. Follows the system's light or dark appearance.
struct OverlayView: View {
    let controller: OverlayController
    @EnvironmentObject var model: AppModel
    @State private var draft = ""
    @State private var hovering = false
    @State private var dragStart: NSPoint?
    @FocusState private var fieldFocused: Bool
    @State private var typing = false

    var body: some View {
        VStack(spacing: 10) {
            VStack(spacing: -9) {   // the orb overlaps the pill's top edge
                orb.zIndex(1)
                pill
            }
            if !model.heard.isEmpty {
                Transcript(text: model.heard, pending: model.userSpeaking) { model.finishTurn() }.transition(.opacity.combined(with: .offset(y: -6)))
            }
            if let q = model.confirmQuestion { ConfirmCard(question: q).transition(.opacity.combined(with: .offset(y: -6))) }
            if !model.replies.isEmpty { Replies().transition(.opacity.combined(with: .offset(y: -6))) }
        }
        .padding(.horizontal, 24).padding(.top, 2).padding(.bottom, 24)
        .fixedSize()
        .onGeometryChange(for: CGSize.self) { $0.size } action: { controller.contentSizeChanged($0) }
        .animation(Motion.menu, value: model.replies)
        .animation(Motion.menu, value: model.confirmQuestion)
        .animation(Motion.menu, value: model.heard.isEmpty)
        .onHover { h in withAnimation(Motion.quick) { hovering = h } }
        .onAppear { controller.focusField = { withAnimation(Motion.menu) { typing = true } } }
        .onChange(of: fieldFocused) { _, f in if !f && draft.isEmpty { withAnimation(Motion.menu) { typing = false } } }
    }

    var orb: some View {
        ZStack(alignment: .topLeading) {
            Orb(active: model.working || model.userSpeaking || typing, working: model.working && model.overlayVisible, level: model.speakingLevel)
                .gesture(DragGesture(minimumDistance: 2, coordinateSpace: .global)
                    .onChanged { _ in controller.drag(to: NSEvent.mouseLocation, began: &dragStart) }
                    .onEnded { _ in dragStart = nil; controller.endDrag() })
                .onTapGesture { controller.focusTyping() }
                // No .help tooltips in the overlay: SwiftUI's tooltip tracking crashed hit-testing views that change while listening.
                .accessibilityHint("Drag to a top corner. Click to type.")
            if hovering {
                Button { controller.hide() } label: {
                    Image(systemName: "xmark").font(.system(size: 7, weight: .bold)).foregroundStyle(Palette.secondary)
                        .frame(width: 15, height: 15).background(Circle().fill(.regularMaterial))
                        .overlay(Circle().strokeBorder(Palette.hairline))
                }
                .buttonStyle(.plain).offset(x: -6, y: -2).transition(.opacity)
                .accessibilityLabel("Minimize Altitude")
            }
        }
    }

    /// A running task shows its title ("Working" until the model names it) unless a moment needs saying
    /// ("Retrying", "Need a hand here"); otherwise Listening / Ready / Stopped.
    var pillText: String { model.working && model.status == "Working" ? (model.title ?? "Working") : model.status }

    var pill: some View {
        HStack(spacing: 6) {
            Group {
                if typing {
                    // While a task runs, its title stands in for the placeholder: you see it and can still type to steer.
                    TextField("", text: $draft, prompt: model.working ? Text(pillText).foregroundStyle(Palette.text) : Text("What should Altitude do?").foregroundStyle(Palette.muted))
                        .textFieldStyle(.plain)
                        .focused($fieldFocused)
                        .onSubmit { model.send(draft); draft = "" }
                        .onExitCommand { draft = ""; fieldFocused = false }
                        .frame(width: 240)
                        .onAppear { fieldFocused = true }
                        .accessibilityLabel("Instruction")
                } else {
                    Text(pillText)
                        .contentTransition(.interpolate)
                        .lineLimit(1)
                        .foregroundStyle(Palette.text)
                        .opacity(model.muted ? 0.5 : 1)
                }
            }
            .font(.system(size: 12, weight: .medium))

            if typing && !model.voiceMode {
                Button { model.startListening() } label: {
                    Image(systemName: "mic").font(.system(size: 11, weight: .semibold)).foregroundStyle(Palette.secondary).frame(width: 16, height: 16)
                }
                .buttonStyle(.plain).accessibilityLabel("Start voice")
            }
            if model.working { StopButton { model.stop() }.transition(.opacity) }
        }
        .padding(.leading, 12).padding(.trailing, model.working ? 4 : 12)
        .frame(height: 24)
        .background(Capsule().fill(.regularMaterial))
        .overlay(Capsule().strokeBorder(Palette.hairline))
        .shadow(color: .black.opacity(0.12), radius: 6, y: 2)
        .animation(Motion.menu, value: model.working)
        .animation(Motion.quick, value: pillText)
        .onTapGesture { controller.focusTyping() }
    }
}

/// What you're saying, live: drafts while you talk, then the final words for a moment. While your turn is open,
/// a send button ends it now (or keep talking: a long pause ends it too).
struct Transcript: View {
    let text: String
    var pending = false
    var send: () -> Void = {}
    var body: some View {
        HStack(alignment: .center, spacing: 8) {
            WrapWidth(max: 380) {
                Text(text).font(.system(size: 13)).foregroundStyle(Palette.secondary).multilineTextAlignment(.center)
            }
            if pending {
                Button(action: send) {
                    Image(systemName: "arrow.up").font(.system(size: 9, weight: .bold)).foregroundStyle(Palette.onPrimary)
                        .frame(width: 16, height: 16).background(Circle().fill(Palette.primaryFill))
                }
                .buttonStyle(.plain).accessibilityLabel("Send now")
            }
        }
        .padding(.horizontal, 12).padding(.vertical, 6)
        .background(RoundedRectangle(cornerRadius: 13, style: .continuous).fill(.regularMaterial))
        .overlay(RoundedRectangle(cornerRadius: 13, style: .continuous).strokeBorder(Palette.hairline))
        .accessibilityLabel("You said: \(text)")
    }
}

/// Filled circle with a small rounded square: ink in light mode, off-white in dark.
struct StopButton: View {
    let action: () -> Void
    @State private var hover = false
    var body: some View {
        Button(action: action) {
            ZStack {
                Circle().fill(Palette.primaryFill.opacity(hover ? 0.85 : 1))
                RoundedRectangle(cornerRadius: 1.5).fill(Palette.onPrimary).frame(width: 6, height: 6)
            }
            .frame(width: 16, height: 16)
        }
        .buttonStyle(.plain)
        .onHover { h in withAnimation(Motion.quick) { hover = h } }
        .accessibilityLabel("Stop")
    }
}

/// The orb: the Altitude mark in a circle. Dimmed while idle, full when you speak or it works;
/// it swells with your voice and breathes while a task runs.
struct Orb: View {
    var active: Bool
    var working: Bool
    var level: Float
    static let image = AltitudeLogo.image(size: 36, shape: .circle, scale: 3)

    var body: some View {
        BreathingImage(image: Self.image, breathing: working)
            .frame(width: 36, height: 36)
            .clipShape(Circle())
            .overlay(Circle().strokeBorder(.white.opacity(0.18)))
            .opacity(active ? 1 : 0.62)
            .scaleEffect(1 + CGFloat(level) * 0.18)
            .shadow(color: .black.opacity(0.22), radius: 5, y: 2)
            .animation(Motion.quick, value: level)
            .animation(Motion.menu, value: active)
            .frame(width: 40, height: 40)
            .contentShape(Circle())
            .accessibilityLabel(working ? "Altitude is working" : "Altitude")
    }
}

/// A layer-backed image whose breathing runs in the window server (no per-frame work in our process).
struct BreathingImage: NSViewRepresentable {
    let image: NSImage
    let breathing: Bool
    func makeNSView(context: Context) -> NSView {
        let v = NSView(); v.wantsLayer = true
        v.layer?.contents = image
        v.layer?.contentsGravity = .resizeAspectFill
        return v
    }
    func updateNSView(_ v: NSView, context: Context) {
        guard let l = v.layer else { return }
        // Scale around the centre: AppKit layers anchor at the origin by default.
        l.anchorPoint = CGPoint(x: 0.5, y: 0.5); l.position = CGPoint(x: v.bounds.midX, y: v.bounds.midY)
        if breathing, l.animation(forKey: "breathe") == nil {
            let a = CABasicAnimation(keyPath: "transform.scale")
            a.fromValue = 0.94; a.toValue = 1.0; a.duration = 0.9; a.autoreverses = true; a.repeatCount = .infinity
            a.timingFunction = CAMediaTimingFunction(name: .easeInEaseOut)
            l.add(a, forKey: "breathe")
        } else if !breathing { l.removeAnimation(forKey: "breathe") }
    }
}

struct ConfirmCard: View {
    let question: String
    @EnvironmentObject var model: AppModel
    var body: some View {
        VStack(alignment: .leading, spacing: 12) {
            Text(question).font(.system(size: 13, weight: .medium)).foregroundStyle(Palette.text).fixedSize(horizontal: false, vertical: true)
            HStack(spacing: 8) {
                Spacer()
                Button("Cancel") { model.confirm(false) }.buttonStyle(AltButtonStyle(kind: .secondary, height: 28))
                Button { model.confirm(true) } label: { HStack(spacing: 6) { Text("Continue"); Text("⏎").opacity(0.6) } }
                    .buttonStyle(AltButtonStyle(kind: .primary, height: 28)).keyboardShortcut(.defaultAction)
            }
        }
        .padding(16)
        .frame(width: 320)
        .background(RoundedRectangle(cornerRadius: 14, style: .continuous).fill(.regularMaterial))
        .overlay(RoundedRectangle(cornerRadius: 14, style: .continuous).strokeBorder(Palette.hairline))
        .shadow(color: .black.opacity(0.18), radius: 12, y: 4)
    }
}

/// Replies on screen: dark capsules, newest last; a small dot trails the newest while Altitude is still working.
/// Color, background and size follow the `style` action ("write that in red", "make it way bigger").
struct Replies: View {
    @EnvironmentObject var model: AppModel
    var body: some View {
        VStack(spacing: 6) {
            ForEach(Array(model.replies.enumerated()), id: \.offset) { i, r in
                let last = i == model.replies.count - 1
                HStack(spacing: 6) {
                    WrapWidth(max: max(380, 26 * model.replySize)) {
                        Text(r)
                            .font(.system(size: model.replySize))
                            .foregroundStyle(model.textColor.opacity(last ? 1 : 0.62))
                            .multilineTextAlignment(.leading)
                    }
                        .padding(.horizontal, 0.9 * model.replySize).padding(.vertical, 0.5 * model.replySize)
                        .background(RoundedRectangle(cornerRadius: 1.2 * model.replySize, style: .continuous)
                            .fill(model.labelBackground == .clear ? Color.black.opacity(0.88) : model.labelBackground))
                        .textSelection(.enabled)
                    if last && model.working { Circle().fill(Color.black.opacity(0.88)).overlay(Circle().strokeBorder(.white.opacity(0.5))).frame(width: 9, height: 9) }
                }
            }
        }
        .shadow(color: .black.opacity(0.18), radius: 8, y: 3)
        .animation(Motion.menu, value: model.replySize)
    }
}

/// Lays text out at its natural width up to `max`, wrapping beyond it, and reports the wrapped height. The overlay is
/// `fixedSize`, which measures with no width, so a plain max-width frame measured one line and drew three.
struct WrapWidth: Layout {
    var max: CGFloat
    func sizeThatFits(proposal: ProposedViewSize, subviews: Subviews, cache: inout ()) -> CGSize {
        subviews.first?.sizeThatFits(ProposedViewSize(width: Swift.min(proposal.width ?? max, max), height: nil)) ?? .zero
    }
    func placeSubviews(in bounds: CGRect, proposal: ProposedViewSize, subviews: Subviews, cache: inout ()) {
        subviews.first?.place(at: bounds.origin, proposal: ProposedViewSize(width: bounds.width, height: nil))
    }
}
