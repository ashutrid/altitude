import AVFoundation
import AppKit
import AltitudeCore
import SwiftUI

/// App-wide state. Everything heavy (Whisper, Supertonic) loads on demand and unloads after idle time,
/// so a closed overlay costs no CPU and little RAM (battery- and 8 GB-friendly).
@MainActor
final class AppModel: ObservableObject {
    static let shared = AppModel()

    @Published var settings = Settings.load() { didSet { settings.save(); applySettings() } }
    @Published var status = "Ready"
    @Published var working = false
    @Published var voiceMode = false        // true = mic listening, false = typing
    @Published var muted = false
    @Published var speakingLevel: Float = 0
    @Published var userSpeaking = false
    @Published var replies: [String] = []    // the last few on-screen replies, newest last
    @Published var replySize: Double = 15
    @Published var confirmQuestion: String?
    @Published var annotations: [Annotation] = []
    @Published var textColor: Color = .white
    @Published var labelBackground: Color = .clear
    @Published var cursor: CGPoint?
    @Published var cursorPress = false
    @Published var sessionTokens = 0
    @Published var lastFirstToken: Double?
    @Published var overlayVisible = false
    @Published var title: String?            // the current task's short name, shown in the pill while it runs
    @Published var heard = ""                // live transcript of what you're saying
    @Published var downloads: [String: Double] = [:]   // file or "voice" -> progress 0...1
    @Published var downloadError = ""
    @Published var voiceProfile = VoiceProfile.load()
    private var voiceID: VoiceID?

    let speaker = Speaker()
    private(set) var agent: Agent!
    private var listener: Listener?
    private var whisper: Whisper?
    private var unloadVoice: DispatchWorkItem?
    private var unloadTTS: DispatchWorkItem?
    private var replyHide: DispatchWorkItem?
    private var heardHide: DispatchWorkItem?
    private var whisperID: String?

    init() {
        // Conversations were removed in 1.0: clear what older builds saved. Only remembered preferences persist.
        for f in ["conversations", "runs.json", "conversation.json"] { try? FileManager.default.removeItem(at: Paths.support.appendingPathComponent(f)) }
        UserDefaults.standard.removeObject(forKey: "currentConversation"); UserDefaults.standard.removeObject(forKey: "pane")
        rebuildAgent()
        speaker.onLatency = { [weak self] s in Task { @MainActor in self?.log(String(format: "spoke after %.2f s", s)) } }
        speaker.onError = { [weak self] msg in Task { @MainActor in self?.show(reply: "Can't speak: \(msg)") } }
    }

    func applySettings() {
        speaker.voice = settings.replyVoice; speaker.speed = settings.ttsSpeed; speaker.enabled = settings.speakReplies
        listener?.setVerifier(verifier())
        // A different speech model was picked (or finished downloading): load it next time, or now if listening.
        whisper?.language = settings.sttLanguage
        if whisperID != nil, whisperID != WhisperModel.resolve(settings.sttModel, language: settings.sttLanguage).id {
            let listening = voiceMode
            listener?.stop(); listener = nil; whisper = nil; whisperID = nil
            if listening { startListening() }
        }
        agent?.settings = settings
        agent?.input.speed = settings.actionSpeed
    }

    func rebuildAgent() {
        agent?.stop()
        let a = Agent(settings: settings, speaker: speaker)
        a.onEvent = { [weak self] e in Task { @MainActor in self?.handle(e) } }
        a.input.onCursor = { [weak self] p, g in Task { @MainActor in self?.moveCursor(p, g) } }
        agent = a
        applySettings()
    }

    // MARK: Agent events

    /// `ALTITUDE_EVENT_LOG=<file>`: append every agent event (end-to-end tests).
    private let eventLog: FileHandle? = {
        guard let path = ProcessInfo.processInfo.environment["ALTITUDE_EVENT_LOG"] else { return nil }
        if !FileManager.default.fileExists(atPath: path) { FileManager.default.createFile(atPath: path, contents: nil) }
        return FileHandle(forWritingAtPath: path)
    }()

    func log(_ line: String) {
        guard let eventLog else { return }
        eventLog.seekToEndOfFile(); eventLog.write(Data("\(String(format: "%.2f", Date().timeIntervalSince1970)) \(line)\n".utf8))
    }

    func handle(_ e: AgentEvent) {
        log("\(e)")
        switch e {
        case .status(let s): withAnimation(Motion.quick) { status = s }
        case .title(let t): withAnimation(Motion.quick) { title = t; if working { status = "Working" } }   // a new step clears "Retrying" etc.
        case .display(let r): AnnotationController.shared.follow(r)
        case .say(let s): show(reply: s)
        case .working(let w):
            withAnimation(Motion.quick) {
                working = w
                if w { title = nil; status = "Working" }
                else if status != "Stopped" { status = voiceMode ? "Listening" : "Ready" }
            }
            if !w { scheduleTTSUnload() }
        case .action: break
        case .annotate(let a): withAnimation(Motion.enter) { annotations.append(a) }
        case .check(let i):
            if let idx = annotations.lastIndex(where: { $0.kind == .checklist }) { _ = withAnimation(Motion.quick) { annotations[idx].checked.insert(i) } }
        case .clearAnnotations: withAnimation(.easeOut(duration: 0.2)) { annotations.removeAll() }
        case .style(let t, let b, let size):
            withAnimation(Motion.quick) {
                if let t, let c = Color(hex: t) { textColor = c }
                if let b, let c = Color(hex: b) { labelBackground = c }
                if let size { replySize = min(96, max(11, size)) }
            }
        case .confirm(let q): withAnimation(Motion.quick) { confirmQuestion = q }
        case .done: break
        case .error(let s): show(reply: s); withAnimation(Motion.quick) { status = "Stopped" }
        case .usage(let u, let total): sessionTokens = total; lastFirstToken = u.firstTokenSeconds
        case .remember(let r): if !settings.memory.contains(r) { settings.memory.append(r) }
        }
    }

    func moveCursor(_ p: CGPoint, _ g: AltitudeCore.Gesture) {
        cursor = p
        if g == .click || g == .doubleClick || g == .rightClick {
            cursorPress = true
            DispatchQueue.main.asyncAfter(deadline: .now() + 0.18) { self.cursorPress = false }
        }
    }

    func show(reply text: String?) {
        guard let text else {   // re-arm the fade timer without adding a line
            replyHide.map { DispatchQueue.main.asyncAfter(deadline: .now() + 3, execute: $0) }; return
        }
        log("reply(\(text))")
        withAnimation(Motion.menu) { replies = Array((replies + [text]).suffix(3)) }
        replyHide?.cancel()
        // Lingers while Altitude works; fades a few seconds after the last reply once it's idle.
        let w = DispatchWorkItem { [weak self] in
            guard let self else { return }
            if self.working { self.show(reply: nil) } else { withAnimation(Motion.menu) { self.replies = [] } }
        }
        replyHide = w
        DispatchQueue.main.asyncAfter(deadline: .now() + max(5, Double(text.count) / 12), execute: w)
    }

    // MARK: Commands

    func send(_ text: String) {
        let t = text.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !t.isEmpty else { return }
        if confirmQuestion != nil { confirmQuestion = nil }
        unloadTTS?.cancel()
        if settings.speakReplies && !Supertonic.installed && downloads["voice"] == nil {
            show(reply: settings.sttLanguage == "ko" ? "답변 음성을 받는 중이에요 (\(Supertonic.megabytes) MB). 받는 동안에는 화면에만 보여 드려요."
                 : "Getting the voice for spoken replies (\(Supertonic.megabytes) MB). Replies are shown on screen until it's ready.")
            downloadVoice()
        }
        agent.send(t)
    }

    func stop() {
        agent.stop()
        confirmQuestion = nil
        withAnimation(Motion.quick) { status = "Stopped"; working = false }
    }

    /// A spoken yes/no to the open confirmation. False if nothing is waiting or the words aren't a plain answer.
    func answerConfirm(_ text: String) -> Bool {
        guard confirmQuestion != nil, let ok = ConfirmAnswer.parse(text) else { return false }
        log("confirm: heard \"\(text)\" -> \(ok)")
        confirm(ok)
        return true
    }

    func confirm(_ ok: Bool) {
        speaker.stop()   // stop reading the question out
        withAnimation(Motion.quick) { confirmQuestion = nil; if working { status = "Working" } }
        agent.resolveConfirm(ok)
    }

    var openHome: (() -> Void)?
    func showHome() { openHome?(); NSApp.activate() }

    func clearDrawings() { withAnimation(.easeOut(duration: 0.2)) { annotations.removeAll() } }
    func remove(_ a: Annotation) { withAnimation(.easeOut(duration: 0.2)) { annotations.removeAll { $0.id == a.id } } }

    // MARK: Voice (Cmd+D toggles)

    func toggleVoice() { voiceMode ? stopListening() : startListening() }

    /// `recording`: feed this audio file through the same path as the microphone (Macs without a mic, tests, demos).
    func startListening(recording: URL? = nil) {
        unloadVoice?.cancel()
        log("voice: starting (mic \(AVCaptureDevice.authorizationStatus(for: .audio).rawValue))")
        let ask: (@escaping @Sendable (Bool) -> Void) -> Void = recording == nil ? Listener.requestPermission : { $0(true) }   // a recording needs no mic
        ask { ok in
            Task { @MainActor in
                self.log("voice: permission \(ok)")
                guard ok || recording != nil else { self.show(reply: "Microphone access is off. Turn it on in System Settings > Privacy & Security > Microphone."); return }
                do {
                    let lang = self.settings.sttLanguage
                    let use = WhisperModel.resolve(self.settings.sttModel, language: lang)
                    let wanted = WhisperModel.all.first { $0.id == self.settings.sttModel } ?? WhisperModel.recommended(language: lang)
                    if !wanted.installed && self.downloads[wanted.id] == nil {
                        // Better model for this Mac not here yet: fetch it in the background and listen with what's on disk.
                        self.show(reply: "Getting the \(wanted.name) speech model (\(wanted.megabytes) MB). Using \(use.name) until it's ready.")
                        self.download(wanted)
                    }
                    if self.whisper == nil {
                        self.whisper = try Whisper(model: Whisper.modelURL(use.id))
                        self.whisper?.language = lang
                        self.whisperID = use.id
                        self.log("voice: speech model loaded from \(Whisper.modelURL(use.id).path)")
                    }
                    let l = self.listener ?? Listener(whisper: self.whisper!)
                    l.onText = { heard in Task { @MainActor in
                        let t = self.withoutEcho(heard)
                        if t != heard { self.log("voice: took the reply's echo out of \"\(heard)\" -> \"\(t)\"") }
                        if t.isEmpty { return }
                        self.hear(t, final: true)
                        if !self.answerConfirm(t) { self.send(t) }
                    } }
                    // While Altitude waits for your OK, a short "네" or "아니요" answers it from the live transcript,
                    // without waiting for the pause that ends a turn or for the question to finish being read.
                    // Stopping the reply is harmless, so any voice over it stops it (your voice mixed with the
                    // speakers' rarely passes the voice check anyway).
                    l.onPartial = { t in Task { @MainActor in self.hear(t, final: false); self.bargeIn(t) } }
                    l.onVerifiedPartial = { [weak l] t in Task { @MainActor in if self.answerConfirm(self.withoutEcho(t)) { l?.discard() } } }
                    l.onLevel = { v in Task { @MainActor in self.speakingLevel = v } }
                    l.onInputError = { msg in Task { @MainActor in
                        self.log("voice: input lost: \(msg)")
                        self.show(reply: self.settings.sttLanguage == "ko" ? "마이크가 끊겼어요. 다시 말하려면 Altitude를 다시 열어 주세요." : "The microphone stopped. Open Altitude again to talk.")
                        self.stopListening()
                    } }
                    l.onSpeaking = { s in Task { @MainActor in
                        if s { self.turnStarted = Date() }
                        // In earphones the reply can't come back through the mic: any voice is you, stop at once.
                        if s, Date() < self.speaker.lastSaid.until, AudioOutput.isPrivate() {
                            self.log("voice: you spoke over the reply (earphones), stopping it")
                            self.speaker.stop()
                        }
                        withAnimation(Motion.quick) { self.userSpeaking = s }
                    } }
                    // Other voices are dropped silently: only the log records it.
                    l.onRejected = { s in Task { @MainActor in self.log(String(format: "voice id: rejected (score %.2f)", s)) } }
                    l.setVerifier(self.verifier())
                    if let recording { try self.play(recording, into: l) } else { try l.start() }
                    self.listener = l
                    self.log("voice: listening with \(use.id)")
                    withAnimation(Motion.quick) { self.voiceMode = true; self.muted = false; if !self.working { self.status = "Listening" } }
                } catch { self.show(reply: "Voice unavailable: \(error.localizedDescription)") }
            }
        }
    }

    /// Plays a recording into the listener in real time, 0.1 s at a time, then 3 s of silence to end the turn.
    private func play(_ url: URL, into l: Listener) throws {
        let f = try AVAudioFile(forReading: url)
        guard let buf = AVAudioPCMBuffer(pcmFormat: f.processingFormat, frameCapacity: AVAudioFrameCount(f.length)) else { return }
        try f.read(into: buf)
        let raw = Array(UnsafeBufferPointer(start: buf.floatChannelData![0], count: Int(buf.frameLength)))
        let samples = Bench.resample(raw, from: Int(f.processingFormat.sampleRate)) + [Float](repeating: 0, count: 16000 * 3)
        for (i, start) in stride(from: 0, to: samples.count, by: 1600).enumerated() {
            let chunk = Array(samples[start..<min(start + 1600, samples.count)])
            DispatchQueue.main.asyncAfter(deadline: .now() + 0.1 * Double(i)) { l.feed(chunk) }
        }
    }

    func stopListening() {
        listener?.stop()
        withAnimation(Motion.quick) { voiceMode = false; speakingLevel = 0; userSpeaking = false; if !working { status = "Ready" } }
        // Free Whisper after 2 idle minutes.
        unloadVoice?.cancel()
        let w = DispatchWorkItem { [weak self] in self?.listener = nil; self?.whisper = nil; self?.whisperID = nil }
        unloadVoice = w
        DispatchQueue.main.asyncAfter(deadline: .now() + 120, execute: w)
    }

    func releaseVoice() { listener?.stop(); listener = nil; whisper?.close(); whisper = nil; whisperID = nil }

    func toggleMute() { muted.toggle(); listener?.setMuted(muted) }

    /// The send button / Return while you talk: your turn ends now. Esc: what you said this turn is dropped.
    func finishTurn() { log("voice: send pressed"); listener?.finish() }
    func discardTurn() { log("voice: turn discarded"); listener?.discard(); withAnimation(Motion.quick) { heard = "" } }

    private var turnStarted = Date.distantPast

    /// You started talking while a reply is being read: stop reading at once. Only words that aren't the reply
    /// itself coming back through the speakers count, and at least a short word ("네", not a stray "아").
    func bargeIn(_ text: String) {
        let (said, until) = speaker.lastSaid
        guard Date() < until else { return }
        let mine = Echo.strip(text, of: said)
        guard mine.filter({ $0.isLetter }).count >= 2 || ConfirmAnswer.parse(mine) != nil else { return }
        log("voice: you spoke over the reply, stopping it: \(mine)")
        speaker.stop()
    }

    /// A turn that began while a reply was still playing (or within half a second), minus the parts that repeat it.
    func withoutEcho(_ text: String) -> String {
        let (said, until) = speaker.lastSaid
        return turnStarted < until + 0.5 ? Echo.strip(text, of: said) : text
    }

    /// Live transcript under the pill: drafts while you talk (shown only, never acted on), then the final words.
    func hear(_ text: String, final: Bool) {
        log(final ? "heard(\(text))" : "hearing(\(text))")
        withAnimation(Motion.quick) { heard = text }
        heardHide?.cancel()
        let w = DispatchWorkItem { [weak self] in withAnimation(Motion.menu) { self?.heard = "" } }
        heardHide = w
        DispatchQueue.main.asyncAfter(deadline: .now() + (final ? 2.5 : 10), execute: w)   // a draft stays through your pauses
    }

    // MARK: Downloads (speech models and the voice), with progress for Settings

    // MARK: Voice ID: act only on the enrolled voice

    /// The check the listener runs on each finished turn, or nil when "Only my voice" is off or not set up.
    func verifier() -> (@Sendable ([Float]) -> (ok: Bool, score: Float))? {
        guard settings.voiceLock, let profile = voiceProfile, let id = loadVoiceID() else { return nil }
        let threshold = settings.voiceLockThreshold
        return { [weak self] audio in
            let score = VoiceID.score(audio, profile: profile, id: id)
            Task { @MainActor in self?.log(String(format: "voice id: score %.2f (needs %.2f)", score, threshold)) }
            return (score >= threshold, score)
        }
    }

    private func loadVoiceID() -> VoiceID? {
        guard VoiceID.installed else { return nil }
        if voiceID == nil {
            do { voiceID = try VoiceID() } catch { log("voice id: \(error)"); downloadError = "Voice ID unavailable: \(error.localizedDescription)" }
        }
        return voiceID
    }

    func downloadVoiceID() {
        guard downloads["voiceid"] == nil, !VoiceID.installed else { return }
        fetch("voiceid", "the voice ID model") { progress in try await Download.fetch(VoiceID.modelURL, to: VoiceID.modelFile, progress: progress) }
    }

    struct VoiceIDError: LocalizedError { let errorDescription: String? }

    /// One clip's fingerprint. Throws if it had too little speech.
    func fingerprint(_ clip: [Float]) throws -> [Float] {
        guard let id = loadVoiceID() else { throw VoiceIDError(errorDescription: "The voice ID model isn't downloaded yet.") }
        let v = VoiceID.voiced(clip)
        guard Double(v.count) / 16000 >= VoiceID.minSeconds, let e = id.embed(v) else {
            throw VoiceIDError(errorDescription: settings.sttLanguage == "ko" ? "목소리가 잘 들리지 않았어요. 조금 더 크게 다시 읽어 주세요." : "I couldn't hear enough speech. Please read it again a little louder.")
        }
        return e
    }

    /// Saves your voice from the fingerprints of the clips you read.
    func enroll(_ prints: [[Float]]) throws {
        let p = VoiceProfile(samples: prints)
        try p.save()
        voiceProfile = p
        log("voice id: enrolled \(prints.count) clips")
        applySettings()
    }

    /// How much a recording sounds like the enrolled voice (for the Test button).
    func voiceScore(_ clip: [Float]) -> Float? {
        guard let p = voiceProfile, let id = loadVoiceID() else { return nil }
        return VoiceID.score(clip, profile: p, id: id)
    }

    func deleteVoiceProfile() {
        VoiceProfile.delete(); voiceProfile = nil
        settings.voiceLock = false
    }

    func download(_ m: WhisperModel) {
        guard downloads[m.id] == nil, !m.installed else { return }
        fetch(m.id, "the \(m.name) speech model") { progress in try await Download.fetch(m.url, to: m.file, progress: progress) }
    }

    func downloadVoice() {
        guard downloads["voice"] == nil else { return }
        fetch("voice", "the voice") { progress in try await Supertonic.download(progress: progress) }
    }

    private func fetch(_ key: String, _ what: String, _ job: @escaping (@escaping @Sendable (Double) -> Void) async throws -> Void) {
        downloads[key] = 0; downloadError = ""
        log("download: \(key) started")
        Task {
            do {
                try await job { p in Task { @MainActor in if self.downloads[key] != nil { self.downloads[key] = p } } }
                log("download: \(key) done")
                if key == "voice" { speaker.unload() }
            } catch {
                log("download: \(key) failed: \(error.localizedDescription)")
                downloadError = "Couldn't download \(what): \(error.localizedDescription)"
            }
            downloads[key] = nil
            applySettings()   // switches to a newly downloaded speech model
        }
    }

    private func scheduleTTSUnload() {
        unloadTTS?.cancel()
        let w = DispatchWorkItem { [weak self] in self?.speaker.unload() }
        unloadTTS = w
        DispatchQueue.main.asyncAfter(deadline: .now() + 180, execute: w)
    }

    /// Called when the overlay closes: stop listening so the mic and CPU go idle.
    func overlayClosed() {
        if voiceMode { stopListening() }
        agent.endSession()   // a new session starts fresh; only remembered preferences carry over
        withAnimation(Motion.quick) { working = false; status = "Ready"; title = nil; heard = ""; replies = []; replySize = 15; textColor = .white; labelBackground = .clear }
        overlayVisible = false
    }

    /// `--demo`: plays a scripted session through the real event path (screenshots, UI tests; no model or permissions needed).
    func demo() {
        let steps: [(Double, AgentEvent)] = [
            (0.3, .working(true)),
            (1.0, .title("Make a title slide")),
            (1.2, .say("Opening Keynote for your title slide.")),
            (1.6, .annotate(Annotation(id: 9001, kind: .label, points: [CGPoint(x: 520, y: 330)], text: "Title goes here"))),
            (1.9, .annotate(Annotation(id: 9002, kind: .arrow, points: [CGPoint(x: 700, y: 380), CGPoint(x: 860, y: 520)]))),
            (2.2, .annotate(Annotation(id: 9003, kind: .circle, points: [CGPoint(x: 920, y: 560)], radius: 60))),
            (2.5, .annotate(Annotation(id: 9004, kind: .checklist, points: [CGPoint(x: 1240, y: 300)], items: ["Open Keynote", "Add title slide", "Export as PDF"]))),
            (2.8, .check(0)), (3.4, .check(1)), (3.6, .say("Your title slide is in, with the deck name and today's date. Exporting the PDF to your Desktop next, then I'll open it for you.")), (4.4, .working(false)),
        ]
        for (t, e) in steps { DispatchQueue.main.asyncAfter(deadline: .now() + t) { self.handle(e) } }
        for (t, p) in [(2.9, CGPoint(x: 980, y: 600)), (3.1, CGPoint(x: 1010, y: 640))] {
            DispatchQueue.main.asyncAfter(deadline: .now() + t) { self.moveCursor(p, .click) }
        }
    }

    private var hotKey: HotKey?
    /// (Re-)registers the global shortcut; returns false if another app already owns that combination.
    @discardableResult func registerHotKey() -> Bool {
        hotKey = nil   // unregisters the old one
        let hk = settings.hotkey
        hotKey = HotKey(keyCode: hk.keyCode, modifiers: hk.modifiers) { Task { @MainActor in OverlayController.shared.toggle() } }
        return hotKey != nil
    }

    func resetMemory() { settings.memory = [] }
}

extension Color {
    init?(hex: String) {
        var s = hex.trimmingCharacters(in: .whitespaces).replacingOccurrences(of: "#", with: "")
        let named: [String: String] = ["red": "ff3b30", "green": "34c759", "blue": "0a84ff", "yellow": "ffd60a", "orange": "ff9f0a",
                                       "purple": "bf5af2", "pink": "ff375f", "white": "ffffff", "black": "000000", "cyan": "64d2ff"]
        if let n = named[s.lowercased()] { s = n }
        guard s.count == 6, let v = UInt32(s, radix: 16) else { return nil }
        self.init(red: Double((v >> 16) & 0xff) / 255, green: Double((v >> 8) & 0xff) / 255, blue: Double(v & 0xff) / 255)
    }
}
