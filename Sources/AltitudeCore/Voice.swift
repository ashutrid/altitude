import AVFoundation
import CoreAudio
import CSherpa
import CWhisper
import Foundation

// MARK: - Speech to text (whisper.cpp, English or multilingual model, in-process, Metal)

public final class Whisper: @unchecked Sendable {
    private var ctx: OpaquePointer?
    private let lock = NSLock()
    /// Whisper language code ("en", "ko", ...) or "auto". English-only (.en) models always hear English.
    public var language: String {
        get { lock.lock(); defer { lock.unlock() }; return _language }
        set { lock.lock(); _language = newValue; lock.unlock() }
    }
    private var _language = "en"

    public init(model: URL, gpu: Bool? = nil) throws {
        let gpu = gpu ?? (ProcessInfo.processInfo.environment["ALTITUDE_STT_GPU"].map { $0 == "1" } ?? WhisperModel.appleSilicon)   // Metal: 3-4x faster than the CPU on every model, same memory
        whisper_log_set({ _, _, _ in }, nil)  // keep stderr quiet
        var cp = whisper_context_default_params()
        cp.use_gpu = gpu
        cp.flash_attn = true
        guard let c = whisper_init_from_file_with_params(model.path, cp) else {
            throw ProviderError(message: "the speech model \(model.lastPathComponent) is missing or damaged. Reinstall Altitude, or put it in \(Paths.models.path)")
        }
        ctx = c
    }
    deinit { close() }

    /// Frees the model now, even if a listener or a draft still holds this object: ggml's Metal teardown at exit()
    /// aborts while any Whisper context is alive. Later transcriptions return "".
    public func close() {
        lock.lock(); defer { lock.unlock() }
        if let c = ctx { whisper_free(c); ctx = nil }
    }

    /// 16 kHz mono float samples in, text out. `draft`: faster and a little less exact, for the live transcript only.
    /// The final text always re-reads the whole utterance with beam search; nothing acts on a draft.
    public func transcribe(_ samples: [Float], draft: Bool = false) -> String {
        lock.lock(); defer { lock.unlock() }
        guard let ctx else { return "" }
        // Drafts look at the last 28 s (one Whisper window); the final pass reads everything, window by window.
        let samples = draft ? Array(samples.suffix(16000 * 28)) : samples
        var p = whisper_full_default_params(draft ? WHISPER_SAMPLING_GREEDY : WHISPER_SAMPLING_BEAM_SEARCH)
        if !draft { p.beam_search.beam_size = 5 }
        p.n_threads = Int32(min(4, ProcessInfo.processInfo.activeProcessorCount))
        p.no_timestamps = true
        p.single_segment = draft
        p.no_context = true
        p.suppress_blank = true
        // Drafts encode only as much of Whisper's 30 s window as the utterance needs (50 frames per second, plus margin):
        // about 3x faster, but it misses some words, so the final text always uses the full window.
        if draft {
            p.audio_ctx = Int32(min(1500, (samples.count * 50 / 16000 + 256) / 64 * 64))   // +5 s: less margin repeats words
            // On hissy audio (AirPods) a draft can loop on one phrase for seconds, and the final pass waits behind it.
            // Speech runs well under 12 tokens a second, so this caps only a loop.
            p.max_tokens = Int32(samples.count * 12 / 16000 + 16)
        }
        p.print_progress = false; p.print_realtime = false; p.print_special = false; p.print_timestamps = false
        // A punctuated example in the spoken language keeps commas and full stops in the final text; none for other languages.
        let style = _language == "en" ? Self.style : _language == "ko" ? Self.styleKo : ""
        let rc: Int32 = _language.withCString { lang in
            style.withCString { prompt in
                p.language = lang
                if !draft && !style.isEmpty { p.initial_prompt = prompt }
                return samples.withUnsafeBufferPointer { whisper_full(ctx, p, $0.baseAddress, Int32($0.count)) }
            }
        }
        guard rc == 0 else { return "" }
        var text = ""
        for i in 0..<whisper_full_n_segments(ctx) {
            if whisper_full_get_segment_no_speech_prob(ctx, i) > 0.8 { continue }   // hiss or silence, not words
            text += String(cString: whisper_full_get_segment_text(ctx, i))
        }
        // On hiss with no words Whisper may write out the style example it was shown: that isn't you talking.
        text = Self.dropEcho(Self.clean(text), of: style)
        return draft ? Self.collapseRepeats(text) : text
    }

    /// Drafts of a growing clip sometimes loop ("No wait. No wait. No wait."): show each sentence once in a row.
    public static func collapseRepeats(_ s: String) -> String {
        var out: [String] = []
        s.enumerateSubstrings(in: s.startIndex..., options: .bySentences) { sub, _, _, _ in
            guard let t = sub?.trimmingCharacters(in: .whitespaces), !t.isEmpty else { return }
            if out.last?.lowercased() != t.lowercased() { out.append(t) }
        }
        return out.isEmpty ? s : out.joined(separator: " ")
    }

    public static let style = "Open Safari, then search for pancake recipes. In Notes, make the first line bold."
    public static let styleKo = "사파리를 열고 팬케이크 레시피를 검색해 줘. 메모에서 첫 줄을 굵게 만들어 줘."

    /// Removes sentences that repeat the style example (spacing and punctuation aside).
    public static func dropEcho(_ s: String, of example: String) -> String {
        guard !example.isEmpty, !s.isEmpty else { return s }
        func key(_ t: String) -> String { t.lowercased().filter { $0.isLetter || $0.isNumber } }
        var shown = Set<String>()
        example.enumerateSubstrings(in: example.startIndex..., options: .bySentences) { sub, _, _, _ in if let t = sub { shown.insert(key(t)) } }
        var out: [String] = []
        s.enumerateSubstrings(in: s.startIndex..., options: .bySentences) { sub, _, _, _ in
            guard let t = sub?.trimmingCharacters(in: .whitespaces), !t.isEmpty, !shown.contains(key(t)) else { return }
            out.append(t)
        }
        return out.joined(separator: " ")
    }

    public static func clean(_ s: String) -> String {
        var t = s.trimmingCharacters(in: .whitespacesAndNewlines)
        // Whisper's non-speech hallucinations on silence/noise.
        for junk in ["[BLANK_AUDIO]", "(silence)", "[ Silence ]", "[Music]", "(music)", "[MUSIC]", "(wind blowing)", "시청해 주셔서 감사합니다.", "구독과 좋아요 부탁드립니다."] { t = t.replacingOccurrences(of: junk, with: "") }
        t = t.trimmingCharacters(in: .whitespacesAndNewlines)
        return ["you", "thank you.", "thanks for watching!", "."].contains(t.lowercased()) ? "" : t
    }

    /// A model you downloaded wins; otherwise the base.en model bundled in Altitude.app.
    public static func modelURL(_ name: String) -> URL {
        let local = Paths.models.appendingPathComponent(name)
        if FileManager.default.fileExists(atPath: local.path) { return local }
        return Bundle.main.url(forResource: "ggml-base.en-q5_1", withExtension: "bin") ?? local
    }
}

/// The Whisper models Altitude offers (whisper.cpp ggml files, downloaded on demand from Hugging Face).
public struct WhisperModel: Identifiable, Hashable, Sendable {
    public let id: String          // file name
    public let name: String
    public let megabytes: Int
    public let note: String
    public var multilingual = false   // hears Korean and other languages; .en models hear English only

    public static let all: [WhisperModel] = [
        .init(id: "ggml-base.en-q5_1.bin", name: "Base (English)", megabytes: 57, note: "Fastest. Built in."),
        .init(id: "ggml-small.en-q5_1.bin", name: "Small (English)", megabytes: 181, note: "Fast and more accurate."),
        .init(id: "ggml-medium.en-q5_0.bin", name: "Medium (English)", megabytes: 514, note: "Accurate, slower on older Macs."),
        .init(id: "ggml-large-v3-turbo-q5_0.bin", name: "Large v3 Turbo", megabytes: 547, note: "Near-large accuracy, fast on the GPU. Multilingual.", multilingual: true),
        .init(id: "ggml-large-v3-q5_0.bin", name: "Large v3", megabytes: 1031, note: "Most accurate, slowest. Multilingual.", multilingual: true),
        .init(id: "ggml-small-q5_1.bin", name: "Small (Multilingual)", megabytes: 190, note: "Korean and 98 other languages. Fast.", multilingual: true),
        .init(id: "ggml-medium-q5_0.bin", name: "Medium (Multilingual)", megabytes: 539, note: "Korean and other languages. Accurate, slower.", multilingual: true),
    ]
    public static let languages: [(code: String, name: String)] = [
        ("en", "English"), ("ko", "한국어 (Korean)"), ("ja", "日本語 (Japanese)"), ("zh", "中文 (Chinese)"), ("auto", "Detect automatically"),
    ]
    public func supports(_ language: String) -> Bool { multilingual || language == "en" }
    public static let bundled = all[0]

    public var url: URL { URL(string: "https://huggingface.co/ggerganov/whisper.cpp/resolve/main/\(id)")! }
    public var file: URL { Paths.models.appendingPathComponent(id) }
    public var installed: Bool { self == Self.bundled || FileManager.default.fileExists(atPath: file.path) }


    public static var ramGB: Int { Int(ProcessInfo.processInfo.physicalMemory >> 30) }
    public static var chip: String {
        var size = 0; sysctlbyname("machdep.cpu.brand_string", nil, &size, nil, 0)
        var buf = [CChar](repeating: 0, count: max(1, size)); sysctlbyname("machdep.cpu.brand_string", &buf, &size, nil, 0)
        return String(cString: buf)
    }
    public static var appleSilicon: Bool { chip.hasPrefix("Apple") }

    /// Picked from the chip and memory. Measured on an M4 (GPU) for a 3-7 s command: base 0.07 s, small 0.2-0.3 s,
    /// Turbo about 1 s. So Turbo needs 16 GB and a chip newer than the plain M1; everything else gets small (Intel: base).
    /// Other languages need a multilingual model: Turbo where it runs well, else multilingual small.
    public static func recommended(chip: String = chip, ramGB: Int = ramGB, language: String = "en") -> WhisperModel {
        let turbo = chip.hasPrefix("Apple") && ramGB >= 16 && chip != "Apple M1"
        guard language == "en" else { return turbo ? all[3] : all[5] }
        guard chip.hasPrefix("Apple") else { return ramGB >= 16 ? all[1] : all[0] }
        return turbo ? all[3] : all[1]
    }

    /// "" means "Recommended". Falls back to the best model already on disk while the chosen one downloads.
    public static func resolve(_ setting: String, language: String = "en") -> WhisperModel {
        let want = all.first { $0.id == setting } ?? recommended(language: language)
        if want.installed { return want }
        return all.filter { $0.installed && $0.supports(language) }.sorted { $0.megabytes < $1.megabytes }
            .last { $0.megabytes <= want.megabytes } ?? bundled
    }
}

/// Downloads a file with progress (0...1) and moves it into place only when complete.
public enum Download {
    public static func fetch(_ url: URL, to dest: URL, progress: @escaping @Sendable (Double) -> Void) async throws {
        try FileManager.default.createDirectory(at: dest.deletingLastPathComponent(), withIntermediateDirectories: true)
        let tmp: URL = try await withCheckedThrowingContinuation { c in
            let task = URLSession.shared.downloadTask(with: url) { file, response, error in
                if let error { c.resume(throwing: error); return }
                guard let file, (response as? HTTPURLResponse)?.statusCode == 200 else {
                    c.resume(throwing: ProviderError(message: "download failed (HTTP \((response as? HTTPURLResponse)?.statusCode ?? 0))")); return
                }
                // The system deletes `file` when this handler returns: keep it.
                let keep = dest.deletingLastPathComponent().appendingPathComponent(".\(dest.lastPathComponent).part")
                try? FileManager.default.removeItem(at: keep)
                do { try FileManager.default.moveItem(at: file, to: keep); c.resume(returning: keep) } catch { c.resume(throwing: error) }
            }
            task.resume()
            DispatchQueue.global(qos: .utility).async {
                while task.state == .running { progress(task.progress.fractionCompleted); usleep(250_000) }
            }
        }
        try? FileManager.default.removeItem(at: dest)
        try FileManager.default.moveItem(at: tmp, to: dest)
        progress(1)
    }
}

/// Microphone capture with a simple energy VAD. One turn is everything you say until a generous pause
/// (`silence`, longer when your words so far sound unfinished), or until you press send. Only then is the whole
/// recording transcribed and delivered: short pauses, "um"s and mid-sentence corrections never start anything.
public final class Listener: @unchecked Sendable {
    public var onText: (@Sendable (String) -> Void)?
    /// What you've said so far in the current turn, updated about once a second while you talk. Display only.
    public var onPartial: (@Sendable (String) -> Void)?
    /// A draft whose voice passed the voice ID check (or every draft when no check is set): safe to act on.
    public var onVerifiedPartial: (@Sendable (String) -> Void)?
    public var onLevel: (@Sendable (Float) -> Void)?
    public var onSpeaking: (@Sendable (Bool) -> Void)?
    /// A turn that isn't your voice (see VoiceID) is dropped before transcription; called with its score.
    public var onRejected: (@Sendable (Float) -> Void)?
    private var verify: (@Sendable ([Float]) -> (ok: Bool, score: Float))?
    public private(set) var muted = false
    public static let defaultSilence = 1.6
    public var silence = Listener.defaultSilence
    public static let maxTurn = 16000 * 90   // samples: a safety cap, far past any spoken instruction

    private var engine = AVAudioEngine()
    private var inputObserver: NSObjectProtocol?
    /// The microphone stopped and couldn't be restarted (say, the input device went away).
    public var onInputError: (@Sendable (String) -> Void)?
    private let whisper: Whisper
    private let queue = DispatchQueue(label: "altitude.stt")
    private let partialQueue = DispatchQueue(label: "altitude.stt.partial", qos: .userInitiated)
    private var partialBusy = false
    private var partialAt = 0
    private var lastDraft = ""
    private var utterance = 0
    private var converter: AVAudioConverter?
    private let target = AVAudioFormat(commonFormat: .pcmFormatFloat32, sampleRate: 16000, channels: 1, interleaved: false)!
    private var segment: [Float] = []
    private var speaking = false
    private var quietSamples = 0
    /// Recent chunk levels (rms, samples), about 3 s: the quietest of them is the background noise. Tracked while you
    /// talk too, so a steady hiss (AirPods, a fan) that is always above a fixed floor still gets learned as noise.
    private var levels: [(rms: Float, n: Int)] = []
    static let noiseWindow = 16000 * 3
    /// Hiss louder than this is someone talking from the start, not the room (AirPods hiss is about 0.025).
    public static let maxNoise: Float = 0.04
    /// The last half second before speech starts: the first syllable is often under the threshold.
    private var preroll: [Float] = []
    public private(set) var running = false

    /// Level that counts as speech: well above the background noise, and never below a quiet room's floor.
    public static func speechThreshold(noise: Float) -> Float { max(0.012, noise * 3) }

    /// Seconds of quiet that end a turn. Words that trail off ("and", "um", a comma) get an extra second.
    public static func endOfTurn(after draft: String, base: Double) -> Double { unfinished(draft) ? base + 1.0 : base }

    static let trailing: Set<String> = ["um", "uh", "er", "erm", "hmm", "like", "and", "or", "but", "so", "then", "to", "the", "a", "an",
                                        "of", "with", "for", "in", "on", "at", "my", "your", "is", "because", "that", "which", "also",
                                        "plus", "into", "from", "wait", "no", "actually", "i", "it's", "let's"]
    public static func unfinished(_ text: String) -> Bool {
        let t = text.lowercased().trimmingCharacters(in: .whitespacesAndNewlines)
        if t.hasSuffix(",") || t.hasSuffix("...") || t.hasSuffix("…") || t.hasSuffix("-") { return true }
        let last = t.split(whereSeparator: { !$0.isLetter && $0 != "'" }).last.map(String.init) ?? ""
        return trailing.contains(last)
    }

    public init(whisper: Whisper) { self.whisper = whisper }

    public static func requestPermission(_ done: @escaping @Sendable (Bool) -> Void) {
        AVCaptureDevice.requestAccess(for: .audio, completionHandler: done)
    }

    public func start() throws {
        guard !running else { return }
        try startCapture()
        running = true
    }

    /// A fresh engine each time, so it records from the current input device (AirPods connected since the last start).
    private func startCapture() throws {
        // Without an input device the tap below raises an Objective-C exception, which Swift can't catch.
        guard AVCaptureDevice.default(for: .audio) != nil else { throw ProviderError(message: "no microphone found. Connect one, or click Altitude to type") }
        engine = AVAudioEngine()
        queue.async { self.levels = [] }   // a new device has its own background noise
        let input = engine.inputNode
        let fmt = input.outputFormat(forBus: 0)
        guard fmt.sampleRate > 0, fmt.channelCount > 0 else { throw ProviderError(message: "the microphone isn't available. Click Altitude to type") }
        converter = AVAudioConverter(from: fmt, to: target)
        input.installTap(onBus: 0, bufferSize: 1600, format: fmt) { [weak self] buf, _ in self?.ingest(buf) }
        engine.prepare()
        try engine.start()
        // macOS stops the engine when the input device changes (AirPods connect or disconnect): start again on the new one.
        if let o = inputObserver { NotificationCenter.default.removeObserver(o) }
        inputObserver = NotificationCenter.default.addObserver(forName: .AVAudioEngineConfigurationChange, object: engine, queue: .main) { [weak self] _ in
            DispatchQueue.main.asyncAfter(deadline: .now() + 0.3) { self?.inputChanged() }   // let the new device settle
        }
    }

    private func stopCapture() {
        if let o = inputObserver { NotificationCenter.default.removeObserver(o); inputObserver = nil }
        engine.inputNode.removeTap(onBus: 0)
        engine.stop()
    }

    private func inputChanged() {
        guard running else { return }
        stopCapture()
        queue.async { if self.speaking { self.reset(); self.onSpeaking?(false) } }   // a turn cut by the switch is dropped
        do { try startCapture() } catch { running = false; onInputError?(error.localizedDescription) }
    }

    public func stop() {
        guard running else { return }
        stopCapture()
        running = false
        queue.async { self.reset() }
    }

    /// Audio from somewhere other than the microphone (16 kHz mono), through the same voice detection and transcription.
    public func feed(_ samples: [Float]) { queue.async { self.process(samples) } }

    /// Only turns this accepts are transcribed; nil accepts every voice.
    public func setVerifier(_ v: (@Sendable ([Float]) -> (ok: Bool, score: Float))?) { queue.async { self.verify = v } }

    public func setMuted(_ m: Bool) { muted = m; if m { queue.async { self.reset() } } }

    /// Ends your turn now (the send button or Return) instead of waiting for the pause.
    public func finish() { queue.async { if self.speaking { self.endTurn() } } }

    /// Throws away what you've said this turn (Esc): nothing is sent.
    public func discard() { queue.async { if self.speaking { self.reset(); self.onSpeaking?(false) } } }

    private func reset() { segment = []; speaking = false; quietSamples = 0; partialAt = 0; lastDraft = ""; utterance += 1 }

    private func endTurn() {
        let audio = segment
        reset()
        onSpeaking?(false)
        guard audio.count > 16000 * 3 / 10 else { return }
        if let verify { let r = verify(audio); if !r.ok { onRejected?(r.score); return } }
        let text = whisper.transcribe(audio)
        if !text.isEmpty { onText?(text) }
    }

    private func ingest(_ buf: AVAudioPCMBuffer) {
        guard let converter else { return }
        let cap = AVAudioFrameCount(Double(buf.frameLength) * 16000 / buf.format.sampleRate) + 32
        guard let out = AVAudioPCMBuffer(pcmFormat: target, frameCapacity: cap) else { return }
        var fed = false
        converter.convert(to: out, error: nil) { _, status in
            if fed { status.pointee = .noDataNow; return nil }
            fed = true; status.pointee = .haveData; return buf
        }
        guard let ch = out.floatChannelData?[0] else { return }
        let samples = Array(UnsafeBufferPointer(start: ch, count: Int(out.frameLength)))
        queue.async { self.process(samples) }
    }

    func process(_ samples: [Float]) {
        guard !muted, !samples.isEmpty else { return }
        let rms = sqrt(samples.reduce(0) { $0 + $1 * $1 } / Float(samples.count))
        levels.append((rms, samples.count))
        var heard = levels.reduce(0) { $0 + $1.n }
        while heard - levels[0].n >= Self.noiseWindow { heard -= levels.removeFirst().n }
        let noise = min(levels.map(\.rms).min() ?? 0, Self.maxNoise)
        onLevel?(min(1, max(0, rms - noise) * 12))   // the meter shows your voice above the hiss
        let threshold = Self.speechThreshold(noise: noise)
        if rms > threshold {
            if !speaking { speaking = true; segment = preroll; preroll = []; onSpeaking?(true) }
            quietSamples = 0
        } else if speaking {
            quietSamples += samples.count
        }
        if !speaking { preroll = Array((preroll + samples).suffix(8000)) }
        if speaking {
            segment += samples
            if Double(quietSamples) / 16000 >= Self.endOfTurn(after: lastDraft, base: silence) || segment.count > Self.maxTurn { endTurn() }
            // First draft after 1.2 s: shorter clips make Whisper repeat itself ("open my, open my").
            else if !partialBusy, segment.count >= 19200, segment.count - partialAt >= 16000 * 7 / 10 {
                // Live transcript: re-read the turn so far off the capture queue; a stale result is dropped. It also
                // tells the end-of-turn check whether your words so far trail off.
                partialBusy = true; partialAt = segment.count
                let audio = segment, id = utterance, check = verify
                partialQueue.async {
                    let text = self.whisper.transcribe(audio, draft: true)
                    let mine = text.isEmpty || check == nil || check!(audio).ok
                    self.queue.async {
                        self.partialBusy = false
                        guard id == self.utterance, !text.isEmpty else { return }
                        self.lastDraft = text
                        self.onPartial?(text)
                        if mine { self.onVerifiedPartial?(text) }
                    }
                }
            }
        } else {
            // Keep ~0.25 s of pre-roll so the first syllable isn't clipped.
            segment = Array((segment + samples).suffix(4000))
        }
    }
}

// MARK: - Text to speech (Supertonic 3, see Supertonic.swift)

public enum Sherpa {
    /// The sherpa/onnxruntime dylibs are weak-linked; this is false if dyld couldn't load them.
    public static let runtimeAvailable = dlsym(UnsafeMutableRawPointer(bitPattern: -2), "SherpaOnnxCreateOfflineTts") != nil
}

/// Speaks status updates without ever blocking the caller. While one line is being synthesized, newer lines
/// replace older queued ones, so speech never lags far behind what the agent is doing.
public final class Speaker: @unchecked Sendable {
    public var voice: Int32 = 0           // Supertonic voice; see Supertonic.voices
    public var speed: Float = 1.15
    public var enabled = true
    public var onLatency: (@Sendable (Double) -> Void)?
    public var onError: (@Sendable (String) -> Void)?
    private var loadError: String?

    private let queue = DispatchQueue(label: "altitude.tts", qos: .userInitiated)
    private let lock = NSLock()
    private var pending: (String, Date)?
    private var busy = false
    private var supertonic: Supertonic?
    private let engine = AVAudioEngine()
    private let player = AVAudioPlayerNode()
    private var format: AVAudioFormat?
    private var lastUse = Date()
    private var epoch = 0   // bumped by stop() and by each new line, so sentences of an older line are dropped
    private var said = ""
    private var audibleUntil = Date.distantPast

    public init() {}

    /// What was read out last, and until when it could still be heard. The microphone picks up the speakers, so a
    /// turn that overlaps this and sounds like it is Altitude hearing itself, not you.
    public var lastSaid: (text: String, until: Date) { lock.withLock { (said, audibleUntil) } }

    public func say(_ text: String) {
        let t = text.trimmingCharacters(in: .whitespacesAndNewlines)
        guard enabled, !t.isEmpty else { return }
        guard Supertonic.installed else { return }   // not downloaded yet: replies are only shown
        let start: Bool = lock.withLock { pending = (t, Date()); epoch += 1; said = t; if busy { return false }; busy = true; return true }
        if start { queue.async { self.drain() } }
    }

    public func stop() {
        lock.withLock { pending = nil; epoch += 1; audibleUntil = min(audibleUntil, Date()) }
        player.stop()
    }

    /// Hangul anywhere in the line: read with Korean rules, else English.
    public static func isKorean(_ s: String) -> Bool {
        s.unicodeScalars.contains { (0xAC00...0xD7A3).contains($0.value) || (0x1100...0x11FF).contains($0.value) || (0x3130...0x318F).contains($0.value) }
    }

    /// Releases the TTS model (~150 MB).
    public func unload() { queue.async { self.supertonic = nil } }

    public func warm() { queue.async { _ = self.loadIfNeeded() } }

    private func loadIfNeeded() -> Supertonic? {
        if supertonic == nil {
            do { supertonic = try Supertonic() } catch { loadError = "\(error)" }
        }
        return supertonic
    }

    /// The synthesizer for one line: (synthesize a sentence, its sample rate).
    private func synthesizer(for text: String) -> (synth: (String) -> [Float], rate: Int)? {
        guard let s = loadIfNeeded() else { return nil }
        // 0.9: the speed slider was tuned for the old English voice; Supertonic is a little quicker at the same value.
        let v = Supertonic.voice(voice), sp = speed * 0.9, lang = Self.isKorean(text) ? "ko" : "en"
        return ({ s.synthesize($0, voice: v, speed: sp, lang: lang) }, s.sampleRate)
    }

    private func drain() {
        while true {
            guard let (text, asked, line) = lock.withLock({ () -> (String, Date, Int)? in
                guard let p = pending else { busy = false; return nil }
                pending = nil; return (p.0, p.1, epoch)
            }) else { return }
            guard let (synth, rate) = synthesizer(for: text) else { lock.withLock { busy = false }; onError?(loadError ?? "speech unavailable"); return }
            // Sentence by sentence: the first one plays while the rest are synthesized.
            for (i, sentence) in Self.sentences(text).enumerated() {
                guard lock.withLock({ epoch == line }) else { break }
                let samples = synth(sentence)
                guard lock.withLock({ epoch == line }) else { break }
                play(samples, rate: rate, replace: i == 0)
                if i == 0 { onLatency?(Date().timeIntervalSince(asked)) }
            }
            lastUse = Date()
        }
    }

    static func sentences(_ text: String) -> [String] {
        var out: [String] = []
        text.enumerateSubstrings(in: text.startIndex..., options: .bySentences) { s, _, _, _ in
            if let s = s?.trimmingCharacters(in: .whitespacesAndNewlines), !s.isEmpty { out.append(s) }
        }
        return out.isEmpty ? [text] : out
    }

    private func play(_ samples: [Float], rate: Int, replace: Bool) {
        guard !samples.isEmpty else { return }
        // Reconnect the player if the model's sample rate ever changes (Supertonic: 44.1 kHz).
        if format?.sampleRate != Double(rate) {
            if format == nil { engine.attach(player) } else { player.stop(); engine.stop() }
            format = AVAudioFormat(standardFormatWithSampleRate: Double(rate), channels: 1)
            engine.connect(player, to: engine.mainMixerNode, format: format)
        }
        guard let format, let buf = AVAudioPCMBuffer(pcmFormat: format, frameCapacity: AVAudioFrameCount(samples.count)) else { return }
        buf.frameLength = AVAudioFrameCount(samples.count)
        samples.withUnsafeBufferPointer { buf.floatChannelData![0].update(from: $0.baseAddress!, count: samples.count) }
        if !engine.isRunning { try? engine.start() }
        if replace { player.stop() }  // a new line cuts off the old one; its later sentences queue up behind it
        let seconds = Double(samples.count) / Double(rate)
        lock.withLock { audibleUntil = (replace ? Date() : max(audibleUntil, Date())) + seconds }
        player.scheduleBuffer(buf)
        player.play()
    }
}

// MARK: - Where replies are heard

public enum AudioOutput {
    /// Replies go to Bluetooth earphones or a headset, so the microphone can't pick them up again.
    /// Built-in, HDMI, AirPlay and USB outputs may be speakers in the room: those count as not private.
    public static func isPrivate() -> Bool {
        var dev = AudioDeviceID(0), size = UInt32(MemoryLayout<AudioDeviceID>.size)
        var addr = AudioObjectPropertyAddress(mSelector: kAudioHardwarePropertyDefaultOutputDevice, mScope: kAudioObjectPropertyScopeGlobal, mElement: kAudioObjectPropertyElementMain)
        guard AudioObjectGetPropertyData(AudioObjectID(kAudioObjectSystemObject), &addr, 0, nil, &size, &dev) == noErr else { return false }
        var transport = UInt32(0); size = UInt32(MemoryLayout<UInt32>.size)
        addr.mSelector = kAudioDevicePropertyTransportType
        guard AudioObjectGetPropertyData(dev, &addr, 0, nil, &size, &transport) == noErr else { return false }
        return transport == kAudioDeviceTransportTypeBluetooth || transport == kAudioDeviceTransportTypeBluetoothLE
    }
}

// MARK: - Hearing itself

/// Altitude's own voice coming back through the microphone: a turn heard while a reply was playing that mostly
/// repeats that reply. Your own words over it (a new request, "네") don't match it and still count.
public enum Echo {
    /// What's left of a turn once the parts that repeat the reply are taken out: the turn often starts with the
    /// reply coming back through the speakers and ends with you talking over it.
    public static func strip(_ heard: String, of said: String) -> String {
        var out: [String] = []
        heard.enumerateSubstrings(in: heard.startIndex..., options: .bySentences) { sub, _, _, _ in
            guard let t = sub?.trimmingCharacters(in: .whitespaces), !t.isEmpty, !isEcho(t, of: said) else { return }
            out.append(t)
        }
        return out.joined(separator: " ")
    }

    public static func isEcho(_ heard: String, of said: String) -> Bool {
        func grams(_ t: String) -> Set<String> {
            let c = Array(t.lowercased().filter { $0.isLetter || $0.isNumber })
            return c.count < 2 ? Set(c.map(String.init)) : Set((0..<(c.count - 1)).map { String(c[$0...$0 + 1]) })
        }
        let h = grams(heard), s = grams(said)
        guard h.count >= 3, !s.isEmpty else { return false }   // "네", "응": too short to be an echo; they may be answers
        return Double(h.intersection(s).count) / Double(h.count) >= 0.5
    }
}

// MARK: - Spoken answers to a confirmation

/// A short spoken "yes" or "no" while Altitude waits for your OK ("네", "보내 줘", "아니요", "okay", "cancel").
/// Anything longer or mixed is an instruction, not an answer, and returns nil.
public enum ConfirmAnswer {
    static let yes: Set<String> = ["네", "예", "응", "어", "넵", "네네", "예예", "그래", "그래요", "좋아", "좋아요", "오케이", "확인",
                                   "보내", "보내줘", "보내요", "보내주세요", "진행", "진행해", "진행해줘", "진행해주세요", "계속", "계속해",
                                   "해", "해줘", "해요", "해주세요", "줘", "주세요", "맞아", "맞아요", "돼", "돼요", "괜찮아", "괜찮아요",
                                   "yes", "yeah", "yep", "yup", "ok", "okay", "sure", "go", "ahead", "send", "it", "do", "please", "continue", "confirm"]
    static let no: Set<String> = ["아니", "아니요", "아뇨", "아니야", "아니에요", "노", "취소", "취소해", "취소해줘", "취소해주세요", "멈춰", "그만",
                                  "하지", "하지마", "마", "말아", "말아요", "보내지", "보내지마", "잠깐", "잠깐만", "안", "돼", "돼요",
                                  "no", "nope", "cancel", "stop", "don't", "dont", "wait", "not", "it", "do", "please"]
    /// Words that can only mean one side; filler words ("it", "please", "돼") count for whichever side they're with.
    static let strongYes: Set<String> = yes.subtracting(no)
    static let strongNo: Set<String> = no.subtracting(yes)

    public static func parse(_ text: String) -> Bool? {
        let words = text.lowercased()
            .components(separatedBy: CharacterSet.letters.inverted.subtracting(CharacterSet(charactersIn: "'")))
            .filter { !$0.isEmpty }
        guard !words.isEmpty, words.count <= 4 else { return nil }
        let joined = words.joined()   // "보내 줘" and "보내줘" alike
        if words.allSatisfy({ yes.contains($0) }) || yes.contains(joined) {
            if words.contains(where: { strongYes.contains($0) }) || strongYes.contains(joined) { return true }
        }
        if words.allSatisfy({ no.contains($0) }) || no.contains(joined) {
            if words.contains(where: { strongNo.contains($0) }) || strongNo.contains(joined) { return false }
        }
        return nil
    }
}
