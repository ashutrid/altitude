import AVFoundation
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
        for i in 0..<whisper_full_n_segments(ctx) { text += String(cString: whisper_full_get_segment_text(ctx, i)) }
        return draft ? Self.collapseRepeats(Self.clean(text)) : Self.clean(text)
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

    static let style = "Open Safari, then search for pancake recipes. In Notes, make the first line bold."
    static let styleKo = "사파리를 열고 팬케이크 레시피를 검색해 줘. 메모에서 첫 줄을 굵게 만들어 줘."

    public static func clean(_ s: String) -> String {
        var t = s.trimmingCharacters(in: .whitespacesAndNewlines)
        // Whisper's non-speech hallucinations on silence/noise.
        for junk in ["[BLANK_AUDIO]", "(silence)", "[ Silence ]", "[Music]", "(music)", "[MUSIC]", "(wind blowing)"] { t = t.replacingOccurrences(of: junk, with: "") }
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
    public var onLevel: (@Sendable (Float) -> Void)?
    public var onSpeaking: (@Sendable (Bool) -> Void)?
    /// A turn that isn't your voice (see VoiceID) is dropped before transcription; called with its score.
    public var onRejected: (@Sendable (Float) -> Void)?
    private var verify: (@Sendable ([Float]) -> (ok: Bool, score: Float))?
    public private(set) var muted = false
    public static let defaultSilence = 1.6
    public var silence = Listener.defaultSilence
    public static let maxTurn = 16000 * 90   // samples: a safety cap, far past any spoken instruction

    private let engine = AVAudioEngine()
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
    private var noiseFloor: Float = 0.004
    public private(set) var running = false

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
        // Without an input device the tap below raises an Objective-C exception, which Swift can't catch.
        guard AVCaptureDevice.default(for: .audio) != nil else { throw ProviderError(message: "no microphone found. Connect one, or click Altitude to type") }
        let input = engine.inputNode
        let fmt = input.outputFormat(forBus: 0)
        guard fmt.sampleRate > 0, fmt.channelCount > 0 else { throw ProviderError(message: "the microphone isn't available. Click Altitude to type") }
        converter = AVAudioConverter(from: fmt, to: target)
        input.installTap(onBus: 0, bufferSize: 1600, format: fmt) { [weak self] buf, _ in self?.ingest(buf) }
        engine.prepare()
        try engine.start()
        running = true
    }

    public func stop() {
        guard running else { return }
        engine.inputNode.removeTap(onBus: 0)
        engine.stop()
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
        onLevel?(min(1, rms * 12))
        let threshold = max(0.012, noiseFloor * 3.5)
        if rms > threshold {
            if !speaking { speaking = true; onSpeaking?(true) }
            quietSamples = 0
        } else {
            noiseFloor = noiseFloor * 0.97 + rms * 0.03
            if speaking { quietSamples += samples.count }
        }
        if speaking {
            segment += samples
            if Double(quietSamples) / 16000 >= Self.endOfTurn(after: lastDraft, base: silence) || segment.count > Self.maxTurn { endTurn() }
            // First draft after 1.2 s: shorter clips make Whisper repeat itself ("open my, open my").
            else if !partialBusy, segment.count >= 19200, segment.count - partialAt >= 16000 * 7 / 10 {
                // Live transcript: re-read the turn so far off the capture queue; a stale result is dropped. It also
                // tells the end-of-turn check whether your words so far trail off.
                partialBusy = true; partialAt = segment.count
                let audio = segment, id = utterance
                partialQueue.async {
                    let text = self.whisper.transcribe(audio, draft: true)
                    self.queue.async {
                        self.partialBusy = false
                        guard id == self.utterance, !text.isEmpty else { return }
                        self.lastDraft = text
                        self.onPartial?(text)
                    }
                }
            }
        } else {
            // Keep ~0.25 s of pre-roll so the first syllable isn't clipped.
            segment = Array((segment + samples).suffix(4000))
        }
    }
}

// MARK: - Text to speech (Kokoro via sherpa-onnx, in-process)

public final class Kokoro: @unchecked Sendable {
    private let tts: OpaquePointer
    public let sampleRate: Int

    public init(dir: URL = Kokoro.defaultDir,
                threads: Int32 = Int32(ProcessInfo.processInfo.environment["ALTITUDE_TTS_THREADS"] ?? "") ?? 4,
                provider: String = ProcessInfo.processInfo.environment["ALTITUDE_TTS_PROVIDER"] ?? "cpu") throws {
        let path = { (p: String) -> UnsafeMutablePointer<CChar>? in
            let url = dir.appendingPathComponent(p)
            return FileManager.default.fileExists(atPath: url.path) ? strdup(url.path) : nil   // lexicon/dict are optional
        }
        let owned = [path("model.int8.onnx"), path("voices.bin"), path("tokens.txt"), path("espeak-ng-data"),
                     path("dict"), path("lexicon-us-en.txt"), strdup(provider), strdup("en-us")]
        defer { owned.forEach { free($0) } }
        guard Kokoro.runtimeAvailable else { throw ProviderError(message: "speech runtime unavailable on this Mac") }
        guard owned[0] != nil, owned[1] != nil, owned[2] != nil else { throw ProviderError(message: "Kokoro model missing in \(dir.path)") }
        var cfg = SherpaOnnxOfflineTtsConfig()
        cfg.model.kokoro.model = UnsafePointer(owned[0]); cfg.model.kokoro.voices = UnsafePointer(owned[1])
        cfg.model.kokoro.tokens = UnsafePointer(owned[2]); cfg.model.kokoro.data_dir = UnsafePointer(owned[3])
        cfg.model.kokoro.dict_dir = UnsafePointer(owned[4]); cfg.model.kokoro.lexicon = UnsafePointer(owned[5])
        if owned[5] != nil { cfg.model.kokoro.lang = UnsafePointer(owned[7]) }
        cfg.model.kokoro.length_scale = 1.0
        cfg.model.num_threads = threads
        cfg.model.provider = UnsafePointer(owned[6])
        cfg.max_num_sentences = 1
        guard let t = SherpaOnnxCreateOfflineTts(&cfg) else { throw ProviderError(message: "could not load Kokoro from \(dir.path)") }
        tts = t
        sampleRate = Int(SherpaOnnxOfflineTtsSampleRate(t))
    }

    public static var installed: Bool { FileManager.default.fileExists(atPath: defaultDir.appendingPathComponent("model.int8.onnx").path) }

    /// Downloads and unpacks Kokoro (sherpa-onnx release, int8, 28 English voices) into `defaultDir`.
    public static func download(from url: URL = URL(string: "https://github.com/k2-fsa/sherpa-onnx/releases/download/tts-models/kokoro-int8-multi-lang-v1_0.tar.bz2")!,
                                progress: @escaping @Sendable (Double) -> Void = { _ in }) async throws {
        let parent = defaultDir.deletingLastPathComponent()
        let tmp = parent.appendingPathComponent("kokoro.tar.bz2")
        try await Download.fetch(url, to: tmp) { progress($0 * 0.95) }   // unpacking is the last 5 %
        defer { try? FileManager.default.removeItem(at: tmp) }
        let staging = parent.appendingPathComponent("kokoro-download")
        try? FileManager.default.removeItem(at: staging)
        try FileManager.default.createDirectory(at: staging, withIntermediateDirectories: true)
        let tar = Process()
        tar.executableURL = URL(fileURLWithPath: "/usr/bin/tar")
        tar.arguments = ["-xjf", tmp.path, "-C", staging.path, "--strip-components", "1"]
        try tar.run(); tar.waitUntilExit()
        guard tar.terminationStatus == 0, FileManager.default.fileExists(atPath: staging.appendingPathComponent("model.int8.onnx").path) else {
            try? FileManager.default.removeItem(at: staging); throw ProviderError(message: "could not unpack the voice")
        }
        try? FileManager.default.removeItem(at: defaultDir)
        try FileManager.default.moveItem(at: staging, to: defaultDir)
    }

    /// English voices in the installed voice pack, by speaker id. v1.0 (current download) has 28; v1.1 (Altitude 1.0) has 3.
    public static func englishVoices(dir: URL = defaultDir) -> [(id: Int32, name: String)] {
        let size = (try? FileManager.default.attributesOfItem(atPath: dir.appendingPathComponent("voices.bin").path)[.size] as? Int) ?? 0
        if size / (510 * 256 * 4) == 103 { return [(0, "Maple"), (1, "Sol"), (2, "Vale (British)")] }
        let names = ["Alloy", "Aoede", "Bella", "Heart", "Jessica", "Kore", "Nicole", "Nova", "River", "Sarah", "Sky",
                     "Adam", "Echo", "Eric", "Fenrir", "Liam", "Michael", "Onyx", "Puck", "Santa",
                     "Alice (British)", "Emma (British)", "Isabella (British)", "Lily (British)",
                     "Daniel (British)", "Fable (British)", "George (British)", "Lewis (British)"]
        return names.enumerated().map { (Int32($0.offset), $0.element) }
    }

    /// The chosen voice if the installed pack has it as an English voice, else the pack's first one.
    public static func voice(_ wanted: Int32) -> Int32 {
        let list = englishVoices()
        return list.contains { $0.id == wanted } ? wanted : list.first?.id ?? 0
    }

    public static var defaultDir: URL {
        if let d = ProcessInfo.processInfo.environment["ALTITUDE_TTS_DIR"] { return URL(fileURLWithPath: d) }
        return Paths.models.appendingPathComponent("kokoro")
    }
    deinit { SherpaOnnxDestroyOfflineTts(tts) }

    /// The sherpa/onnxruntime dylibs are weak-linked; this is false if dyld couldn't load them.
    public static let runtimeAvailable = dlsym(UnsafeMutableRawPointer(bitPattern: -2), "SherpaOnnxCreateOfflineTts") != nil

    public func synthesize(_ text: String, voice: Int32 = 0, speed: Float = 1.1) -> [Float] {
        guard let audio = SherpaOnnxOfflineTtsGenerate(tts, text, voice, speed) else { return [] }
        defer { SherpaOnnxDestroyOfflineTtsGeneratedAudio(audio) }
        return Array(UnsafeBufferPointer(start: audio.pointee.samples, count: Int(audio.pointee.n)))
    }
}

/// Speaks status updates without ever blocking the caller. While one line is being synthesized, newer lines
/// replace older queued ones, so speech never lags far behind what the agent is doing.
public final class Speaker: @unchecked Sendable {
    public var voice: Int32 = 0
    public var speed: Float = 1.15
    public var enabled = true
    /// Supertonic voice for lines with Hangul (Kokoro has no Korean).
    public var koreanVoice: Int32 = 0
    public var onLatency: (@Sendable (Double) -> Void)?
    public var onError: (@Sendable (String) -> Void)?
    private var loadError: String?

    private let queue = DispatchQueue(label: "altitude.tts", qos: .userInitiated)
    private let lock = NSLock()
    private var pending: (String, Date)?
    private var busy = false
    private var kokoro: Kokoro?
    private var supertonic: Supertonic?
    private let engine = AVAudioEngine()
    private let player = AVAudioPlayerNode()
    private var format: AVAudioFormat?
    private var lastUse = Date()
    private var epoch = 0   // bumped by stop() and by each new line, so sentences of an older line are dropped

    public init() {}

    public func say(_ text: String) {
        let t = text.trimmingCharacters(in: .whitespacesAndNewlines)
        guard enabled, !t.isEmpty else { return }
        guard Self.isKorean(t) ? Supertonic.installed : Kokoro.installed else { return }   // not downloaded yet: replies are only shown
        let start: Bool = lock.withLock { pending = (t, Date()); epoch += 1; if busy { return false }; busy = true; return true }
        if start { queue.async { self.drain() } }
    }

    public func stop() {
        lock.withLock { pending = nil; epoch += 1 }
        player.stop()
    }

    /// Hangul anywhere in the line: Kokoro would read it with English rules, so Supertonic reads it instead.
    public static func isKorean(_ s: String) -> Bool {
        s.unicodeScalars.contains { (0xAC00...0xD7A3).contains($0.value) || (0x1100...0x11FF).contains($0.value) || (0x3130...0x318F).contains($0.value) }
    }

    /// Releases the TTS models (~150 MB each).
    public func unload() { queue.async { self.kokoro = nil; self.supertonic = nil } }

    public func warm() { queue.async { _ = self.loadIfNeeded() } }

    private func loadIfNeeded() -> Kokoro? {
        if kokoro == nil {
            do { kokoro = try Kokoro() } catch { loadError = "\(error)" }
        }
        return kokoro
    }

    private func loadKorean() -> Supertonic? {
        if supertonic == nil {
            do { supertonic = try Supertonic() } catch { loadError = "\(error)" }
        }
        return supertonic
    }

    /// The engine for one line: (synthesize a sentence, its sample rate).
    private func synthesizer(for text: String) -> (synth: (String) -> [Float], rate: Int)? {
        if Self.isKorean(text) {
            guard let s = loadKorean() else { return nil }
            // Supertonic's natural pace is a little quicker than Kokoro's at the same setting.
            let v = Supertonic.voice(koreanVoice), sp = speed * 0.9
            return ({ s.synthesize($0, voice: v, speed: sp) }, s.sampleRate)
        }
        guard let k = loadIfNeeded() else { return nil }
        let v = Kokoro.voice(voice), sp = speed
        return ({ k.synthesize($0, voice: v, speed: sp) }, k.sampleRate)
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
        // Kokoro is 24 kHz and Supertonic 44.1 kHz: reconnect the player when the rate changes.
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
        player.scheduleBuffer(buf)
        player.play()
    }
}
