import CSherpa
import Foundation

// MARK: - Korean text to speech (Supertonic 3 via sherpa-onnx, in-process)

/// Reads Korean replies: Kokoro has no Korean voice and reads Hangul with English rules.
/// Supertonic 3 (Supertone, OpenRAIL) is int8, 10 voices, about 3x faster than real time on the CPU.
public final class Supertonic: @unchecked Sendable {
    private let tts: OpaquePointer
    public let sampleRate: Int

    public static let url = URL(string: "https://github.com/k2-fsa/sherpa-onnx/releases/download/tts-models/sherpa-onnx-supertonic-3-tts-int8-2026-05-11.tar.bz2")!
    public static let megabytes = 129
    /// The voice styles in voice.bin, by speaker id.
    public static let voices: [(id: Int32, name: String)] = (0..<10).map { (Int32($0), "Voice \($0 + 1)") }
    /// Denoising steps: 8 sounds noticeably cleaner than the default 5 and still runs about 3x faster than real time.
    static let steps = 8

    public init(dir: URL = Supertonic.defaultDir,
                threads: Int32 = Int32(ProcessInfo.processInfo.environment["ALTITUDE_TTS_THREADS"] ?? "") ?? 4) throws {
        guard Kokoro.runtimeAvailable else { throw ProviderError(message: "speech runtime unavailable on this Mac") }
        let files = ["duration_predictor.int8.onnx", "text_encoder.int8.onnx", "vector_estimator.int8.onnx", "vocoder.int8.onnx",
                     "tts.json", "unicode_indexer.bin", "voice.bin"]
        guard files.allSatisfy({ FileManager.default.fileExists(atPath: dir.appendingPathComponent($0).path) }) else {
            throw ProviderError(message: "Korean voice missing in \(dir.path)")
        }
        let owned = files.map { strdup(dir.appendingPathComponent($0).path) } + [strdup("cpu")]
        defer { owned.forEach { free($0) } }
        var cfg = SherpaOnnxOfflineTtsConfig()
        cfg.model.supertonic.duration_predictor = UnsafePointer(owned[0]); cfg.model.supertonic.text_encoder = UnsafePointer(owned[1])
        cfg.model.supertonic.vector_estimator = UnsafePointer(owned[2]); cfg.model.supertonic.vocoder = UnsafePointer(owned[3])
        cfg.model.supertonic.tts_json = UnsafePointer(owned[4]); cfg.model.supertonic.unicode_indexer = UnsafePointer(owned[5])
        cfg.model.supertonic.voice_style = UnsafePointer(owned[6])
        cfg.model.num_threads = threads
        cfg.model.provider = UnsafePointer(owned[7])
        cfg.max_num_sentences = 1
        guard let t = SherpaOnnxCreateOfflineTts(&cfg) else { throw ProviderError(message: "could not load the Korean voice from \(dir.path)") }
        tts = t
        sampleRate = Int(SherpaOnnxOfflineTtsSampleRate(t))
    }
    deinit { SherpaOnnxDestroyOfflineTts(tts) }

    public static var defaultDir: URL { Paths.models.appendingPathComponent("supertonic") }
    public static var installed: Bool { FileManager.default.fileExists(atPath: defaultDir.appendingPathComponent("vocoder.int8.onnx").path) }

    /// The chosen voice if the model has it, else the first.
    public static func voice(_ wanted: Int32) -> Int32 { voices.contains { $0.id == wanted } ? wanted : 0 }

    public func synthesize(_ text: String, voice: Int32 = 0, speed: Float = 1.05, lang: String = "ko") -> [Float] {
        var cfg = SherpaOnnxGenerationConfig()
        cfg.sid = voice
        cfg.speed = speed
        cfg.silence_scale = 0.2
        cfg.num_steps = Int32(Self.steps)
        let extra = #"{"lang":"\#(lang)"}"#
        guard let audio = extra.withCString({ e -> UnsafePointer<SherpaOnnxGeneratedAudio>? in
            cfg.extra = e
            return SherpaOnnxOfflineTtsGenerateWithConfig(tts, text, &cfg, nil, nil)
        }) else { return [] }
        defer { SherpaOnnxDestroyOfflineTtsGeneratedAudio(audio) }
        return Array(UnsafeBufferPointer(start: audio.pointee.samples, count: Int(audio.pointee.n)))
    }

    /// Downloads and unpacks the model (sherpa-onnx release) into `defaultDir`.
    public static func download(progress: @escaping @Sendable (Double) -> Void = { _ in }) async throws {
        let parent = defaultDir.deletingLastPathComponent()
        let tmp = parent.appendingPathComponent("supertonic.tar.bz2")
        try await Download.fetch(url, to: tmp) { progress($0 * 0.95) }   // unpacking is the last 5 %
        defer { try? FileManager.default.removeItem(at: tmp) }
        let staging = parent.appendingPathComponent("supertonic-download")
        try? FileManager.default.removeItem(at: staging)
        try FileManager.default.createDirectory(at: staging, withIntermediateDirectories: true)
        let tar = Process()
        tar.executableURL = URL(fileURLWithPath: "/usr/bin/tar")
        tar.arguments = ["-xjf", tmp.path, "-C", staging.path, "--strip-components", "1"]
        try tar.run(); tar.waitUntilExit()
        guard tar.terminationStatus == 0, FileManager.default.fileExists(atPath: staging.appendingPathComponent("vocoder.int8.onnx").path) else {
            try? FileManager.default.removeItem(at: staging); throw ProviderError(message: "could not unpack the Korean voice")
        }
        try? FileManager.default.removeItem(at: defaultDir)
        try FileManager.default.moveItem(at: staging, to: defaultDir)
    }
}
