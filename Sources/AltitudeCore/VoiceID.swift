import AVFoundation
import CSherpa
import Foundation

// MARK: - Speaker verification (sherpa-onnx speaker embeddings, in-process)

/// Turns speech into a voice fingerprint (a unit vector) and compares it with the voice you enrolled.
/// Only fingerprints are kept, never recordings. A filter against other people and the TV, not a lock.
public final class VoiceID: @unchecked Sendable {
    private let ex: OpaquePointer
    private let lock = NSLock()
    public let dim: Int

    public static let modelURL = URL(string: "https://github.com/k2-fsa/sherpa-onnx/releases/download/speaker-recongition-models/3dspeaker_speech_campplus_sv_zh_en_16k-common_advanced.onnx")!
    public static let megabytes = 28
    public static var modelFile: URL { Paths.models.appendingPathComponent("voiceid-campplus.onnx") }
    public static var installed: Bool { FileManager.default.fileExists(atPath: modelFile.path) }
    public static let defaultThreshold: Float = 0.6
    /// Each enrollment clip must hold at least this much speech (seconds) to make a useful fingerprint.
    public static let minSeconds = 1.5

    public init(model: URL = VoiceID.modelFile) throws {
        guard Sherpa.runtimeAvailable else { throw ProviderError(message: "speech runtime unavailable on this Mac") }
        guard FileManager.default.fileExists(atPath: model.path) else { throw ProviderError(message: "voice ID model missing in \(model.path)") }
        let path = strdup(model.path), provider = strdup("cpu")
        defer { free(path); free(provider) }
        var cfg = SherpaOnnxSpeakerEmbeddingExtractorConfig()
        cfg.model = UnsafePointer(path); cfg.provider = UnsafePointer(provider); cfg.num_threads = 2
        guard let e = SherpaOnnxCreateSpeakerEmbeddingExtractor(&cfg) else { throw ProviderError(message: "could not load the voice ID model") }
        ex = e
        dim = Int(SherpaOnnxSpeakerEmbeddingExtractorDim(e))
    }
    deinit { SherpaOnnxDestroySpeakerEmbeddingExtractor(ex) }

    /// 16 kHz mono samples in, unit-length fingerprint out; nil if the clip is too short to judge.
    public func embed(_ samples: [Float]) -> [Float]? {
        lock.lock(); defer { lock.unlock() }
        guard let s = SherpaOnnxSpeakerEmbeddingExtractorCreateStream(ex) else { return nil }
        defer { SherpaOnnxDestroyOnlineStream(s) }
        samples.withUnsafeBufferPointer { SherpaOnnxOnlineStreamAcceptWaveform(s, 16000, $0.baseAddress, Int32($0.count)) }
        SherpaOnnxOnlineStreamInputFinished(s)
        guard SherpaOnnxSpeakerEmbeddingExtractorIsReady(ex, s) != 0, let v = SherpaOnnxSpeakerEmbeddingExtractorComputeEmbedding(ex, s) else { return nil }
        defer { SherpaOnnxSpeakerEmbeddingExtractorDestroyEmbedding(v) }
        return Self.normalized(Array(UnsafeBufferPointer(start: v, count: dim)))
    }

    /// Score of a whole turn against a profile: its voiced part when there is enough of it, else all of it.
    public static func score(_ audio: [Float], profile: VoiceProfile, id: VoiceID) -> Float {
        let v = voiced(audio)
        guard let e = id.embed(v.count >= 8000 ? v : audio) else { return 0 }   // too short to tell: not accepted
        return profile.score(e)
    }

    public static func normalized(_ v: [Float]) -> [Float] {
        let n = sqrt(v.reduce(0) { $0 + $1 * $1 })
        return n > 0 ? v.map { $0 / n } : v
    }

    public static func cosine(_ a: [Float], _ b: [Float]) -> Float {
        guard a.count == b.count, !a.isEmpty else { return 0 }
        return zip(a, b).reduce(0) { $0 + $1.0 * $1.1 }
    }

    /// Only the voiced part of a clip (20 ms frames above the noise floor), so pauses don't blur the fingerprint.
    public static func voiced(_ samples: [Float]) -> [Float] {
        let frame = 320
        guard samples.count >= frame else { return [] }
        let frames = stride(from: 0, to: samples.count, by: frame).map { Array(samples[$0..<min($0 + frame, samples.count)]) }
        let rms = frames.map { f in sqrt(f.reduce(0) { $0 + $1 * $1 } / Float(max(1, f.count))) }
        let floor = rms.sorted()[rms.count / 10]
        let gate = max(0.01, floor * 3)
        return zip(frames, rms).filter { $0.1 > gate }.flatMap(\.0)
    }
}

/// The enrolled voice: one fingerprint per clip you read, plus their average. Saved next to the settings.
public struct VoiceProfile: Codable, Sendable {
    public var samples: [[Float]]

    public init(samples: [[Float]]) { self.samples = samples }

    public var mean: [Float] {
        guard let first = samples.first else { return [] }
        var m = [Float](repeating: 0, count: first.count)
        for s in samples where s.count == m.count { for i in m.indices { m[i] += s[i] } }
        return VoiceID.normalized(m)
    }

    /// How much a clip sounds like you, about -1...1: the best match against the average and each clip you read.
    public func score(_ e: [Float]) -> Float {
        ([mean] + samples).map { VoiceID.cosine($0, e) }.max() ?? 0
    }

    public static var file: URL { Paths.support.appendingPathComponent("voice-profile.json") }
    public static func load() -> VoiceProfile? {
        guard let d = try? Data(contentsOf: file), let p = try? JSONDecoder().decode(VoiceProfile.self, from: d), !p.samples.isEmpty else { return nil }
        return p
    }
    public func save() throws { try JSONEncoder().encode(self).write(to: Self.file, options: .atomic) }
    public static func delete() { try? FileManager.default.removeItem(at: file) }
}

/// Records a few seconds from the microphone as 16 kHz mono (voice enrollment).
public final class Recorder: @unchecked Sendable {
    private let engine = AVAudioEngine()
    private let target = AVAudioFormat(commonFormat: .pcmFormatFloat32, sampleRate: 16000, channels: 1, interleaved: false)!
    private let lock = NSLock()
    private var samples: [Float] = []
    public var onLevel: (@Sendable (Float) -> Void)?

    public init() {}

    public func record(seconds: Double, done: @escaping @Sendable ([Float]) -> Void) throws {
        guard AVCaptureDevice.default(for: .audio) != nil else { throw ProviderError(message: "no microphone found") }
        let input = engine.inputNode
        let fmt = input.outputFormat(forBus: 0)
        guard fmt.sampleRate > 0, fmt.channelCount > 0, let converter = AVAudioConverter(from: fmt, to: target) else {
            throw ProviderError(message: "the microphone isn't available")
        }
        lock.withLock { samples = [] }
        input.installTap(onBus: 0, bufferSize: 1600, format: fmt) { [weak self] buf, _ in
            guard let self else { return }
            let cap = AVAudioFrameCount(Double(buf.frameLength) * 16000 / buf.format.sampleRate) + 32
            guard let out = AVAudioPCMBuffer(pcmFormat: self.target, frameCapacity: cap) else { return }
            var fed = false
            converter.convert(to: out, error: nil) { _, status in
                if fed { status.pointee = .noDataNow; return nil }
                fed = true; status.pointee = .haveData; return buf
            }
            guard let ch = out.floatChannelData?[0] else { return }
            let chunk = Array(UnsafeBufferPointer(start: ch, count: Int(out.frameLength)))
            self.lock.withLock { self.samples += chunk }
            let rms = sqrt(chunk.reduce(0) { $0 + $1 * $1 } / Float(max(1, chunk.count)))
            self.onLevel?(min(1, rms * 12))
        }
        engine.prepare()
        try engine.start()
        DispatchQueue.global().asyncAfter(deadline: .now() + seconds) { [self] in
            engine.inputNode.removeTap(onBus: 0)
            engine.stop()
            done(lock.withLock { samples })
        }
    }
}
