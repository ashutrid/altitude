import AVFoundation
import Foundation

public enum Bench {
    public static func rssMB() -> Double {
        var info = mach_task_basic_info()
        var count = mach_msg_type_number_t(MemoryLayout<mach_task_basic_info>.size / MemoryLayout<natural_t>.size)
        let kr = withUnsafeMutablePointer(to: &info) {
            $0.withMemoryRebound(to: integer_t.self, capacity: Int(count)) { task_info(mach_task_self_, task_flavor_t(MACH_TASK_BASIC_INFO), $0, &count) }
        }
        return kr == KERN_SUCCESS ? Double(info.resident_size) / 1_048_576 : 0
    }

    static func time<T>(_ body: () throws -> T) rethrows -> (T, Double) {
        let t0 = CFAbsoluteTimeGetCurrent(); let r = try body(); return (r, CFAbsoluteTimeGetCurrent() - t0)
    }

    public static func resample(_ samples: [Float], from rate: Int, to target: Int = 16000) -> [Float] {
        guard rate != target, !samples.isEmpty else { return samples }
        let inF = AVAudioFormat(standardFormatWithSampleRate: Double(rate), channels: 1)!
        let outF = AVAudioFormat(commonFormat: .pcmFormatFloat32, sampleRate: Double(target), channels: 1, interleaved: false)!
        let inB = AVAudioPCMBuffer(pcmFormat: inF, frameCapacity: AVAudioFrameCount(samples.count))!
        inB.frameLength = inB.frameCapacity
        samples.withUnsafeBufferPointer { inB.floatChannelData![0].update(from: $0.baseAddress!, count: samples.count) }
        let outB = AVAudioPCMBuffer(pcmFormat: outF, frameCapacity: AVAudioFrameCount(Double(samples.count) * Double(target) / Double(rate)) + 64)!
        let conv = AVAudioConverter(from: inF, to: outF)!
        var fed = false
        conv.convert(to: outB, error: nil) { _, st in if fed { st.pointee = .endOfStream; return nil }; fed = true; st.pointee = .haveData; return inB }
        return Array(UnsafeBufferPointer(start: outB.floatChannelData![0], count: Int(outB.frameLength)))
    }

    /// Word-level similarity (0...1) for checking STT round trips.
    public static func wordAccuracy(_ a: String, _ b: String) -> Double {
        let norm = { (s: String) in s.lowercased().components(separatedBy: CharacterSet.alphanumerics.inverted).filter { !$0.isEmpty } }
        let x = norm(a), y = norm(b)
        guard !x.isEmpty else { return y.isEmpty ? 1 : 0 }
        var d = Array(0...y.count)
        for i in 1...x.count {
            var prev = d[0]; d[0] = i
            for j in stride(from: 1, through: y.count, by: 1) {
                let cur = d[j]
                d[j] = min(d[j] + 1, d[j - 1] + 1, prev + (x[i - 1] == y[j - 1] ? 0 : 1))
                prev = cur
            }
        }
        return max(0, 1 - Double(d[y.count]) / Double(x.count))
    }

    public static func run(settings: Settings) async {
        var r: [String: Any] = [:]
        func row(_ k: String, _ v: Any) { r[k] = v; print(k.padding(toLength: 34, withPad: " ", startingAt: 0), v) }
        func ms(_ s: Double) -> Double { (s * 10000).rounded() / 10 }
        row("rss_start_mb", Int(rssMB()))

        // Screen capture (what every agent step pays).
        if Screen.hasPermission {
            var times: [Double] = []
            var bytes = 0
            for _ in 0..<5 {
                let t0 = CFAbsoluteTimeGetCurrent()
                if let f = try? await Screen.capture(maxWidth: settings.screenshotWidth) { bytes = f.jpeg.count }
                times.append(CFAbsoluteTimeGetCurrent() - t0)
            }
            row("capture_ms_median", ms(times.sorted()[2]))
            row("capture_jpeg_kb", bytes / 1024)
        }

        // TTS
        var spoken: [Float] = [], rate = 44100
        let phrase = ProcessInfo.processInfo.environment["ALTITUDE_BENCH_PHRASE"] ?? "Opening Safari and searching for flights to Tokyo."
        if let (k, load) = try? time({ try Supertonic() }) {
            row("tts_load_ms", ms(load))
            let (s1, t1) = time { k.synthesize(phrase, voice: settings.replyVoice, speed: settings.ttsSpeed, lang: "en") }
            let (_, t2) = time { k.synthesize("Clicking the blue button.", voice: settings.replyVoice, speed: settings.ttsSpeed, lang: "en") }
            spoken = s1; rate = k.sampleRate
            row("tts_first_ms (10 words)", ms(t1))
            row("tts_status_ms (4 words)", ms(t2))
            row("tts_realtime_factor", String(format: "%.3f", t1 / (Double(s1.count) / Double(rate))))
            row("rss_after_tts_mb", Int(rssMB()))
        } else { row("tts", "Supertonic model missing in \(Supertonic.defaultDir.path)") }

        // STT, fed with the TTS audio: a full local round trip.
        // Every speech model on this Mac (the picker's recommendation is based on these numbers).
        for model in WhisperModel.all where model.installed {
            let name = model.id
            guard let (w, load) = try? time({ try Whisper(model: Whisper.modelURL(name)) }) else { row("stt", "missing \(name)"); continue }
            row("stt_model", name)
            row("stt_load_ms \(name)", ms(load))
            if !spoken.isEmpty {
                let audio = resample(spoken, from: rate)
                _ = w.transcribe(Array(audio.prefix(16000)))   // warm Metal kernels
                let (text, t) = time { w.transcribe(audio) }
                row("stt_ms \(name) (\(String(format: "%.1f", Double(audio.count) / 16000)) s audio)", ms(t))
                row("stt_text \(name)", text)
                row("stt_word_accuracy \(name)", String(format: "%.2f", wordAccuracy(phrase, text)))
            }
            row("rss_after_stt_mb \(name)", Int(rssMB()))
        }

        // First token from the planner model, when one is reachable.
        let p = settings.providers.first { $0.id == settings.activeProvider }
            ?? settings.providers.first { $0.id == settings.fastProvider }
        if let p {
            var c = ChatClient(p); c.maxTokens = 24
            do {
                let (_, u) = try await c.stream([ChatMessage(.system, "Reply with one word."), ChatMessage(.user, "Say ready.")]) { _ in }
                row("first_token_ms (\(p.id) \(p.model))", u.firstTokenSeconds.map { ms($0) } ?? -1)
            } catch { row("first_token", "\(p.id) unreachable: \(error.localizedDescription)") }
        }

        if let data = try? JSONSerialization.data(withJSONObject: r, options: [.prettyPrinted, .sortedKeys]) {
            try? data.write(to: Paths.support.appendingPathComponent("bench.json"))
        }
    }
}
