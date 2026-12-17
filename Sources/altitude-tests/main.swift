import AVFoundation
import CoreGraphics
// Assert-based tests (Command Line Tools ship no XCTest). Run: swift run altitude-tests
import Foundation
import AltitudeCore

// `altitude-tests bench`: startup, capture, STT, TTS and first-token numbers (written to bench.json).
if CommandLine.arguments.dropFirst().first == "bench" {
    await Bench.run(settings: Settings.load())
    exit(0)
}

// `altitude-tests say <out.wav> <voice> <text>`: Supertonic to a WAV file (demo-video voice-overs), Korean or English.
if CommandLine.arguments.dropFirst().first == "say", CommandLine.arguments.count >= 5 {
    let a = CommandLine.arguments
    let text = a[4...].joined(separator: " ")
    let t0 = Date()
    let (samples, rate): ([Float], Int)
    let s = try Supertonic()
    (samples, rate) = (s.synthesize(text, voice: Int32(a[3]) ?? 0, lang: Speaker.isKorean(text) ? "ko" : "en"), s.sampleRate)
    print(String(format: "%.2f s audio in %.2f s (load + synthesis)", Double(samples.count) / Double(rate), Date().timeIntervalSince(t0)))
    try writeWAV(samples, rate: rate, to: a[2])
    exit(samples.isEmpty ? 1 : 0)
}

// `altitude-tests draft <model file> <wav> [language]`: live-transcript drafts of a recording, as they'd appear while you talk.
func drafts() throws {
    let a = CommandLine.arguments
    let w = try Whisper(model: Whisper.modelURL(a[2]))
    if a.count > 4 { w.language = a[4] }
    let f = try AVAudioFile(forReading: URL(fileURLWithPath: a[3]))
    let buf = AVAudioPCMBuffer(pcmFormat: f.processingFormat, frameCapacity: AVAudioFrameCount(f.length))!
    try f.read(into: buf)
    let s = Bench.resample(Array(UnsafeBufferPointer(start: buf.floatChannelData![0], count: Int(buf.frameLength))), from: Int(f.processingFormat.sampleRate))
    for n in stride(from: 11200, through: s.count, by: 11200) {
        let t0 = Date(); let text = w.transcribe(Array(s.prefix(n)), draft: true)
        print(String(format: "%.1fs %4.0fms  ", Double(n) / 16000, Date().timeIntervalSince(t0) * 1000) + text)
    }
    let t0 = Date(); let final = w.transcribe(s)
    print(String(format: "final (%.0f ms): ", Date().timeIntervalSince(t0) * 1000) + final)
}
// `altitude-tests voiceid <enroll.wav>... -- <test.wav>...`: voice ID scores of each test clip against the enrolled clips.
if CommandLine.arguments.dropFirst().first == "voiceid", let sep = CommandLine.arguments.firstIndex(of: "--") {
    func load(_ path: String) throws -> [Float] {
        let f = try AVAudioFile(forReading: URL(fileURLWithPath: path))
        let buf = AVAudioPCMBuffer(pcmFormat: f.processingFormat, frameCapacity: AVAudioFrameCount(f.length))!
        try f.read(into: buf)
        return Bench.resample(Array(UnsafeBufferPointer(start: buf.floatChannelData![0], count: Int(buf.frameLength))), from: Int(f.processingFormat.sampleRate))
    }
    let id = try VoiceID()
    let profile = VoiceProfile(samples: try CommandLine.arguments[2..<sep].map { try id.embed(VoiceID.voiced(load($0)))! })
    for path in CommandLine.arguments[(sep + 1)...] {
        let t0 = Date(); let s = VoiceID.score(try load(path), profile: profile, id: id)
        print(String(format: "%.3f  %4.0f ms  %@", s, Date().timeIntervalSince(t0) * 1000, (path as NSString).lastPathComponent))
    }
    exit(0)
}
// `altitude-tests mic <model> <seconds> [lang]`: the real microphone through Listener, as the app hears it.
if CommandLine.arguments.dropFirst().first == "mic" {
    let args = Array(CommandLine.arguments.dropFirst(2))
    let w = try Whisper(model: Whisper.modelURL(args[0])); w.language = args.count > 2 ? args[2] : "ko"
    let l = Listener(whisper: w)
    let t0 = Date(); let stamp = { String(format: "%5.1fs ", Date().timeIntervalSince(t0)) }
    l.onSpeaking = { print(stamp() + "speaking \($0)") }
    l.onPartial = { print(stamp() + "draft: " + $0) }
    l.onText = { print(stamp() + "TURN: " + $0) }
    l.onInputError = { print(stamp() + "INPUT ERROR: " + $0) }
    print("input:", AVCaptureDevice.default(for: .audio)?.localizedName ?? "none")
    try l.start(); print(stamp() + "listening")
    let end = Date() + (Double(args.count > 1 ? args[1] : "") ?? 20)
    while Date() < end { RunLoop.main.run(until: Date() + 0.2) }
    l.stop(); w.close(); exit(0)   // ggml's Metal teardown aborts if the context outlives exit()
}

// `altitude-tests exit-with-whisper <model file> [close]`: exit() while a Whisper is still referenced (the quit crash).
nonisolated(unsafe) var liveWhisper: Whisper?
if CommandLine.arguments.dropFirst().first == "exit-with-whisper", CommandLine.arguments.count >= 3 {
    liveWhisper = try Whisper(model: Whisper.modelURL(CommandLine.arguments[2]))
    _ = liveWhisper!.transcribe([Float](repeating: 0, count: 16000))
    if CommandLine.arguments.count > 3 { liveWhisper!.close() }
    exit(0)
}
if CommandLine.arguments.dropFirst().first == "draft", CommandLine.arguments.count >= 4 { try drafts(); exit(0) }   // Whisper is freed before exit

// `altitude-tests hear <model file> <clip.wav | pause:seconds>...`: replays clips and pauses through the real Listener in
// real time (as the microphone would deliver them) and prints each draft and each finished turn.
func readWAV(_ path: String) throws -> [Float] {
    let f = try AVAudioFile(forReading: URL(fileURLWithPath: path))
    let buf = AVAudioPCMBuffer(pcmFormat: f.processingFormat, frameCapacity: AVAudioFrameCount(f.length))!
    try f.read(into: buf)
    return Bench.resample(Array(UnsafeBufferPointer(start: buf.floatChannelData![0], count: Int(buf.frameLength))), from: Int(f.processingFormat.sampleRate))
}
func hear() throws {
    let a = CommandLine.arguments
    let w = try Whisper(model: Whisper.modelURL(a[2]))
    if let lang = ProcessInfo.processInfo.environment["ALTITUDE_STT_LANG"] { w.language = lang }   // e.g. ko
    let l = Listener(whisper: w)
    var audio: [Float] = []
    for item in a[3...] {
        if item.hasPrefix("pause:") { audio += [Float](repeating: 0, count: Int((Double(item.dropFirst(6)) ?? 1) * 16000)) }
        else { audio += try readWAV(item) }
    }
    print(String(format: "(speech ends at %.1fs of audio)", Double(audio.count) / 16000))
    audio += [Float](repeating: 0, count: 16000 * 4)
    let t0 = Date()
    final class Fed: @unchecked Sendable { var samples = 0 }
    let fed = Fed()
    let stamp = { String(format: "%5.1fs (audio %4.1fs) ", Date().timeIntervalSince(t0), Double(fed.samples) / 16000) }
    l.onPartial = { print(stamp() + "draft: " + $0 + (ConfirmAnswer.parse($0).map { " -> confirm answer \($0)" } ?? "")) }
    l.onText = { print(stamp() + "TURN: " + $0) }
    for start in stride(from: 0, to: audio.count, by: 1600) {
        l.feed(Array(audio[start..<min(start + 1600, audio.count)]))
        fed.samples = min(start + 1600, audio.count)
        Thread.sleep(until: t0 + Double(fed.samples) / 16000)   // real time, without drift
    }
    Thread.sleep(forTimeInterval: 3)
}
if CommandLine.arguments.dropFirst().first == "hear", CommandLine.arguments.count >= 4 { try hear(); exit(0) }

/// 16-bit mono PCM WAV.
func writeWAV(_ s: [Float], rate: Int, to path: String) throws {
    var d = Data()
    func u32(_ v: UInt32) { withUnsafeBytes(of: v.littleEndian) { d.append(contentsOf: $0) } }
    func u16(_ v: UInt16) { withUnsafeBytes(of: v.littleEndian) { d.append(contentsOf: $0) } }
    d.append(contentsOf: Array("RIFF".utf8)); u32(UInt32(36 + s.count * 2)); d.append(contentsOf: Array("WAVEfmt ".utf8))
    u32(16); u16(1); u16(1); u32(UInt32(rate)); u32(UInt32(rate * 2)); u16(2); u16(16)
    d.append(contentsOf: Array("data".utf8)); u32(UInt32(s.count * 2))
    for x in s { u16(UInt16(bitPattern: Int16(max(-1, min(1, x)) * 32767))) }
    try d.write(to: URL(fileURLWithPath: path))
}

var failures = 0, passed = 0
func check(_ cond: @autoclosure () -> Bool, _ name: String, file: String = #file, line: Int = #line) {
    if cond() { passed += 1 } else { failures += 1; print("FAIL \(name) (\(file.split(separator: "/").last!):\(line))") }
}

// Streaming parser: actions come out as soon as each object closes, across arbitrary chunk boundaries.
do {
    let reply = #"{"status":"Opening Safari","actions":[{"open":"Safari"},{"click":[10,20]},{"type":"a {tricky} \"str]ing\""}],"note":"x","done":false}"#
    var p = StreamingActionParser()
    var got: [[String: Any]] = []
    var sawStatusEarly = false
    for (i, ch) in reply.enumerated() {
        got += p.feed(String(ch))
        if i == 40 { sawStatusEarly = p.status == "Opening Safari" }
    }
    check(got.count == 3, "parser finds 3 actions")
    check(got.first?["open"] as? String == "Safari", "first action is open")
    check((got[1]["click"] as? [Int]) == [10, 20], "click coords")
    check(got.last?["type"] as? String == "a {tricky} \"str]ing\"", "braces/brackets/escapes inside strings")
    check(sawStatusEarly, "status is available before the reply finishes")
    let parsed = StreamingActionParser.parseReply("Sure!\n```json\n" + reply + "\n```")
    check(parsed?["done"] as? Bool == false, "lenient parse with fences and prose")
    var none = StreamingActionParser()
    check(none.feed(#"{"say":"hi","done":true}"#).isEmpty, "no actions key -> no actions")
    check(none.say == "hi", "say is available as soon as its string closes")
    var half = StreamingActionParser(); _ = half.feed(#"{"say":"Yes, I can he"#)
    check(half.say == nil, "a half-written say is not shown")
}

// Context window: old turns fold into a bounded summary; the newest screenshot is the only image.
do {
    var c = ContextWindow(keepTurns: 2, budgetTokens: 100_000)
    for i in 1...6 { c.append(user: "step \(i)", reply: #"{"done":false}"#, note: "did \(i)") }
    check(c.turns.count == 2, "keeps last 2 turns")
    check(c.summary.contains("did 1") && c.summary.contains("did 4") && !c.summary.contains("did 5"), "summary holds folded notes")
    let m = c.messages(system: "sys", current: "now", jpeg: Data([1, 2, 3]))
    check(m.filter { $0.jpeg != nil }.count == 1 && m.last?.jpeg != nil, "only newest message carries an image")
    var tight = ContextWindow(keepTurns: 50, budgetTokens: 60)
    for i in 1...20 { tight.append(user: String(repeating: "word ", count: 30) + "\(i)", reply: "{}", note: "n\(i)") }
    check(tight.turns.count <= 2, "token budget forces compaction (\(tight.turns.count) turns)")
    var long = ContextWindow(keepTurns: 1, budgetTokens: 100_000)
    for i in 1...500 { long.append(user: "u", reply: "{}", note: "note number \(i) with some words") }
    check(long.summary.count <= 900, "summary stays bounded")
}

// Key combos.
do {
    let cmdS = InputDriver.parseCombo("cmd+s")
    check(cmdS?.0 == 1 && cmdS?.1.contains(.maskCommand) == true, "cmd+s")
    check(InputDriver.parseCombo("return")?.0 == 36, "return")
    check(InputDriver.parseCombo("cmd+shift+t")?.1.contains(.maskShift) == true, "cmd+shift+t")
    check(InputDriver.parseCombo("cmd+-")?.0 == 27, "cmd+minus")
    check(InputDriver.parseCombo("nonsense") == nil, "unknown key -> nil")
}

// Frame coordinate mapping (model pixels -> screen points).
do {
    let f = Frame(jpeg: Data(), pixelSize: CGSize(width: 1024, height: 576), screenSize: CGSize(width: 1920, height: 1080), hash: 0, capturedAt: Date())
    let p = f.toScreen(512, 288)
    check(abs(p.x - 960) < 0.01 && abs(p.y - 540) < 0.01, "center maps to center")
    let side = Frame(jpeg: Data(), pixelSize: CGSize(width: 1024, height: 576), screenSize: CGSize(width: 1920, height: 1080), hash: 0, capturedAt: Date(), origin: CGPoint(x: 1920, y: -200))
    check(side.toScreen(0, 0) == CGPoint(x: 1920, y: -200), "second display: model pixels map into that display")
}

// Provider stream parsing for all three API shapes.
do {
    var u = Usage()
    let oa: [String: Any] = ["choices": [["delta": ["content": "Hi"]]]]
    let an: [String: Any] = ["type": "content_block_delta", "delta": ["type": "text_delta", "text": "Yo"]]
    let ge: [String: Any] = ["candidates": [["content": ["parts": [["text": "Hey"]]]]], "usageMetadata": ["promptTokenCount": 7]]
    check(ChatClient.parseDelta(oa, kind: .openai, usage: &u) == "Hi", "openai delta")
    check(ChatClient.parseDelta(an, kind: .anthropic, usage: &u) == "Yo", "anthropic delta")
    check(ChatClient.parseDelta(ge, kind: .gemini, usage: &u) == "Hey" && u.input == 7, "gemini delta + usage")
}

// Request building: Anthropic marks the system prefix cacheable; images only where enabled.
do {
    let msgs = [ChatMessage(.system, "S"), ChatMessage(.user, "U", jpeg: Data([0xFF, 0xD8]))]
    let an = try ChatClient(ProviderConfig(id: "a", name: "a", kind: .anthropic, baseURL: "https://x/v1", model: "m")).body(msgs)
    check(an.contains("cache_control") && an.contains("image/jpeg"), "anthropic cache_control + image")
    let blind = try ChatClient(ProviderConfig(id: "o", name: "o", kind: .openai, baseURL: "http://x/v1", model: "m", vision: false)).body(msgs)
    check(!blind.contains("image_url"), "vision=false sends no image")
    let ge = try ChatClient(ProviderConfig(id: "g", name: "g", kind: .gemini, baseURL: "https://x/v1beta", model: "m")).body(msgs)
    check(ge.contains("systemInstruction") && ge.contains("inline_data"), "gemini body")
} catch { check(false, "request building threw \(error)") }

// Settings round trip with missing keys.
do {
    let s = try JSONDecoder().decode(Settings.self, from: Data(#"{"activeProvider":"openai","ttsSpeed":1.3}"#.utf8))
    check(s.activeProvider == "openai" && s.ttsSpeed == 1.3 && s.maxSteps == 200 && s.speakReplies && s.sttModel == "", "partial config decodes with defaults")
    let old = try JSONDecoder().decode(Settings.self, from: Data(#"{"memory":["use Mail"],"ttsEnabled":false,"maxSteps":40,"sttModel":"ggml-base.en-q5_1.bin"}"#.utf8))
    check(old.memory == ["use Mail"] && old.speakReplies && old.maxSteps == 200 && old.sttModel == "", "1.0 config migrates (memory kept, replies on, recommended model)")
} catch { check(false, "settings decode threw \(error)") }

// Speech model recommendation by chip and memory; "" (Recommended) resolves to a model that is on disk.
check(WhisperModel.recommended(chip: "Apple M4", ramGB: 24).id.contains("turbo"), "16 GB+ M4 gets Turbo")
check(WhisperModel.recommended(chip: "Apple M2", ramGB: 8).id.contains("small"), "8 GB MacBook Air gets small")
check(WhisperModel.recommended(chip: "Apple M1", ramGB: 16).id.contains("small"), "plain M1 gets small")
check(WhisperModel.recommended(chip: "Intel(R) Core(TM) i5", ramGB: 8).id.contains("base"), "8 GB Intel gets base")
check(WhisperModel.resolve("ggml-large-v3-q5_0.bin").installed, "a missing choice falls back to an installed model")
check(WhisperModel.recommended(chip: "Apple M4", ramGB: 24, language: "ko").id == "ggml-large-v3-turbo-q5_0.bin", "Korean on a 16 GB+ M4 gets Turbo")
check(WhisperModel.recommended(chip: "Apple M2", ramGB: 8, language: "ko").id == "ggml-small-q5_1.bin", "Korean on 8 GB gets multilingual small")
check(WhisperModel.recommended(chip: "Intel(R) Core(TM) i5", ramGB: 8, language: "ko").multilingual, "Korean on Intel gets a multilingual model")
check(WhisperModel.all.filter(\.multilingual).allSatisfy { !$0.id.contains(".en") }, "only non-.en models are multilingual")
check(!WhisperModel.bundled.supports("ko") && WhisperModel.bundled.supports("en"), "base.en hears English only")
do {
    let s = try JSONDecoder().decode(Settings.self, from: Data(#"{"sttLanguage":"ko"}"#.utf8))
    check(s.sttLanguage == "ko" && Settings().sttLanguage == "en", "speech language decodes, defaults to English")
} catch { check(false, "sttLanguage decode threw \(error)") }
check(Speaker.isKorean("메모를 열었어요.") && Speaker.isKorean("Safari에서 찾았어요") && !Speaker.isKorean("Opened Notes."), "Hangul lines go to the Korean voice")
check(abs(VoiceID.cosine(VoiceID.normalized([3, 4]), VoiceID.normalized([6, 8])) - 1) < 1e-5, "same direction scores 1")
check(VoiceProfile(samples: [[1, 0], [0, 1]]).score([1, 0]) > VoiceProfile(samples: [[1, 0], [0, 1]]).score([-1, 0]), "an enrolled voice outscores its opposite")
check(VoiceID.voiced([Float](repeating: 0, count: 100)).isEmpty && VoiceID.voiced([]).isEmpty, "tiny or empty clips have no voiced part")
do {
    let s = try JSONDecoder().decode(Settings.self, from: Data("{}".utf8))
    check(!s.voiceLock && s.voiceLockThreshold == 0.6, "voice lock is off by default")
} catch { check(false, "voiceLock decode threw \(error)") }
for (t, want) in [("네", true), ("네.", true), ("예, 보내 줘", true), ("응", true), ("Okay.", true), ("yes, send it", true), ("확인", true),
                  ("아니요", false), ("취소해 줘", false), ("No.", false), ("보내지 마", false), ("잠깐만", false), ("don't", false)] as [(String, Bool)] {
    check(ConfirmAnswer.parse(t) == want, "\"\(t)\" answers \(want)")
}
for t in ["네 근데 제목은 내일 회의로 바꿔 줘", "메일 보내 줘", "it", "please", "", "Open Safari and search"] {
    check(ConfirmAnswer.parse(t) == nil, "\"\(t)\" is not a plain answer")
}
check(Whisper.dropEcho("사파리를 열고 팬케이크 레시피를 검색해 줘. 메모에서 첫 줄을 굵게 만들어 줘.", of: Whisper.styleKo) == "", "the Korean style example heard back from hiss is dropped")
check(Whisper.dropEcho("메모에서 첫줄을 굵게 만들어줘", of: Whisper.styleKo) == "", "the example is dropped whatever the spacing")
check(Whisper.dropEcho("메모 열어 줘.", of: Whisper.styleKo) == "메모 열어 줘.", "real speech is kept")
check(Whisper.dropEcho("In Notes, make the first line bold.", of: Whisper.style) == "", "the English style example is dropped")
check(Agent.sendKey("클로드에 출시할 내용이 있나요?") == Agent.sendKey("클로드에 출시할 내용이 있나요"), "a resend with different punctuation is the same message")
check(Agent.isAIChat(app: "Claude", titles: []) && Agent.isAIChat(app: "ChatGPT", titles: []) && Agent.isAIChat(app: "Herdr", titles: []), "the AI apps may settle")
check(Agent.isAIChat(app: "Google Chrome", titles: ["New chat - Claude"]) && Agent.isAIChat(app: "Safari", titles: ["ChatGPT"]), "their sites in a browser may settle")
check(!Agent.isAIChat(app: "Notes", titles: ["Claude notes"]) && !Agent.isAIChat(app: "Safari", titles: ["Naver"]), "other apps and sites wait at most 5 s")
check(Agent.review("{\"actions\":[{\"settle\":60}],\"done\":false}", width: 100, height: 100).problem == nil, "settle is a known action")
do {
    let w = 320, h = 200
    var a = [UInt8](repeating: 200, count: w * h), caret = a, words = a
    for y in 50..<60 { caret[y * w + 100] = 0 }                                   // a blinking cursor: 10 px
    for y in 80..<88 { for x in 20..<120 { words[y * w + x] = 0 } }             // a new line of text: 800 px
    check(Screen.changedShare(a, caret) < 0.0003, "a blinking cursor counts as still")
    check(Screen.changedShare(a, words) >= 0.0003, "a streaming line of text counts as changing")
    a[0] = 0; _ = a
}
let asked = "메시지를 김대리에게 보낼까요? 내용은 내일 회의 3시입니다."
check(Echo.isEcho("메시지를 김대리에게 보낼까요", of: asked), "the question heard back through the speakers is an echo")
check(Echo.isEcho("김 대리에게 보낼까요? 내용은 내일 회의", of: asked), "a part of it, spaced differently, is an echo too")
check(!Echo.isEcho("네", of: asked), "a short yes over the question is an answer, not an echo")
check(Echo.strip("메시지를 김대리에게 보낼까요? 아니 사파리 열어 줘.", of: asked) == "아니 사파리 열어 줘.", "your words over the echo are kept, the echo taken out")
check(Echo.strip("메시지를 김대리에게 보낼까요? 내용은 내일 회의 3시입니다.", of: asked) == "", "a turn that is only the echo is empty")
check(!Echo.isEcho("아니 사파리 열어 줘", of: asked), "a new request over the reply still counts")
// AirPods hiss (rms about 0.025) is learned as noise, not heard as speech; a quiet room keeps its floor.
check(Listener.speechThreshold(noise: 0.025) > 0.05, "steady AirPods hiss is not speech")
check(Listener.speechThreshold(noise: 0) == 0.012, "a silent room keeps the 0.012 floor")
check(Listener.speechThreshold(noise: min(0.3, Listener.maxNoise)) < 0.15, "talking from the first moment can't raise the bar above speech")
check(Supertonic.voice(99) == 0 && Supertonic.voice(3) == 3 && Supertonic.voices.count == 10, "unknown Korean voice falls back to the first")

// Word accuracy metric used by the STT benchmark.
check(Bench.wordAccuracy("open safari now", "Open Safari, now.") == 1, "word accuracy exact")
check(Bench.wordAccuracy("open safari now", "open safari") < 1, "word accuracy drop")

// End of turn: generous, and longer when the words so far trail off. Nothing acts on a pause mid-sentence.
check(Listener.endOfTurn(after: "Open Safari.", base: 1.6) == 1.6, "a finished sentence ends after the base pause")
check(Listener.endOfTurn(after: "Open Safari and", base: 1.6) > 2.5, "a trailing 'and' waits longer")
check(Listener.unfinished("Open Safari, um") && Listener.unfinished("search for,") && Listener.unfinished("open the..."), "fillers, commas and ellipses are unfinished")
check(!Listener.unfinished("Search for pancake recipes.") && !Listener.unfinished(""), "a complete request is finished")
check(Listener.defaultSilence >= 1.5, "default end-of-turn pause is at least 1.5 s")

check(Whisper.collapseRepeats("Open calculator. No weight. No weight. No weight.") == "Open calculator. No weight.", "looping drafts collapse")
check(Whisper.collapseRepeats("Open Safari and... Um...") == "Open Safari and... Um...", "drafts without repeats are unchanged")

// Whisper hallucination filter.
check(Whisper.clean(" [BLANK_AUDIO] ") == "", "blank audio filtered")
check(Whisper.clean(" Click the blue button. ") == "Click the blue button.", "text kept")

// CLI providers: conversation flattening and both CLIs' JSON event formats.
do {
    let f = CLIModel.flatten([ChatMessage(.system, "SYS"), ChatMessage(.user, "open safari"), ChatMessage(.assistant, "{\"done\":false}"),
                              ChatMessage(.user, "Continue.", jpeg: Data([1, 2]))])
    check(f.system == "SYS" && f.prompt.contains("User: open safari") && f.prompt.hasSuffix("Now:\nContinue.") && f.jpeg == Data([1, 2]), "flatten keeps history and newest image")
    var u = Usage(), text = "", failure: String?
    let delta = CLIModel.claudeEvent(["type": "stream_event", "event": ["type": "content_block_delta", "delta": ["type": "text_delta", "text": "{\"st"]]], &u, &text, &failure)
    _ = CLIModel.claudeEvent(["type": "result", "is_error": false, "result": "{\"st", "usage": ["input_tokens": 2, "cache_read_input_tokens": 1000, "output_tokens": 40]], &u, &text, &failure)
    check(delta == "{\"st" && text == "{\"st" && u.input == 1002 && u.cached == 1000 && u.output == 40 && failure == nil, "claude stream-json deltas + usage")
    _ = CLIModel.claudeEvent(["type": "result", "is_error": true, "result": "Not logged in"], &u, &text, &failure)
    check(failure == "Not logged in", "claude error surfaces")
    var u2 = Usage(), t2 = "", f2: String?
    let c = CLIModel.codexEvent(["type": "item.completed", "item": ["type": "agent_message", "text": "{\"done\":true}"]], &u2, &t2, &f2)
    _ = CLIModel.codexEvent(["type": "turn.completed", "usage": ["input_tokens": 900, "cached_input_tokens": 800, "output_tokens": 12]], &u2, &t2, &f2)
    check(c == "{\"done\":true}" && u2.input == 900 && u2.cached == 800 && f2 == nil, "codex exec --json message + usage")
    _ = CLIModel.codexEvent(["type": "turn.failed", "error": ["message": "auth required"]], &u2, &t2, &f2)
    check(f2 == "auth required", "codex failure surfaces")
}

// "Screen unchanged" must notice small changes, e.g. two new digits on a calculator.
do {
    func image(dot: Bool) -> CGImage {
        let ctx = CGContext(data: nil, width: 1024, height: 576, bitsPerComponent: 8, bytesPerRow: 0, space: CGColorSpaceCreateDeviceRGB(),
                            bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue)!
        ctx.setFillColor(CGColor(gray: 0.2, alpha: 1)); ctx.fill(CGRect(x: 0, y: 0, width: 1024, height: 576))
        if dot { ctx.setFillColor(CGColor(gray: 1, alpha: 1)); ctx.fill(CGRect(x: 500, y: 300, width: 6, height: 9)) }
        return ctx.makeImage()!
    }
    check(Screen.contentHash(image(dot: false)) == Screen.contentHash(image(dot: false)), "same screen, same hash")
    check(Screen.contentHash(image(dot: false)) != Screen.contentHash(image(dot: true)), "a 6x9 px change is detected")
}


// Model replies are read whole and every action is checked before any runs.
do {
    let r0 = Agent.review("", width: 1024, height: 576)
    check(r0.problem != nil && !r0.invalid, "empty reply is rejected")
    let cut = Agent.review(#"{"status":"Open","actions":[{"click":[10,2"#, width: 1024, height: 576)
    check(cut.problem?.contains("cut off") == true && cut.actions.isEmpty, "a cut-off reply runs nothing")
    check(Agent.review("Sure, I'll open Safari.", width: 1024, height: 576).prose, "plain text is flagged as prose")
    let bad = Agent.review(#"{"actions":[{"open":"Notes"},{"click":"abc"}],"done":false}"#, width: 1024, height: 576)
    check(bad.invalid && bad.problem?.contains("click needs 2 numbers") == true, "invalid click args are named")
    let off = Agent.review(#"{"actions":[{"click":[1500,900]}]}"#, width: 1024, height: 576)
    check(off.invalid && off.problem?.contains("outside the 1024x576") == true, "off-screenshot coordinates are rejected")
    let ok = Agent.review(#"{"actions":[{"click":{"x":10,"y":20}},{"click":["5","6"]},{"press":"Return"},{"type":"hi","key":"return"},{"wait":"1"}],"done":false}"#, width: 1024, height: 576)
    check(ok.problem == nil && ok.actions.count == 6, "coordinate objects, numeric strings, aliases and combined actions are accepted (\(ok.actions.count))")
    check(ok.actions[3]["type"] as? String == "hi" && ok.actions[4]["key"] as? String == "return", "combined type+key runs type first")
    check(Agent.review(#"{"actions":[{"key":"cmd+banana"}]}"#, width: 1024, height: 576).problem?.contains("unknown key") == true, "unknown key names are rejected")
    check(Agent.review(#"{"actions":[{"fly":[1,2]}]}"#, width: 1024, height: 576).problem?.contains("unknown action") == true, "unknown actions are rejected")
    check(InputDriver.parseCombo("cmd++")?.0 == 24 && InputDriver.parseCombo("page down")?.0 == 121 && InputDriver.parseCombo("arrowdown")?.0 == 125, "key aliases")
}

// Agent loop replays: scripted model replies through the real loop (real screenshots, input in dry-run mode).
final class Script: @unchecked Sendable {
    let replies: [String]; var prompts: [String] = []; let lock = NSLock()
    init(_ r: [String]) { replies = r }
    func next(_ m: [ChatMessage]) -> String { lock.withLock { prompts.append(m.last?.text ?? ""); return prompts.count <= replies.count ? replies[prompts.count - 1] : #"{"done":true}"# } }
}
func replay(_ replies: [String]) async -> (events: [String], prompts: [String]) {
    var s = Settings(); s.dryRun = true; s.useMemory = false
    let agent = Agent(settings: s)
    let script = Script(replies), log = Script([])
    agent.scriptedModel = { script.next($0) }
    agent.onEvent = { e in log.lock.withLock { log.prompts.append("\(e)") } }
    agent.send("do the thing")
    for _ in 0..<400 where agent.isRunning || log.lock.withLock({ log.prompts.isEmpty }) { try? await Task.sleep(nanoseconds: 50_000_000) }
    return (log.lock.withLock { log.prompts }, script.lock.withLock { script.prompts })
}
if CommandLine.arguments.contains("--no-screen") { print("skipping agent replays (--no-screen)") } else {
    let step = #"{"status":"Do it","seen":"start","actions":[{"click":[10,10]}],"note":"clicked","done":false}"#
    let done = #"{"status":"Do it","seen":"all done","say":"Finished.","actions":[],"done":true}"#
    var r = await replay(["", #"{"status":"Do it","actions":[{"click":[1"#, step, done])
    check(r.events.contains { $0.hasPrefix("done(") } && !r.events.contains { $0.hasPrefix("error(") }, "recovers from an empty and a cut-off reply")
    check(r.prompts.count == 4 && r.prompts[1].contains("was not used") && r.prompts[2].contains("cut off"), "the reason is fed back to the model")
    r = await replay([#"{"actions":[{"click":"here"}]}"#, step, done])
    check(r.events.contains { $0.hasPrefix("done(") } && r.prompts[1].contains("click needs 2 numbers"), "invalid action: error fed back, retried once, then finishes")
    r = await replay([#"{"actions":[{"click":"here"}]}"#, #"{"actions":[{"click":[99999,1]}]}"#, done])
    check(r.events.contains { $0.contains("error(\"Stopped: the model kept sending actions") } && r.prompts.count == 2, "a second invalid reply stops with a clear message")
    r = await replay(["I opened it for you.", "It is open now."])
    check(r.events.contains { $0.contains("done(\"It is open now.") } && r.prompts.count == 2, "plain text twice is taken as the answer")
    r = await replay([#"{"say":"Which account should I use?","actions":[],"done":false}"#])
    check(r.prompts.count == 1 && !r.events.contains { $0.hasPrefix("error(") }, "a question waits for the user instead of looping")
    r = await replay([step, #"{"seen":"x","actions":[],"done":false}"#, #"{"actions":[],"done":false}"#, #"{"actions":[],"done":false}"#])
    check(r.prompts[2].contains("You sent no actions") && r.events.contains { $0.contains("stopped making progress") }, "a stalled model is nudged, then stopped with a reason")
    r = await replay([step, step, step, #"{"say":"Done.","actions":[],"done":true}"#, done])
    check(r.prompts.count == 5 && r.prompts[4].contains("You said the task is done"), "a long task re-checks once before ending (\(r.prompts.count): \(r.prompts.last ?? ""))")
    r = await replay([#"{"plan":"open app; type; save","actions":[{"move":[5,5]}],"done":false}"#, done])
    check(r.prompts[1].contains("Your plan: open app; type; save"), "the plan is shown back every step")
}

print("\(passed) passed, \(failures) failed")
exit(failures == 0 ? 0 : 1)
