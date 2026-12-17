import Foundation
import Security

public enum Paths {
    public static let support: URL = {
        let url = FileManager.default.urls(for: .applicationSupportDirectory, in: .userDomainMask)[0]
            .appendingPathComponent("Altitude", isDirectory: true)
        try? FileManager.default.createDirectory(at: url, withIntermediateDirectories: true)
        return url
    }()
    public static var models: URL { support.appendingPathComponent("models", isDirectory: true) }
    public static var config: URL { support.appendingPathComponent("config.json") }
    public static var cache: URL {
        let url = support.appendingPathComponent("cache", isDirectory: true)
        try? FileManager.default.createDirectory(at: url, withIntermediateDirectories: true)
        return url
    }
}

public enum ProviderKind: String, Codable, CaseIterable, Sendable {
    case openai     // any OpenAI-compatible endpoint: OpenAI, OpenRouter, Groq, Ollama, LM Studio, llama.cpp, MLX, vLLM
    case anthropic
    case gemini
    case claudeCode   // the `claude` CLI (Claude Code): uses your Claude login, no API key
    case codex        // the `codex` CLI (OpenAI Codex): uses your ChatGPT login, no API key
}

public struct ProviderConfig: Codable, Hashable, Identifiable, Sendable {
    public var id: String
    public var name: String
    public var kind: ProviderKind
    public var baseURL: String
    public var model: String
    /// Env var to read the key from; the Keychain entry (account = id) wins when present.
    public var apiKeyEnv: String?
    public var vision: Bool = true

    public init(id: String, name: String, kind: ProviderKind, baseURL: String, model: String, apiKeyEnv: String? = nil, vision: Bool = true) {
        self.id = id; self.name = name; self.kind = kind; self.baseURL = baseURL; self.model = model
        self.apiKeyEnv = apiKeyEnv; self.vision = vision
    }

    public var apiKey: String? {
        if let k = Keychain.get(id), !k.isEmpty { return k }
        if let env = apiKeyEnv, let k = ProcessInfo.processInfo.environment[env], !k.isEmpty { return k }
        return nil
    }

    public static let presets: [ProviderConfig] = [
        .init(id: "claude-code", name: "Claude Code CLI", kind: .claudeCode, baseURL: "", model: "haiku"),
        .init(id: "codex", name: "Codex CLI", kind: .codex, baseURL: "", model: ""),
        .init(id: "ollama", name: "Ollama (local)", kind: .openai, baseURL: "http://localhost:11434/v1", model: "qwen3.5:0.8b"),
        .init(id: "lmstudio", name: "LM Studio (local)", kind: .openai, baseURL: "http://localhost:1234/v1", model: "local-model"),
        .init(id: "llamacpp", name: "llama.cpp server (local)", kind: .openai, baseURL: "http://localhost:8080/v1", model: "local"),
        .init(id: "mlx", name: "MLX mlx_lm.server (local)", kind: .openai, baseURL: "http://localhost:8081/v1", model: "default"),
        .init(id: "openai", name: "OpenAI", kind: .openai, baseURL: "https://api.openai.com/v1", model: "gpt-5.4-mini", apiKeyEnv: "OPENAI_API_KEY"),
        .init(id: "anthropic", name: "Anthropic", kind: .anthropic, baseURL: "https://api.anthropic.com/v1", model: "claude-haiku-5-5", apiKeyEnv: "ANTHROPIC_API_KEY"),
        .init(id: "gemini", name: "Google Gemini", kind: .gemini, baseURL: "https://generativelanguage.googleapis.com/v1beta", model: "gemini-3-flash", apiKeyEnv: "GEMINI_API_KEY"),
        .init(id: "openrouter", name: "OpenRouter", kind: .openai, baseURL: "https://openrouter.ai/api/v1", model: "openrouter/auto", apiKeyEnv: "OPENROUTER_API_KEY"),
        .init(id: "groq", name: "Groq", kind: .openai, baseURL: "https://api.groq.com/openai/v1", model: "llama-4-scout", apiKeyEnv: "GROQ_API_KEY"),
    ]
}

public enum ActionSpeed: String, Codable, CaseIterable, Sendable {
    case deliberate, balanced, fast
    /// Seconds the visible cursor takes to glide to a target.
    public var glide: Double { switch self { case .deliberate: 0.45; case .balanced: 0.18; case .fast: 0.04 } }
    /// Delay between typed characters.
    public var keyDelay: Double { switch self { case .deliberate: 0.03; case .balanced: 0.008; case .fast: 0 } }
}

public enum ModelSpeed: String, Codable, CaseIterable, Sendable { case `default`, fastest }

/// When the agent may draw labels, arrows, circles and checklists over your screen.
public enum DrawMode: String, Codable, CaseIterable, Sendable { case helpful, off }

public struct Hotkey: Codable, Hashable, Sendable {
    public var keyCode: UInt32 = 49        // space
    public var modifiers: UInt32 = 0x0800  // Carbon optionKey: ⌥Space
    public init(keyCode: UInt32 = 49, modifiers: UInt32 = 0x0800) { self.keyCode = keyCode; self.modifiers = modifiers }
}

public struct Settings: Codable, Sendable {
    public var providers: [ProviderConfig] = ProviderConfig.presets
    public var activeProvider: String = "claude-code"
    /// Optional cheaper/faster provider used when model speed = fastest.
    public var fastProvider: String? = nil
    public var customInstructions: String = ""
    public var actionSpeed: ActionSpeed = .balanced
    public var modelSpeed: ModelSpeed = .default
    public var keepFocus: Bool = true
    public var autoListen: Bool = true   // the overlay starts listening when you open it; clicking it switches to typing
    public var hotkey = Hotkey()
    public var memory: [String] = []
    public var useMemory: Bool = true
    // Voice
    public var sttModel: String = ""      // "" = Recommended for this Mac (WhisperModel.recommended)
    public var sttLanguage: String = "en" // Whisper language code ("ko", ...) or "auto"; see WhisperModel.languages
    public var speakReplies: Bool = true  // Kokoro reads replies aloud; downloaded on first use
    public var ttsVoice: Int32 = 3        // Heart; see Kokoro.englishVoices
    public var ttsSpeed: Float = 1.15
    public var voiceLock: Bool = false          // only act on the enrolled voice (VoiceProfile)
    public var voiceLockThreshold: Float = 0.6  // VoiceID score needed; lower accepts more
    public var koreanVoice: Int32 = 0       // Supertonic voice for Korean replies; see Supertonic.voices
    public var drawings: DrawMode = .helpful
    // Agent / token budget
    public var maxSteps: Int = 200        // a usage check-in after this many steps; long tasks then continue on OK
    public var screenshotWidth: Int = 1024
    public var historyTurns: Int = 4
    public var contextBudgetTokens: Int = 6000
    public var dryRun: Bool = false

    public init() {}

    public var active: ProviderConfig {
        let id = (modelSpeed == .fastest ? fastProvider : nil) ?? activeProvider
        return providers.first { $0.id == id } ?? providers[0]
    }

    public static func load() -> Settings {
        guard let data = try? Data(contentsOf: Paths.config) else { return Settings() }
        do { return try JSONDecoder().decode(Settings.self, from: data) } catch {
            FileHandle.standardError.write("altitude: config.json unreadable (\(error)); using defaults\n".data(using: .utf8)!)
            return Settings()
        }
    }

    public func save() {
        let enc = JSONEncoder(); enc.outputFormatting = [.prettyPrinted, .sortedKeys]
        guard let data = try? enc.encode(self) else { return }
        try? data.write(to: Paths.config, options: .atomic)
    }
}

// Missing keys decode to defaults so old config files keep working.
extension Settings {
    public init(from decoder: Decoder) throws {
        self.init()
        let c = try decoder.container(keyedBy: AnyKey.self)
        func v<T: Decodable>(_ k: String, _ cur: T) -> T { (try? c.decodeIfPresent(T.self, forKey: AnyKey(k))) ?? nil ?? cur }
        providers = v("providers", providers); activeProvider = v("activeProvider", activeProvider)
        fastProvider = v("fastProvider", fastProvider); customInstructions = v("customInstructions", customInstructions)
        actionSpeed = v("actionSpeed", actionSpeed); modelSpeed = v("modelSpeed", modelSpeed)
        keepFocus = v("keepFocus", keepFocus); autoListen = v("autoListen", autoListen); hotkey = v("hotkey", hotkey); if hotkey == Hotkey(modifiers: 0x1000) { hotkey = Hotkey() }   // ⌃Space was the default before 1.0
        memory = v("memory", memory)
        useMemory = v("useMemory", useMemory); sttModel = v("sttModel", sttModel)
        sttLanguage = v("sttLanguage", sttLanguage)
        if sttModel == "ggml-base.en-q5_1.bin" { sttModel = "" }   // the pre-1.1 default: now the Mac's recommended model
        // `speakReplies` replaces `ttsEnabled` (off by default before 1.1), so spoken replies start on for everyone.
        speakReplies = v("speakReplies", speakReplies); ttsVoice = v("ttsVoice", ttsVoice); ttsSpeed = v("ttsSpeed", ttsSpeed)
        koreanVoice = v("koreanVoice", koreanVoice)
        voiceLock = v("voiceLock", voiceLock); voiceLockThreshold = v("voiceLockThreshold", voiceLockThreshold)
        drawings = v("drawings", drawings)
        maxSteps = v("maxSteps", maxSteps); if maxSteps == 40 { maxSteps = 200 }
        screenshotWidth = v("screenshotWidth", screenshotWidth)
        historyTurns = v("historyTurns", historyTurns); contextBudgetTokens = v("contextBudgetTokens", contextBudgetTokens)
        dryRun = v("dryRun", dryRun)
        // Migrate old files: drop removed providers, add new presets, keep the user's edits to existing ones.
        let saved = providers.filter { $0.id != "dexter" }
        providers = ProviderConfig.presets.map { preset in saved.first { $0.id == preset.id } ?? preset }
            + saved.filter { p in !ProviderConfig.presets.contains { $0.id == p.id } }
        if !providers.contains(where: { $0.id == activeProvider }) { activeProvider = "claude-code" }
        if let f = fastProvider, !providers.contains(where: { $0.id == f }) { fastProvider = nil }
    }
}

struct AnyKey: CodingKey {
    var stringValue: String; var intValue: Int? { nil }
    init(_ s: String) { stringValue = s }
    init?(stringValue: String) { self.stringValue = stringValue }
    init?(intValue: Int) { nil }
}

/// API keys live in the login Keychain, never in config.json.
public enum Keychain {
    static let service = "dev.altitude.apikeys"
    public static func get(_ account: String) -> String? {
        let q: [String: Any] = [kSecClass as String: kSecClassGenericPassword, kSecAttrService as String: service,
                                kSecAttrAccount as String: account, kSecReturnData as String: true]
        var out: AnyObject?
        guard SecItemCopyMatching(q as CFDictionary, &out) == errSecSuccess, let d = out as? Data else { return nil }
        return String(data: d, encoding: .utf8)
    }
    public static func set(_ account: String, _ value: String) {
        let q: [String: Any] = [kSecClass as String: kSecClassGenericPassword, kSecAttrService as String: service,
                                kSecAttrAccount as String: account]
        SecItemDelete(q as CFDictionary)
        guard !value.isEmpty else { return }
        var add = q; add[kSecValueData as String] = Data(value.utf8)
        SecItemAdd(add as CFDictionary, nil)
    }
}
