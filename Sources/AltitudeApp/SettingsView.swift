import AltitudeCore
import Carbon.HIToolbox
import SwiftUI

struct SettingsView: View {
    @AppStorage("settingsTab") private var tab = "general"
    var body: some View {
        TabView(selection: $tab) {
            GeneralSettings().tabItem { Label("General", systemImage: "gearshape") }.tag("general")
            ModelsSettings().tabItem { Label("Models", systemImage: "cpu") }.tag("models")
            VoiceSettings().tabItem { Label("Voice", systemImage: "waveform") }.tag("voice")
        }
        .frame(width: 560, height: 600)
        .tint(Palette.accent)
    }
}

struct GeneralSettings: View {
    @EnvironmentObject var model: AppModel
    @State private var editing = false
    var body: some View {
        Form {
            Section("Altitude") {
                LabeledContent("Open Altitude") { ShortcutRecorder() }
                LabeledContent("Custom instructions") {
                    Button("Edit…") { editing = true }
                }
                Picker("Model speed", selection: $model.settings.modelSpeed) {
                    Text("Default").tag(ModelSpeed.default); Text("Fastest").tag(ModelSpeed.fastest)
                }
                Text("Applies next time you stop Altitude. Fastest uses the fast provider and shorter replies.").font(.caption).foregroundStyle(.secondary)
                Picker("Mouse speed", selection: $model.settings.actionSpeed) {
                    Text("Deliberate").tag(ActionSpeed.deliberate); Text("Balanced").tag(ActionSpeed.balanced); Text("Fast").tag(ActionSpeed.fast)
                }
                Picker("Drawings on screen", selection: $model.settings.drawings) {
                    Text("Only when helpful").tag(DrawMode.helpful); Text("Off").tag(DrawMode.off)
                }
                Text("Arrows, circles, labels and checklists, for “where is…” and “show me how” requests.").font(.caption).foregroundStyle(.secondary)
                Toggle("Listen when Altitude opens (click it to type instead)", isOn: $model.settings.autoListen)
                Toggle("Keep focus in Altitude (type while it controls your apps)", isOn: $model.settings.keepFocus)
            }
            Section {
                Toggle("Remember preferences you mention", isOn: $model.settings.useMemory)
                if model.settings.memory.isEmpty {
                    Text("Nothing yet. When you say something like “use Apple Mail for email”, Altitude keeps it here.")
                        .font(.caption).foregroundStyle(.secondary)
                }
                ForEach(Array(model.settings.memory.enumerated()), id: \.offset) { i, m in
                    HStack {
                        Text(m).textSelection(.enabled)
                        Spacer()
                        Button { model.settings.memory.remove(at: i) } label: { Image(systemName: "xmark") }
                            .buttonStyle(.borderless).foregroundStyle(.secondary).help("Forget this").accessibilityLabel("Forget \(m)")
                    }
                }
                if !model.settings.memory.isEmpty {
                    Button("Forget all", role: .destructive) { model.resetMemory() }
                }
            } header: { Text("Remembered preferences") }
        }
        .formStyle(.grouped)
        .sheet(isPresented: $editing) { InstructionsEditor(text: $model.settings.customInstructions, done: { editing = false }) }
    }
}

struct InstructionsEditor: View {
    @Binding var text: String
    let done: () -> Void
    @State private var draft = ""
    var body: some View {
        VStack(alignment: .leading, spacing: 12) {
            Text("Custom instructions").font(.headline)
            Text("Tell Altitude how you like to work, e.g. “Use Apple Mail for email.”").font(.caption).foregroundStyle(.secondary)
            TextEditor(text: $draft).font(.body).frame(height: 160).scrollContentBackground(.hidden)
                .padding(6).background(RoundedRectangle(cornerRadius: 8).fill(Color.primary.opacity(0.05)))
            HStack { Spacer(); Button("Cancel", action: done); Button("Save") { text = draft; done() }.buttonStyle(.borderedProminent) }
        }
        .padding(20).frame(width: 440)
        .onAppear { draft = text }
    }
}

struct ModelsSettings: View {
    @EnvironmentObject var model: AppModel
    @State private var key = ""
    @State private var available: [String] = []
    @State private var test = ""

    var index: Int { model.settings.providers.firstIndex { $0.id == model.settings.activeProvider } ?? 0 }

    var body: some View {
        Form {
            Section("Planner model") {
                Picker("Provider", selection: $model.settings.activeProvider) {
                    ForEach(model.settings.providers) { p in Text(p.name).tag(p.id) }
                }
                .onChange(of: model.settings.activeProvider) { _, _ in key = ""; available = []; test = ""; model.rebuildAgent() }
                if [.claudeCode, .codex].contains(model.settings.active.kind) {
                    let kind = model.settings.active.kind
                    TextField("Model", text: $model.settings.providers[index].model, prompt: Text(kind == .claudeCode ? "haiku, sonnet or opus" : "default"))
                    if let bin = CLIModel.binary(kind) {
                        Text("Uses your signed-in \(kind == .claudeCode ? "Claude" : "ChatGPT") plan through \((bin as NSString).abbreviatingWithTildeInPath). No API key needed; its tools are turned off.")
                            .font(.caption).foregroundStyle(.secondary)
                    } else {
                        Text(CLIModel.installHint(kind)).font(.caption).foregroundStyle(.orange).textSelection(.enabled)
                    }
                    HStack { Button("Test") { Task { await runTest() } }; Text(test).font(.caption).foregroundStyle(.secondary).lineLimit(2) }
                } else {
                    TextField("Model", text: $model.settings.providers[index].model)
                    if !available.isEmpty {
                        Picker("Available", selection: $model.settings.providers[index].model) { ForEach(available, id: \.self) { Text($0).tag($0) } }
                    }
                    TextField("Base URL", text: $model.settings.providers[index].baseURL)
                    SecureField(model.settings.providers[index].apiKey == nil ? "API key (stored in Keychain)" : "API key ••••••• (stored)", text: $key)
                        .onSubmit { Keychain.set(model.settings.activeProvider, key); key = "" }
                    Toggle("Send screenshots (vision model)", isOn: $model.settings.providers[index].vision)
                    HStack {
                        Button("Save key") { Keychain.set(model.settings.activeProvider, key); key = "" }.disabled(key.isEmpty)
                        Button("List models") { Task { available = (try? await ChatClient(model.settings.active).listModels()) ?? []; test = available.isEmpty ? "No models listed" : "" } }
                        Button("Test") { Task { await runTest() } }
                        Text(test).font(.caption).foregroundStyle(.secondary).lineLimit(2)
                    }
                }
            }
            Section("Fastest mode") {
                Picker("Fast provider", selection: Binding(get: { model.settings.fastProvider ?? "" }, set: { model.settings.fastProvider = $0.isEmpty ? nil : $0 })) {
                    Text("Same as planner").tag("")
                    ForEach(model.settings.providers) { p in Text(p.name).tag(p.id) }
                }
            }
            Section("Token budget") {
                Stepper("Screenshot width: \(model.settings.screenshotWidth) px", value: $model.settings.screenshotWidth, in: 512...1600, step: 128)
                Stepper("Recent steps kept verbatim: \(model.settings.historyTurns)", value: $model.settings.historyTurns, in: 1...12)
                Stepper("Context budget: \(model.settings.contextBudgetTokens) tokens", value: $model.settings.contextBudgetTokens, in: 2000...32000, step: 1000)
            }
        }
        .formStyle(.grouped)
    }

    func runTest() async {
        test = "Testing…"
        var c = ChatClient(model.settings.active); c.maxTokens = 16
        do {
            let (text, u) = try await c.stream([ChatMessage(.system, "Reply with one word."), ChatMessage(.user, "Say ready.")]) { _ in }
            test = "“\(text.prefix(20))” · first token \(Int((u.firstTokenSeconds ?? 0) * 1000)) ms"
        } catch { test = error.localizedDescription }
    }
}

struct VoiceSettings: View {
    @EnvironmentObject var model: AppModel
    private var recommended: WhisperModel { WhisperModel.recommended(language: model.settings.sttLanguage) }

    var body: some View {
        Form {
            Section {
                Picker("Language", selection: $model.settings.sttLanguage) {
                    ForEach(WhisperModel.languages, id: \.code) { l in Text(l.name).tag(l.code) }
                }
                .onChange(of: model.settings.sttLanguage) { _, _ in
                    // A model picked by hand that can't hear the new language goes back to Recommended.
                    if let m = WhisperModel.all.first(where: { $0.id == model.settings.sttModel }), !m.supports(model.settings.sttLanguage) { model.settings.sttModel = "" }
                    if !recommended.installed && model.settings.sttModel.isEmpty { model.download(recommended) }
                }
                ForEach(WhisperModel.all) { m in SpeechModelRow(m: m, recommended: m == recommended) }
                let use = WhisperModel.resolve(model.settings.sttModel, language: model.settings.sttLanguage)
                let chosen = WhisperModel.all.first { $0.id == model.settings.sttModel } ?? recommended
                if use != chosen {
                    Text("Using \(use.name) until \(chosen.name) is downloaded.").font(.caption).foregroundStyle(.secondary)
                }
                if !chosen.supports(model.settings.sttLanguage) {
                    Text("\(chosen.name) hears English only. Pick a multilingual model.").font(.caption).foregroundStyle(.orange)
                }
            } header: {
                Text("Speech recognition (Whisper, runs on this Mac)")
            } footer: {
                Text("Recommended for this Mac (\(WhisperModel.chip), \(WhisperModel.ramGB) GB). What you say appears under Altitude as you talk.")
                    .font(.caption).foregroundStyle(.secondary)
            }
            Section("Spoken replies (Kokoro, runs on this Mac)") {
                Toggle("Speak replies aloud", isOn: $model.settings.speakReplies)
                    .onChange(of: model.settings.speakReplies) { _, on in if on && !Kokoro.installed { model.downloadVoice() } }
                if let p = model.downloads["kokoro"] {
                    ProgressView(value: p) { Text("Downloading the voice… \(Int(p * 100))%").font(.caption) }
                } else if Kokoro.installed {
                    let voices = Kokoro.englishVoices()
                    Picker("Voice", selection: Binding(get: { Kokoro.voice(model.settings.ttsVoice) }, set: { model.settings.ttsVoice = $0 })) {
                        ForEach(voices, id: \.id) { v in Text(v.name).tag(v.id) }
                    }
                    if voices.count < 10 {
                        Button("Get all 28 voices (130 MB)") { model.downloadVoice() }
                    }
                    Slider(value: $model.settings.ttsSpeed, in: 0.8...1.6) { Text("Speed") }
                    Button("Preview") { model.speaker.say("Hi, I'm Altitude. I found three flights under four hundred dollars.") }
                } else {
                    Button("Download voice (130 MB)") { model.downloadVoice() }
                    Text("Replies are shown on screen until the voice is downloaded. Nothing you hear is sent anywhere.")
                        .font(.caption).foregroundStyle(.secondary)
                }
            }
            Section {
                if let p = model.downloads["supertonic"] {
                    ProgressView(value: p) { Text("Downloading the Korean voice… \(Int(p * 100))%").font(.caption) }
                } else if Supertonic.installed {
                    Picker("Korean voice", selection: Binding(get: { Supertonic.voice(model.settings.koreanVoice) }, set: { model.settings.koreanVoice = $0 })) {
                        ForEach(Supertonic.voices, id: \.id) { v in Text(v.name).tag(v.id) }
                    }
                    Button("Preview") { model.speaker.say("안녕하세요, 알티튜드입니다. 사백 달러 이하 항공편을 세 개 찾았어요.") }
                } else {
                    Button("Download Korean voice (\(Supertonic.megabytes) MB)") { model.downloadKoreanVoice() }
                }
            } header: {
                Text("Korean replies (Supertonic 3, runs on this Mac)")
            } footer: {
                Text("Replies with Korean text are read by Supertonic 3; other replies by the voice above. Speed uses the slider above.")
                    .font(.caption).foregroundStyle(.secondary)
            }
            VoiceIDSection()
            if !model.downloadError.isEmpty {
                Text(model.downloadError).font(.caption).foregroundStyle(.red).textSelection(.enabled)
            }
        }
        .formStyle(.grouped)
    }
}

/// "Only my voice": download the model, enroll by reading a few sentences, then turns in other voices are ignored.
struct VoiceIDSection: View {
    @EnvironmentObject var model: AppModel
    @State private var enrolling = false
    @State private var testing = false
    @State private var testResult = ""

    var body: some View {
        Section {
            if let p = model.downloads["voiceid"] {
                ProgressView(value: p) { Text("Downloading the voice ID model… \(Int(p * 100))%").font(.caption) }
            } else if !VoiceID.installed {
                Button("Download voice ID model (\(VoiceID.megabytes) MB)") { model.downloadVoiceID() }
            } else {
                Toggle("Only respond to my voice", isOn: $model.settings.voiceLock).disabled(model.voiceProfile == nil)
                if let p = model.voiceProfile {
                    LabeledContent("My voice", value: "Registered (\(p.samples.count) clips)")
                    VStack(alignment: .leading) {
                        Slider(value: $model.settings.voiceLockThreshold, in: 0.3...0.75) { Text("Strictness") }
                        Text(String(format: "%.2f. Raise it if other voices get through; lower it if yours is ignored.", model.settings.voiceLockThreshold))
                            .font(.caption).foregroundStyle(.secondary)
                    }
                    HStack {
                        Button(testing ? "Speak now…" : "Test (3 s)") { test() }.disabled(testing)
                        Button("Register again") { enrolling = true }
                        Button("Delete", role: .destructive) { model.deleteVoiceProfile(); testResult = "" }
                    }
                    if !testResult.isEmpty { Text(testResult).font(.caption).foregroundStyle(.secondary) }
                } else {
                    Button("Register my voice") { enrolling = true }
                }
            }
        } header: {
            Text("Only my voice (runs on this Mac)")
        } footer: {
            Text("Other people and the TV are ignored. Only a voice fingerprint is saved, never a recording. A filter, not a security lock: a recording of you can still get through.")
                .font(.caption).foregroundStyle(.secondary)
        }
        .sheet(isPresented: $enrolling) { EnrollVoiceView(done: { enrolling = false }) }
    }

    private func test() {
        testing = true; testResult = ""
        let r = Recorder()
        do {
            try r.record(seconds: 3) { clip in
                Task { @MainActor in
                    testing = false
                    guard let s = model.voiceScore(clip) else { testResult = "Couldn't test."; return }
                    let ok = s >= model.settings.voiceLockThreshold
                    testResult = String(format: "Score %.2f: %@", s, ok ? "accepted as you" : "would be ignored")
                }
            }
        } catch { testing = false; testResult = error.localizedDescription }
    }
}

/// Reads a few sentences aloud, 5 s each, to make the voice fingerprint.
struct EnrollVoiceView: View {
    @EnvironmentObject var model: AppModel
    let done: () -> Void
    @State private var clips: [[Float]] = []
    @State private var recording = false
    @State private var level: Float = 0
    @State private var error = ""

    private var lines: [String] {
        model.settings.sttLanguage == "ko"
            ? ["사파리를 열고 오늘 날씨를 검색해 줘.", "메모에서 첫 줄을 굵게 만들고 저장해 줘.", "메일함에서 어제 온 영수증을 찾아 줘.", "화면 밝기를 조금 낮추고 음악을 틀어 줘."]
            : ["Open Safari and search for today's weather.", "In Notes, make the first line bold and save it.",
               "Find yesterday's receipt in my inbox.", "Turn the screen brightness down a little and play some music."]
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 14) {
            Text("Register my voice").font(.headline)
            Text("Read each sentence in your normal voice, at your usual distance from the Mac (\(min(clips.count + 1, lines.count)) of \(lines.count)).")
                .font(.callout).foregroundStyle(.secondary)
            if clips.count < lines.count {
                Text("“\(lines[clips.count])”").font(.title3).padding(.vertical, 6)
                ProgressView(value: Double(level)).opacity(recording ? 1 : 0.2)
                Button(recording ? "Listening… (5 s)" : "Record") { record() }.disabled(recording).keyboardShortcut(.defaultAction)
            } else {
                Text("Done. Your voice is registered.").font(.title3)
            }
            if !error.isEmpty { Text(error).font(.caption).foregroundStyle(.red) }
            HStack { Spacer(); Button(clips.count < lines.count ? "Cancel" : "Close") { done() } }
        }
        .padding(20).frame(width: 440)
    }

    private func record() {
        recording = true; error = ""
        let r = Recorder()
        r.onLevel = { v in Task { @MainActor in level = v } }
        do {
            try r.record(seconds: 5) { clip in
                Task { @MainActor in
                    recording = false; level = 0
                    do {
                        clips.append(try model.fingerprint(clip))   // a clip with too little speech is read again
                        if clips.count == lines.count { try model.enroll(clips) }
                    } catch let e { error = e.localizedDescription }
                }
            }
        } catch let e { recording = false; error = e.localizedDescription }
    }
}

/// One speech model: pick it, download it (with progress), see which one is recommended for this Mac.
struct SpeechModelRow: View {
    @EnvironmentObject var model: AppModel
    let m: WhisperModel
    let recommended: Bool

    var selected: Bool { model.settings.sttModel == m.id || (model.settings.sttModel.isEmpty && recommended) }

    var body: some View {
        HStack(spacing: 10) {
            Image(systemName: selected ? "checkmark.circle.fill" : "circle")
                .foregroundStyle(selected ? Palette.accent : Palette.muted)
            VStack(alignment: .leading, spacing: 2) {
                HStack(spacing: 6) {
                    Text(m.name)
                    if recommended {
                        Text("Recommended").font(.system(size: 10, weight: .medium)).foregroundStyle(Palette.accent)
                            .padding(.horizontal, 6).padding(.vertical, 1)
                            .background(Capsule().strokeBorder(Palette.accent.opacity(0.5)))
                    }
                }
                Text("\(m.megabytes) MB · \(m.note)").font(.caption).foregroundStyle(.secondary)
            }
            Spacer()
            if let p = model.downloads[m.id] {
                ProgressView(value: p).frame(width: 80)
                Text("\(Int(p * 100))%").font(.caption.monospacedDigit()).foregroundStyle(.secondary).frame(width: 34, alignment: .trailing)
            } else if !m.installed {
                Button("Download") { model.download(m) }.controlSize(.small)
            }
        }
        .contentShape(Rectangle())
        .onTapGesture {
            model.settings.sttModel = recommended ? "" : m.id
            if !m.installed { model.download(m) }
        }
        .accessibilityElement(children: .combine)
        .accessibilityAddTraits(selected ? [.isButton, .isSelected] : .isButton)
    }
}

/// Click, then press a key combination with at least one of ⌃ ⌥ ⌘. Esc cancels.
struct ShortcutRecorder: View {
    @EnvironmentObject var model: AppModel
    @State private var recording = false
    @State private var monitor: Any?
    @State private var error = ""

    var body: some View {
        HStack(spacing: 8) {
            if !error.isEmpty { Text(error).font(.caption).foregroundStyle(.red) }
            Button(recording ? "Press shortcut…" : HotKey.describe(model.settings.hotkey)) { recording ? stop() : start() }
                .font(.system(.body, design: .rounded))
                .accessibilityLabel("Change shortcut")
        }
        .onDisappear(perform: stop)
    }

    func start() {
        error = ""; recording = true
        monitor = NSEvent.addLocalMonitorForEvents(matching: .keyDown) { e in
            if e.keyCode == 53 { stop(); return nil }
            let mods = HotKey.carbonModifiers(e.modifierFlags)
            guard mods & UInt32(controlKey | optionKey | cmdKey) != 0 else { error = "Add ⌃, ⌥ or ⌘"; return nil }
            let old = model.settings.hotkey
            model.settings.hotkey = Hotkey(keyCode: UInt32(e.keyCode), modifiers: mods)
            if !model.registerHotKey() { error = "Taken by another app"; model.settings.hotkey = old; model.registerHotKey() }
            stop(); return nil
        }
    }

    func stop() {
        if let monitor { NSEvent.removeMonitor(monitor) }
        monitor = nil; recording = false
    }
}
