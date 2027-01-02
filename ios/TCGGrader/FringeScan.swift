import AVFoundation
import CoreMotion
import SwiftUI
import UIKit

/// 條紋掃描（實驗）：手機螢幕朝下、平行拿在卡片上方約一個手掌高，螢幕顯示會捲動的亮暗條紋，前鏡頭錄卡片上條紋的倒影。
/// 一次一面，存進同一份草稿的 front_fringe／back_fringe。螢幕朝下時看不到畫面，所以倒數、開始、每秒、結束都用語音／嗶聲和震動提示。
struct FringeScanView: View {
    @StateObject private var model: FringeModel
    @EnvironmentObject private var draft: Draft
    @Environment(\.dismiss) private var dismiss
    @Environment(\.scenePhase) private var scenePhase

    init(slot: Slot) {
        _model = StateObject(wrappedValue: FringeModel(slot: slot))
    }

    var body: some View {
        ZStack {
            // 倒數、準備、錄影、存檔共用同一塊條紋畫面。不能每個階段各做一塊：SwiftUI 換階段時先做新的再拆舊的，
            // 拆舊的那一塊會把畫條紋的 display link 停掉，整段錄影只剩白底（2026-12-20 審查抓到、模擬器重現過）。
            if model.surfaceShown {
                FringeSurface(renderer: model.renderer).ignoresSafeArea()
                    .onTapGesture(count: 2) { model.cancel() }     // 兩下 = 中止（螢幕朝下時不太會誤觸）
            }
            switch model.stage {
            case .intro:
                intro
            case .countdown(let n):
                Text("\(n)").font(.system(size: 160, weight: .bold)).foregroundStyle(.black)
                    .allowsHitTesting(false)
                VStack {
                    Spacer()
                    Text("手機橫拿、螢幕朝下，手機上端超出卡片左邊約 1 公分，一半在卡片上緣外面").font(.title3.bold()).foregroundStyle(.black)
                        .multilineTextAlignment(.center).padding(32)
                }
                .allowsHitTesting(false)
            case .preparing, .recording, .saving:
                EmptyView()
            case .result:
                result
            case .failed(let why):
                failed(why)
            }
        }
        .dynamicTypeSize(...DynamicTypeSize.xxxLarge)     // 和拍攝畫面一樣：輔助大字會把「開始」「關閉」擠出畫面
        .statusBarHidden(model.surfaceShown)
        .persistentSystemOverlays(model.surfaceShown ? .hidden : .automatic)
        .onChange(of: scenePhase) { _, phase in
            if phase != .active { model.interrupted("app \(phase)") }
        }
        .onDisappear { model.teardown() }
        #if DEBUG
        .task {
            switch UserDefaults.standard.string(forKey: "debugFringeStage") {
            case "result": model.debugResult()
            case "begin": model.begin()
            case "pattern": model.debugPattern(UserDefaults.standard.double(forKey: "debugFringeAt"))
            case "flow": model.fakeCamera = true; model.begin()
            default: break
            }
        }
        #endif
    }

    // MARK: 開始前

    private var intro: some View {
        VStack(alignment: .leading, spacing: 14) {
            HStack {
                Text(model.slot.title).font(.title2.bold())
                Spacer()
                Button("關閉") { dismiss() }
            }
            .padding(.top, 8)
            FringeDiagram().frame(maxWidth: .infinity).frame(height: 250)
            VStack(alignment: .leading, spacing: 10) {
                Label("卡片直放在桌上（\(model.slot == .backFringe ? "背面" : "正面")朝上）。", systemImage: "1.circle.fill")
                Label("倒數時把手機翻過來、**橫著拿**：螢幕朝下、和卡片平行，一個手掌高（10–15 公分）。手機上端（鏡頭那頭）超出卡片**左邊**約 1 公分，手機一半在卡片上緣外面。", systemImage: "2.circle.fill")
                Label("嗶一聲就往下滑，4 秒滑到手機一半在卡片下緣外面；聽到「回來」再滑回上面，聽到結束聲就好。", systemImage: "3.circle.fill")
            }
            .font(.body)
            if let hint = model.focusHint {
                Text(hint).font(.footnote).foregroundStyle(.orange)
            }
            Spacer(minLength: 0)
            Button { model.begin() } label: {
                Text("開始（3 秒倒數）").font(.title3.bold()).frame(maxWidth: .infinity).padding(.vertical, 10)
            }
            .buttonStyle(.borderedProminent)
            Text(BuildStamp.text).font(.system(size: 9)).foregroundStyle(.secondary).frame(maxWidth: .infinity)
        }
        .padding(.horizontal, 20)
        .padding(.bottom, 8)
        .fixedSize(horizontal: false, vertical: true)
        .frame(maxHeight: .infinity, alignment: .top)
    }

    // MARK: 結果

    private var result: some View {
        VStack(alignment: .leading, spacing: 12) {
            Text(model.slot.title).font(.title2.bold()).padding(.top, 8)
            if let r = model.result {
                ForEach(Array(r.lines.enumerated()), id: \.offset) { _, line in
                    Label(line.text, systemImage: line.icon)
                        .foregroundStyle(line.color)
                        .font(line.bold ? .headline : .footnote)
                }
            }
            Spacer(minLength: 0)
            HStack(spacing: 12) {
                Button("重拍") { model.retake() }
                    .buttonStyle(.bordered).frame(maxWidth: .infinity)
                Button("保留") {
                    if model.keep(into: draft) { dismiss() }
                }
                .buttonStyle(.borderedProminent).frame(maxWidth: .infinity)
            }
            .frame(height: 60)
        }
        .padding(.horizontal, 20)
        .padding(.bottom, 8)
    }

    private func failed(_ why: String) -> some View {
        VStack(spacing: 16) {
            Spacer()
            Text(why).multilineTextAlignment(.center)
            Button("重拍") { model.retake() }.buttonStyle(.borderedProminent)
            Button("關閉") { dismiss() }
            Spacer()
        }
        .padding(24)
    }
}

/// 開始前的示意圖（從上往下看）：直放的卡片、橫拿的手機（螢幕朝下）、往下再回來的箭頭。照公釐比例畫（卡片 63 × 88，16 Pro 的手機約 72 × 150）。
/// 前鏡頭看得到的倒影只有螢幕一半大、在鏡頭往手機下端那一側：手機橫拿、上端超出卡片左邊約 1 公分，才蓋得滿卡片的寬。
struct FringeDiagram: View {
    var body: some View {
        Canvas { ctx, size in
            // 公釐座標：卡片左上角 = (0, 0)；x 往右、y 往卡片下緣。範圍 x −14…146、y −62…134。
            let k = min(size.width / 160, size.height / 196)
            let ox = (size.width - 160 * k) / 2 + 14 * k, oy = (size.height - 196 * k) / 2 + 62 * k
            func r(_ x: Double, _ y: Double, _ w: Double, _ h: Double) -> CGRect {
                CGRect(x: ox + x * k, y: oy + y * k, width: w * k, height: h * k)
            }
            func pt(_ x: Double, _ y: Double) -> CGPoint { CGPoint(x: ox + x * k, y: oy + y * k) }
            // 卡片
            ctx.fill(Path(roundedRect: r(0, 0, 63, 88), cornerRadius: 3 * k), with: .color(.orange.opacity(0.85)))
            ctx.draw(Text("卡片").font(.caption.bold()), at: pt(31.5, 60))
            // 開始的位置：手機中線在卡片上緣，上端超出卡片左邊 1 公分
            let phone = r(-10, -36, 150, 72)
            ctx.fill(Path(roundedRect: phone, cornerRadius: 9 * k), with: .color(.primary.opacity(0.12)))
            ctx.stroke(Path(roundedRect: phone, cornerRadius: 9 * k), with: .color(.primary), lineWidth: 2)
            // 這一刻看得到的那一條（螢幕一半大，從鏡頭往手機下端）
            ctx.fill(Path(r(0, 0, 63, 16)), with: .color(.blue.opacity(0.55)))
            ctx.draw(Text("這時拍得到").font(.caption2).foregroundStyle(.white), at: pt(31.5, 8))
            ctx.fill(Path(ellipseIn: r(-6.5, -2.5, 5, 5)), with: .color(.primary))
            ctx.draw(Text("鏡頭").font(.caption2), at: pt(-4, -4), anchor: .bottom)
            ctx.draw(Text("手機橫拿（螢幕朝下）").font(.caption), at: pt(80, -20))
            // 上端超出卡片左邊約 1 公分
            var dim = Path()
            dim.move(to: pt(-10, -44)); dim.addLine(to: pt(0, -44))
            dim.move(to: pt(0, -47)); dim.addLine(to: pt(0, 0))
            ctx.stroke(dim, with: .color(.secondary), lineWidth: 1)
            ctx.draw(Text("約 1 公分").font(.caption2), at: pt(1, -45), anchor: .bottomLeading)
            // 結束的位置（虛線）
            ctx.stroke(Path(roundedRect: r(-10, 52, 150, 72), cornerRadius: 9 * k), with: .color(.secondary),
                       style: StrokeStyle(lineWidth: 1.5, dash: [5, 4]))
            // 箭頭：A 往下、B 回來
            func arrow(_ x: Double, from y0: Double, to y1: Double, _ label: String) {
                var a = Path()
                a.move(to: pt(x, y0)); a.addLine(to: pt(x, y1))
                let d = y1 > y0 ? -5.0 : 5.0
                a.move(to: pt(x - 4, y1 + d)); a.addLine(to: pt(x, y1)); a.addLine(to: pt(x + 4, y1 + d))
                ctx.stroke(a, with: .color(.accentColor), lineWidth: 3)
                ctx.draw(Text(label).font(.caption2), at: pt(x, 86), anchor: .top)
            }
            arrow(84, from: 6, to: 80, "① 往下")
            arrow(116, from: 80, to: 6, "② 回來")
        }
        .accessibilityLabel("示意圖：卡片直放，手機橫拿、螢幕朝下，上端超出卡片左邊約 1 公分，手機一半在卡片上緣外面；先往下滑到一半在卡片下緣外面，再滑回來")
    }
}

/// 結果畫面的一行
struct FringeLine {
    let text: String
    var icon = "info.circle"
    var color: Color = .primary
    var bold = false
}

struct FringeResult {
    let url: URL?
    let meta: [String: Any]
    let note: String
    let lines: [FringeLine]
}

/// 倒數、開始、每秒、結束的聲音和震動。用 .playback 音訊類別：靜音開關打開也聽得到。
@MainActor
final class FringeCues {
    private let voice = AVSpeechSynthesizer()
    private static let mandarin = AVSpeechSynthesisVoice(language: "zh-TW")
    /// 開關音訊、做嗶聲、放嗶聲：iOS 可能要等零點幾秒，不在主執行緒等。照順序做，關掉一定在打開後面
    private let audio = DispatchQueue(label: "tcg.fringe.audio", qos: .userInitiated)
    private nonisolated(unsafe) var players: [String: AVAudioPlayer] = [:]       // 只在 audio 上用
    private let impact = UIImpactFeedbackGenerator(style: .heavy)
    private let notify = UINotificationFeedbackGenerator()

    init() {
        audio.async { [self] in
            players["tick"] = FringeCues.player([(1000, 0.07)])
            players["start"] = FringeCues.player([(1500, 0.25)])
            players["end"] = FringeCues.player([(1500, 0.15), (0, 0.05), (1000, 0.15), (0, 0.05), (660, 0.35)])
            players["turn"] = FringeCues.player([(660, 0.12), (0, 0.04), (1320, 0.12)])
        }
    }

    func activate() async {
        impact.prepare()
        await withCheckedContinuation { done in
            audio.async { [self] in
                try? AVAudioSession.sharedInstance().setCategory(.playback, mode: .default, options: [.duckOthers])
                try? AVAudioSession.sharedInstance().setAllowHapticsAndSystemSoundsDuringRecording(true)
                try? AVAudioSession.sharedInstance().setActive(true)
                players.values.forEach { $0.prepareToPlay() }
                done.resume()
            }
        }
    }

    func deactivate() {
        voice.stopSpeaking(at: .immediate)
        audio.async { try? AVAudioSession.sharedInstance().setActive(false, options: .notifyOthersOnDeactivation) }
    }

    func say(_ text: String) {
        let u = AVSpeechUtterance(string: text)
        u.voice = FringeCues.mandarin
        u.rate = AVSpeechUtteranceDefaultSpeechRate * 1.1
        voice.speak(u)
    }

    func count(_ n: Int) {
        say(["", "一", "二", "三"][min(max(n, 0), 3)])
        impact.impactOccurred()
    }

    func start() { play("start"); impact.impactOccurred(intensity: 1) }
    func tick() { play("tick"); impact.impactOccurred(intensity: 0.7) }
    /// 4 秒：換方向（往上滑回來）
    func turn() { play("turn"); impact.impactOccurred(intensity: 1); say("回來") }

    func end() {
        play("end")
        notify.notificationOccurred(.success)
        say("好了")
    }

    func failure(_ text: String? = nil) {
        notify.notificationOccurred(.error)
        if let text { say(text) }
    }

    private func play(_ name: String) {
        audio.async { [self] in
            guard let p = players[name] else { return }
            p.currentTime = 0
            p.play()
        }
    }

    /// 在記憶體裡做一段 WAV（44.1 kHz、16-bit、單聲道）；頻率 0 = 靜音。
    private nonisolated static func player(_ tones: [(hz: Double, s: Double)]) -> AVAudioPlayer? {
        let rate = 44_100.0
        var pcm = Data()
        for (hz, s) in tones {
            let n = Int(rate * s)
            for i in 0..<n {
                let env = min(1, Double(i) / 300, Double(n - i) / 300)     // 頭尾 7 ms 淡入淡出，不會「啪」一聲
                let v = hz > 0 ? sin(2 * .pi * hz * Double(i) / rate) * env * 0.8 : 0
                var sample = Int16(v * Double(Int16.max)).littleEndian
                pcm.append(Data(bytes: &sample, count: 2))
            }
        }
        var wav = Data()
        func u32(_ v: UInt32) { var x = v.littleEndian; wav.append(Data(bytes: &x, count: 4)) }
        func u16(_ v: UInt16) { var x = v.littleEndian; wav.append(Data(bytes: &x, count: 2)) }
        wav.append(Data("RIFF".utf8)); u32(UInt32(36 + pcm.count)); wav.append(Data("WAVE".utf8))
        wav.append(Data("fmt ".utf8)); u32(16); u16(1); u16(1); u32(UInt32(rate)); u32(UInt32(rate) * 2); u16(2); u16(16)
        wav.append(Data("data".utf8)); u32(UInt32(pcm.count)); wav.append(pcm)
        return try? AVAudioPlayer(data: wav)
    }
}

/// 條紋掃描的流程：開始前 → 倒數 3 秒 → 對焦、曝光穩定、鎖定 → 錄 8 秒 → 結果（重拍／保留）。
@MainActor
final class FringeModel: ObservableObject {
    enum Stage: Equatable {
        case intro, countdown(Int), preparing, recording, saving, result
        case failed(String)
    }

    @Published private(set) var stage: Stage = .intro {
        didSet { StallWatch.screen = "fringe:" + String("\(stage)".prefix { $0 != "(" }) }
    }
    @Published private(set) var result: FringeResult?
    @Published private(set) var focusHint: String?

    let slot: Slot
    let screen: ScreenSpec
    let renderer: FringeRenderer
    private let camera = FringeCamera()
    private let cues = FringeCues()
    private let motion = CMMotionManager()
    private var gravity: [(t: Double, x: Double, y: Double, z: Double)] = []
    private var run: Task<Void, Never>?
    private var ticks: Task<Void, Never>?
    private var cameraState: String?? = .none          // nil = 還在準備；.some(nil) = 好了；.some(訊息) = 出錯
    private var t0: Double?
    private var brightnessAtStart = 0.0
    private var thermalAtStart = ""
    private var interruptWatch: NSObjectProtocol?
    /// 第幾次開始：相機的回呼帶著自己那一次的號碼，不是這一次的就丟掉（中止後很快重拍時，上一次晚到的檔案不能被當成這一次的）
    private var runID = 0

    init(slot: Slot) {
        self.slot = slot
        screen = ScreenSpec.current(FringeScreenControl.screen)
        renderer = FringeRenderer(screen: screen)
        Task {
            // 前鏡頭最近對焦距離比一個手掌還遠的話，開始前先講
            if let f = await Task.detached(operation: { LensSurvey.frontReport }).value, f.minFocusMM > 100 {
                focusHint = String(format: "這支手機的前鏡頭最近只能對焦到約 %.0f 公分：手機要拿得比這個高，卡片才會清楚。", Double(f.minFocusMM) / 10)
            }
        }
    }

    var surfaceShown: Bool {
        switch stage {
        case .countdown, .preparing, .recording, .saving: return true
        default: return false
        }
    }

    // MARK: 流程

    func begin() {
        guard stage == .intro || stage == .result || isFailed else { return }
        #if DEBUG
        if fakeCamera { return debugBegin() }
        #endif
        // 第一次用：先問相機權限再倒數（權限視窗會讓 app 暫時不在前景，倒數中跳出來會被當成「被打斷」）
        if AVCaptureDevice.authorizationStatus(for: .video) == .notDetermined {
            AVCaptureDevice.requestAccess(for: .video) { ok in
                Task { @MainActor in
                    if ok { self.begin() } else { self.stage = .failed("沒有相機權限：到「設定 > TCG 預評」把相機打開。") }
                }
            }
            return
        }
        runID += 1
        let id = runID
        result = nil
        t0 = nil
        renderer.wait(for: id)
        gravity = []
        cameraState = .none
        thermalAtStart = TimingLog.thermal
        stage = .countdown(3)                            // 音訊打開要一下子：畫面先換，不要像沒按到
        FringeScreenControl.brighten()
        startMotion()
        camera.prepare { [weak self] error in
            guard let self, id == self.runID else { return }
            self.cameraState = .some(error)
        }
        interruptWatch = NotificationCenter.default.addObserver(forName: AVCaptureSession.wasInterruptedNotification,
                                                                object: camera.session, queue: .main) { [weak self] note in
            let reason = note.userInfo?[AVCaptureSessionInterruptionReasonKey] as? Int
            MainActor.assumeIsolated { self?.interrupted("camera \(reason ?? 0)") }
        }
        run = Task {
            await cues.activate()
            for n in [3, 2, 1] {
                if Task.isCancelled { return }
                stage = .countdown(n)
                cues.count(n)
                try? await Task.sleep(nanoseconds: 1_000_000_000)
            }
            if Task.isCancelled { return }
            var waited = 0
            while cameraState == nil && waited < 100 {          // 相機最多再等 10 秒
                try? await Task.sleep(nanoseconds: 100_000_000)
                waited += 1
                if Task.isCancelled { return }
            }
            if let error = cameraState ?? "相機一直沒有準備好" {
                return fail(error)
            }
            stage = .preparing
            brightnessAtStart = FringeScreenControl.brightness
            camera.lockAndRecord(firstFrame: { [renderer] t in
                                    renderer.begin(id, at: t)
                                    DispatchQueue.main.async {
                                        MainActor.assumeIsolated { if id == self.runID { self.started(t) } }
                                    }
                                 },
                                 done: { r in
                                    guard id == self.runID else {
                                        if case .success(let (url, _)) = r { try? FileManager.default.removeItem(at: url) }
                                        return
                                    }
                                    self.finished(r)
                                 })
        }
    }

    private func started(_ t: Double) {
        guard stage == .preparing else { return }
        t0 = t
        stage = .recording
        cues.start()
        ticks = Task {
            for k in 1..<Int(FringeSpec.recordSeconds) {
                let wait = t + Double(k) - CACurrentMediaTime()
                if wait > 0 { try? await Task.sleep(nanoseconds: UInt64(wait * 1e9)) }
                if Task.isCancelled || stage != .recording { return }
                if Double(k) == FringeSpec.segments[0].t1 { cues.turn() } else { cues.tick() }
            }
            // 保險：滿 8 秒後 3 秒還沒收到結束（相機不再給畫面），這一次作廢
            try? await Task.sleep(nanoseconds: 4_000_000_000)
            if !Task.isCancelled && stage == .recording { fail("錄影沒有正常結束（相機停止給畫面）。請重拍。") }
        }
    }

    private func finished(_ r: Result<(URL, [String: Any]), Error>) {
        guard stage == .recording || stage == .preparing else {
            if case .success(let (url, _)) = r { try? FileManager.default.removeItem(at: url) }
            return
        }
        ticks?.cancel()
        switch r {
        case .success(let (url, info)):
            complete(url: url, info: info)
        case .failure(let e):
            fail("沒錄成功：" + e.localizedDescription)
        }
    }

    /// 錄完：先確認條紋真的有畫出來，再出結果畫面。
    private func complete(url: URL?, info: [String: Any]) {
        // 螢幕朝下看不到：條紋沒顯示、或影片沒存到（每秒不到 30 格），這一段影片沒有用，用講的告訴他
        if let bad = FringeSpec.tooFew(shown: renderer.shown, recorded: info["frames"] as? Int ?? 0) {
            if let url { try? FileManager.default.removeItem(at: url) }
            return fail(bad.text, say: bad.say)
        }
        log("ok")
        cues.end()
        stage = .saving
        let samples = gravity
        stopAll(keepAudio: true)
        result = makeResult(url: url, info: info, samples: samples)
        stage = .result
        Task {                                           // 「好了」講完再把音訊交回去
            try? await Task.sleep(nanoseconds: 1_500_000_000)
            if stage == .result { cues.deactivate() }
        }
    }

    /// 兩下螢幕中止
    func cancel() {
        guard surfaceShown else { return }
        fail("中止了。再按「重拍」從頭來。")
    }

    /// 切到別的 app、來電、鎖螢幕、相機被別人拿走：這一次作廢。by：計時紀錄用，app 的狀態或 iOS 中斷相機的原因代號（5 = 太熱）
    func interrupted(_ by: String) {
        guard surfaceShown else { return }
        fail("被打斷了（切到別的 app、來電或鎖螢幕）。這一次沒有存，請重拍。", by: by)
    }

    private var isFailed: Bool {
        if case .failed = stage { return true }
        return false
    }

    /// say：螢幕朝下時也要聽得到的那一句（講完才把音訊交回去）
    private func fail(_ why: String, say: String? = nil, by: String? = nil) {
        run?.cancel()
        ticks?.cancel()
        log(why, by: by)
        camera.abort()
        cues.failure(say)
        stopAll(keepAudio: say != nil)
        stage = .failed(why)
        if say != nil {
            Task {
                try? await Task.sleep(nanoseconds: 3_000_000_000)
                if isFailed { cues.deactivate() }
            }
        }
    }

    /// 計時紀錄：這一次畫了幾格條紋、相機給了幾格、結果或沒成的原因。相機的格數要到它的 queue 上看，不在這裡等
    private func log(_ outcome: String, by: String? = nil) {
        var line: [String: Any] = ["slot": slot.rawValue, "outcome": outcome, "stage": "\(stage)", "thermal": TimingLog.thermal,
                                   "thermal_at_start": thermalAtStart, "low_power": ProcessInfo.processInfo.isLowPowerModeEnabled]
        if let by { line["by"] = by }
        if let t0 {
            line["recorded_s"] = ((CACurrentMediaTime() - t0) * 10).rounded() / 10
            line["stripe_frames"] = renderer.frames
            line["stripe_missed"] = renderer.missed
            line["stripe_shown"] = renderer.shown
        }
        camera.counts { frames, notWritten, dropped in
            TimingLog.write("fringe", line.merging(["camera_frames": frames, "camera_not_written": notWritten, "camera_dropped": dropped]) { $1 })
        }
    }

    /// 亮度改回來、感測器和音訊停掉；相機留著（重拍比較快），離開畫面時 teardown 才關。
    private func stopAll(keepAudio: Bool) {
        motion.stopDeviceMotionUpdates()
        renderer.wait(for: nil)
        FringeScreenControl.restore()
        if !keepAudio { cues.deactivate() }
        if let interruptWatch { NotificationCenter.default.removeObserver(interruptWatch) }
        interruptWatch = nil
    }

    func retake() {
        if let url = result?.url { try? FileManager.default.removeItem(at: url) }
        result = nil
        camera.reset()
        stage = .intro
    }

    /// 存進草稿。成功回傳 true。
    func keep(into draft: Draft) -> Bool {
        guard let r = result, let url = r.url else { return false }
        do {
            try draft.put(slot, from: url, note: r.note, meta: r.meta)
            result = nil
            return true
        } catch {
            stage = .failed("存不下來：" + error.localizedDescription)
            return false
        }
    }

    func teardown() {
        run?.cancel()
        ticks?.cancel()
        if surfaceShown { camera.abort() }
        camera.stop()
        renderer.stop()
        stopAll(keepAudio: false)
        if let url = result?.url { try? FileManager.default.removeItem(at: url) }
        result = nil
    }

    // MARK: 重力（手機平不平）

    private func startMotion() {
        guard motion.isDeviceMotionAvailable else { return }
        motion.deviceMotionUpdateInterval = 1.0 / 30
        motion.startDeviceMotionUpdates(to: .main) { [weak self] m, _ in
            guard let self, let m else { return }
            // CMDeviceMotion 的時間和 CACurrentMediaTime 是同一個開機後時鐘
            self.gravity.append((m.timestamp, m.gravity.x, m.gravity.y, m.gravity.z))
        }
    }

    // MARK: 結果

    private func makeResult(url: URL?, info: [String: Any], samples: [(t: Double, x: Double, y: Double, z: Double)]) -> FringeResult {
        let start = t0 ?? (info["t_video_start"] as? Double) ?? 0
        let during = samples.filter { $0.t >= start && $0.t <= start + FringeSpec.recordSeconds }
        let tilts = during.map { acos(min(1, abs($0.z))) * 180 / .pi }.sorted()
        let p90 = tilts.isEmpty ? nil : tilts[min(tilts.count - 1, Int(Double(tilts.count) * 0.9))]
        let worst = tilts.last
        let zs = during.map(\.z).sorted()
        let screenDown = zs.isEmpty ? nil : zs[zs.count / 2] > 0.5       // 螢幕朝下時重力在手機的 +z
        let level = p90.map { $0 <= 5 }

        var lines: [FringeLine] = []
        if screenDown == false {
            lines.append(FringeLine(text: "螢幕好像沒有朝下。要螢幕朝下、對著卡片，請重拍。", icon: "exclamationmark.triangle.fill", color: .red, bold: true))
        }
        if let p90, let worst {
            if p90 <= 5 {
                lines.append(FringeLine(text: String(format: "手機大致是平的（九成時間傾斜在 %.0f° 以內）", p90), icon: "checkmark.circle.fill", color: .green, bold: true))
            } else {
                lines.append(FringeLine(text: String(format: "手機斜了（九成時間在 %.0f° 以內，最斜 %.0f°）。重拍時手機保持和卡片平行。", p90, worst), icon: "exclamationmark.triangle.fill", color: .orange, bold: true))
            }
        } else {
            lines.append(FringeLine(text: "沒有感測器資料，看不出手機平不平", icon: "questionmark.circle", color: .secondary, bold: true))
        }
        let fmt = info["format"] as? [Int] ?? [0, 0]
        let frames = info["frames"] as? Int ?? 0
        let lost = (info["frames_not_written"] as? Int ?? 0) + (info["frames_dropped_by_camera"] as? Int ?? 0)
        let codec = info["codec"] as? String ?? "?"
        lines.append(FringeLine(text: "影片 \(fmt.first ?? 0) × \(fmt.last ?? 0) · 60fps · \(codec) · 存了 \(frames) 格" + (lost > 0 ? "、掉了 \(lost) 格" : "、沒有掉格"),
                                icon: "film", color: lost > 6 ? .orange : .primary))
        if let iso = info["iso"] as? Double, let s = info["exposure_s"] as? Double {
            var t = String(format: "鎖定：ISO %.0f · 1/%.0f 秒", iso, s > 0 ? 1 / s : 0)
            if let lp = info["lens_position"] as? Double { t += String(format: " · 鏡片位置 %.2f", lp) }
            lines.append(FringeLine(text: t, icon: "lock"))
        }
        let flat = info["flat_p99_recorded"] as? Double
        if let flat, flat >= 0.97 {
            lines.append(FringeLine(text: "白色反光太亮、過曝了：條紋的亮暗會被壓平，看不出傷。重拍時手機拿高一點。",
                                    icon: "sun.max.trianglebadge.exclamationmark", color: .orange, bold: true))
        } else if flat == nil {
            lines.append(FringeLine(text: "這次量不到反光亮不亮（有沒有過曝不知道）", icon: "questionmark.circle", color: .secondary))
        }
        if info["locked_in_time"] as? Bool == false {
            lines.append(FringeLine(text: "手機沒有及時回報鎖定完成，前幾格的亮度可能還在變", icon: "exclamationmark.triangle", color: .orange))
        }
        let display = displayTimeline(start: start)
        if let hz = renderer.measuredHz {
            var t = String(format: "條紋每秒畫 %.0f 格", hz)
            if display.skipped > 0 { t += "，有 \(display.skipped) 格沒顯示" }
            lines.append(FringeLine(text: t, icon: "rectangle.split.3x1", color: display.skipped > 10 ? .orange : .primary))
        }
        if screen.source != "table" {
            lines.append(FringeLine(text: screen.note, icon: "ruler", color: .orange))
        }
        if let focusHint { lines.append(FringeLine(text: focusHint, icon: "camera.metering.center.weighted", color: .orange)) }
        lines.append(FringeLine(text: "看起來沒問題就按「保留」；斜了、螢幕沒朝下、過曝、或沒有滑完一趟來回，就按「重拍」。", icon: "hand.point.right"))

        var camera = info
        for k in ["t_video_start", "frames", "frames_not_written", "frames_dropped_by_camera"] { camera[k] = nil }
        let motionSamples = samples.filter { $0.t >= start - 1 && $0.t <= start + FringeSpec.recordSeconds + 0.5 }.map {
            ["t": $0.t - start, "gx": $0.x, "gy": $0.y, "gz": $0.z]
        }
        let fringe: [String: Any] = [
            "period_mm": FringeSpec.periodMM,
            "temporal_hz": FringeSpec.temporalHz,
            "segments": FringeSpec.segments.map { ["t0_s": $0.t0, "t1_s": $0.t1, "axis": $0.axis, "sign": $0.sign] },
            "flat": FringeSpec.flats.map { ["t0_s": $0.t0, "t1_s": $0.t1] },
            "t_video_start": start,
            "screen_mm": [Double(screen.millimetres.width), Double(screen.millimetres.height)],
            "screen_px": [Int(screen.pixels.width), Int(screen.pixels.height)],
            "screen_mm_source": screen.source,
            "screen_ppi": screen.ppi,
            "screen_model": screen.name,
            "gamma": 2.2,
            "transfer": "sRGB piecewise (IEC 61966-2-1) applied in the shader to linear luminance, 8-bit output; assumes the panel shows untagged content with the sRGB curve",
            "brightness": brightnessAtStart,
            "camera": camera,
            "camera_offset_mm": NSNull(),
            "motion": motionSamples,
            "frames": info["frames"] ?? 0,
            "frames_lost": lost,
            "clock": "host clock seconds (mach_absolute_time, same as CACurrentMediaTime); t_video_start = first frame's presentation time converted from the capture session clock",
            "pattern_time": "phase computed for CADisplayLink.targetTimestamp and the drawable presented with present(_:atTime: targetTimestamp); actual on-glass times in display_timeline; panel scan-out delay across rows not compensated",
            "display_timeline": display.json,
            "guidance": FringeSpec.guidance,
            "u_definition": "u in mm from the screen centre; long axis: + toward the top edge (front-camera end); short axis: + toward the right edge as seen looking at the screen; luminance = 0.5 + 0.5*cos(2*pi*(u/period_mm - sign*temporal_hz*t)), t = host clock seconds",
            "segment_time_origin": "seconds after t_video_start",
            "display_hz_max": FringeScreenControl.screen?.maximumFramesPerSecond ?? 0,
            "display_hz_measured": renderer.measuredHz ?? 0,
        ]
        var meta: [String: Any] = ["lens": "front", "seconds": FringeSpec.recordSeconds, "fringe": fringe, "device_screen": screen.note]
        if let p90 { meta["tilt_deg_p90"] = p90 }
        if let worst { meta["tilt_deg_max"] = worst }
        if let level { meta["level"] = level }
        if let screenDown { meta["screen_down"] = screenDown }
        let note = "前鏡頭 \(fmt.first ?? 0) × \(fmt.last ?? 0) · 60fps · \(codec) · 8.0 秒"
            + (level == false ? " · 手機斜了" : "") + (screenDown == false ? " · 螢幕沒朝下" : "")
        return FringeResult(url: url, meta: meta, note: note, lines: lines)
    }

    /// 螢幕每一格要它顯示的時間和真的顯示的時間（秒，從影片第一格算起，取到 0.1 毫秒）；沒顯示的是 null。
    private func displayTimeline(start: Double) -> (json: [String: Any], skipped: Int) {
        let tl = renderer.timeline
        let round = { (x: Double) in (x * 10_000).rounded() / 10_000 }
        let shown = tl.filter { $0.presented > 0 }
        let lag = shown.map { $0.presented - $0.target }.sorted()
        var json: [String: Any] = [
            "target_s": tl.map { round($0.target - start) },
            "presented_s": tl.map { $0.presented > 0 ? round($0.presented - start) as Any : NSNull() },
            "frames": tl.count,
            "not_presented": tl.count - shown.count,
            "note": "presentedTime from MTLDrawable.addPresentedHandler (host clock). not_presented also counts frames whose report arrived after the note was written",
        ]
        if !lag.isEmpty {
            json["lag_median_s"] = round(lag[lag.count / 2])
            json["lag_p95_abs_s"] = round(lag.map(abs).sorted()[min(lag.count - 1, Int(Double(lag.count) * 0.95))])
        }
        // 一格都沒回報 = 這台（例如模擬器）拿不到顯示時間，不是全部被跳過
        json["presented_reported"] = !shown.isEmpty
        return (json, shown.isEmpty ? 0 : tl.count - shown.count)
    }

    #if DEBUG
    /// 模擬器用：整個流程照真的走（倒數 → 準備 → 錄 8 秒 → 結果），只有相機是假的（沒有影片檔）。
    var fakeCamera = false
    private func debugBegin() {
        runID += 1
        result = nil
        t0 = nil
        renderer.wait(for: runID)
        stage = .countdown(3)
        run = Task {
            await cues.activate()
            for n in [3, 2, 1] {
                stage = .countdown(n)
                cues.count(n)
                try? await Task.sleep(nanoseconds: 1_000_000_000)
                if Task.isCancelled { return }
            }
            stage = .preparing
            try? await Task.sleep(nanoseconds: 500_000_000)       // 假的對焦＋曝光穩定
            if Task.isCancelled { return }
            let t = CACurrentMediaTime() + 0.03
            renderer.begin(runID, at: t)
            started(t)
            // -debugBusyMain YES：錄的時候主執行緒一直很忙（每 0.5 秒卡 0.45 秒），看條紋是不是照樣畫滿
            let busy = UserDefaults.standard.bool(forKey: "debugBusyMain") ? Timer.scheduledTimer(withTimeInterval: 0.5, repeats: true) { _ in Thread.sleep(forTimeInterval: 0.45) } : nil
            defer { busy?.invalidate() }
            try? await Task.sleep(nanoseconds: 8_050_000_000)
            if Task.isCancelled || stage != .recording { return }
            ticks?.cancel()
            print("FRINGE-DEBUG renderer.frames=\(renderer.frames) measuredHz=\(renderer.measuredHz ?? -1) presented=\(renderer.timeline.filter { $0.presented > 0 }.count)")
            let stored = UserDefaults.standard.object(forKey: "debugFringeFrames") == nil ? 480 : UserDefaults.standard.integer(forKey: "debugFringeFrames")
            complete(url: nil, info: ["format": [0, 0], "frames": stored, "codec": "模擬器假相機", "flat_p99_recorded": 0.82])
            if let f = result?.meta["fringe"] as? [String: Any], let d = f["display_timeline"] as? [String: Any] {
                print("FRINGE-DEBUG timeline frames=\(d["frames"] ?? "-") not_presented=\(d["not_presented"] ?? "-") lag_median=\(d["lag_median_s"] ?? "-") lag_p95=\(d["lag_p95_abs_s"] ?? "-")")
            }
        }
    }

    /// 模擬器截圖用：不開相機，直接放條紋（at = 從「影片第一格」起第幾秒；停在那一段一直捲）
    func debugPattern(_ at: Double) {
        let t = CACurrentMediaTime() - at
        t0 = t
        renderer.wait(for: runID)
        renderer.begin(runID, at: t)
        stage = .recording
    }

    /// 模擬器截圖用：假的結果畫面（沒有影片檔，不能保留）
    func debugResult() {
        let info: [String: Any] = ["format": [3840, 2160], "frames": 480, "frames_not_written": 0, "frames_dropped_by_camera": 0,
                                   "codec": "HEVC", "iso": 64.0, "exposure_s": 1.0 / 120, "lens_position": 0.71]
        let fake = (0..<240).map { i in (t: Double(i) / 30, x: 0.03, y: 0.02, z: 0.998) }
        t0 = 0
        result = makeResult(url: nil, info: info, samples: fake)
        stage = .result
    }
    #endif
}
