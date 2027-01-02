import Accelerate
import AVFoundation
import CoreGraphics
import ImageIO
import os
#if DEBUG
import notify
#endif

/// 拍好的一個檔案（在暫存資料夾裡）和一句說明。
/// 相機拍的照片另外帶清晰度（Sharpness.measure）和一句黃字提醒；從相簿選的、影片都是 nil。
/// meta = 拍攝紀錄（鏡頭、距離、裁切、對焦包圍……），上傳後另外傳給 Mac；從相簿選的是空的。
struct Captured {
    let url: URL
    let note: String
    var sharpness: Double? = nil
    var warning: String? = nil
    var meta: [String: Any] = [:]
    /// 照片裡量到的卡片 px/mm（找到卡片的邊才有）、這顆鏡頭照計畫拿會有的、四個角對邊中間的清晰度比
    var pxPerMM: Double? = nil
    var plannedPxPerMM: Double? = nil
    var falloff: Double? = nil
}

/// 相機：一次只開一顆實體鏡頭（不用會自己換鏡頭的「三鏡頭」虛擬裝置）。照片和掃光影片各自用 LensPlan 算出來最好的那一顆
/// （照片在這支手機上應該是超廣角近拍），設定裡可以改。
/// 照片：.photo preset、這顆鏡頭給得出的最大尺寸、品質優先、不用數位變焦、有變形校正就打開。預覽時每 0.3 秒在畫面裡找一次卡片，
/// 算「手機現在離卡片幾公分、照片會有幾 px/mm」（LensPlan.live）；低於目標、或卡片加留邊放不下，就不給拍（畫面會說為什麼）。
/// 按一下快門：先對準畫面中間對焦，再拍 3 張（自動對焦那一點、近一點、遠一點），只留最清楚的那一張（不修圖，只挑），
/// 量卡片實際的 px/mm 和四個角的清晰度，再在手機上裁成「黃框 + 四周留邊」存成 HEIC。
/// 掃光影片：60fps 裡卡片像素最多的格式（有 4K 就是 4K）、H.264、不錄聲音、影片 HDR 關掉；用 videoZoomFactor（感光元件裁切，不損畫質）
/// 讓卡片佔畫面寬度約 7 成；開始錄之前鎖住對焦、曝光、白平衡，5 秒自己停。
/// 整個 app 只有一個（TCGGraderApp），預覽也只有一個：在 init 裡、相機還沒開過的時候就接上 session，之後 session 只有 queue 會動。
/// 預覽如果等相機跑起來才接，會在主執行緒重整整個 session、等的時候畫面又重排，app 會當掉（模擬器上看到的）。
/// 除了 @Published 的東西（只在主執行緒改），其他狀態都只在 queue 上讀寫。
final class CameraController: NSObject, ObservableObject, AVCaptureFileOutputRecordingDelegate, AVCaptureVideoDataOutputSampleBufferDelegate {
    enum Mode { case photo, video }

    enum State: Equatable {
        case starting, ready, denied
        case unavailable(String)
    }

    static let sweepSeconds = 5.0
    /// 對焦包圍：自動對焦的鏡片位置前後各拍一張，差這麼多（lensPosition 是 0～1、沒有單位）。
    /// 推算：f/1.78、卡片約 14 公分時，景深（模糊 2 像素以內）大約 ±1.8 mm，換成鏡片位置約 ±0.01；
    /// 0.02 ≈ 一整個景深，3 張合起來蓋住自動對焦前後各約 1.5 個景深的誤差。只是推算，要在手機上看鏡片位置和清晰度再調。
    static let bracketStep: Float = 0.02
    /// 預覽裡多久找一次卡片（秒）
    static let liveEvery = 0.3

    @Published private(set) var state: State = .starting
    @Published private(set) var info = ""            // 這一步實際會拍成什麼
    @Published private(set) var distance = ""        // 「手機離卡片約 7.0 公分（超廣角）」
    @Published private(set) var lockInfo = ""        // 錄影時鎖住了什麼
    /// 卡片寬度佔預覽畫面寬度的比例（卡片放滿黃框時）。nil = 算不出來（手機沒有回報最近對焦距離）
    @Published private(set) var cardWidth: Double?
    @Published private(set) var tooClose = false
    @Published private(set) var busy = false
    @Published private(set) var progress = ""        // 按下快門後正在做什麼（對焦中、拍第幾張）
    @Published private(set) var recordingSince: Date?
    /// 預覽裡找到的卡片 → 現在的距離和 px/mm（照片模式才有）；nil = 這一刻沒找到卡片
    @Published private(set) var live: LensPlan.Live?
    /// 照評級盒算「太近」（上下留標籤那 40 mm）：預覽裡看到評級盒的外框就自己打開，也可以在畫面上按「卡片在評級盒裡」。
    /// 這張卡的整次掃描都記得（正面是評級盒，背面也是）；自己按過的話，這張卡就照他按的，下一張再從自動開始。外框常常找不到（透明壓克力：第 7 輪的 4 張評級盒照片只找到 1 張），所以要有手動的。
    @Published private(set) var slab = false
    /// 這顆鏡頭照計畫拿時照片會有幾 px/mm（照片模式）
    @Published private(set) var plannedPxPerMM: Double?

    let session = AVCaptureSession()
    /// 只有這一個預覽，拍攝畫面關了也留著（CameraPreview 只是把它放進畫面）
    let preview: CameraPreview.PreviewView
    /// 水平儀。放在這裡：一秒變 20 次，只有框和水平儀自己跟著它重畫，整個拍攝畫面不用
    let level = LevelMonitor()
    /// 現在是哪一個拍攝畫面在用（ScanRun.visit；只在主執行緒用）。nil = 沒有畫面開著，start 不會動
    private(set) var user: UUID?
    private let queue = DispatchQueue(label: "tcg.camera")
    private let liveQueue = DispatchQueue(label: "tcg.camera.live")
    private var device: AVCaptureDevice?
    private var input: AVCaptureDeviceInput?
    private var lens: LensReport?
    private var lensWhy = ""
    private var configured: Mode?
    /// 這種設定要換到畫面上的字和數字：同一種設定再用一次時直接給
    private var shown: (CameraController) -> Void = { _ in }
    /// 計時紀錄：這一次是什麼時候要的（systemUptime）
    private var asked = 0.0
    /// 現在 .ready 的是哪一種設定（只在主執行緒用）；nil = 停了、或還沒好
    private var readyMode: Mode?
    /// 畫面現在要的模式；nil = 畫面已經關了（權限視窗晚回來時不要再把相機打開）
    private var requested: Mode?
    /// 第幾次要相機打開（start 加 1）。連點幾步時只開最後那一次，中間的不用一個一個開完
    private let newest = OSAllocatedUnfairLock(initialState: 0)
    private var serving = 0                          // queue 上正在開的是第幾次
    private var asking = false                       // iOS 正在問相機權限（只在主執行緒用）
    private let photoOutput = AVCapturePhotoOutput()
    private let movieOutput = AVCaptureMovieFileOutput()
    private let liveOutput = AVCaptureVideoDataOutput()
    private var focusTimer: DispatchSourceTimer?
    private var limitSince: Date?
    private var limitSamples = 0
    private var limitHunting = 0
    private var lastClose = false
    private var errorWatch: NSObjectProtocol?
    private var pauseWatch: [NSObjectProtocol] = []
    /// iOS 把相機拿走了（畫面上寫的那句話；只在主執行緒用）。切到背景不算
    private var paused: String?
    private var finish: ((Result<Captured, Error>) -> Void)?
    private var movie: URL?                          // 正在錄的那一段；nil = 沒有在錄，或已經交出去了
    private var photoExt = "heic"
    private var photoFraction: Double?               // 卡片長邊佔照片長邊的比例（queue 上用：裁切、算清晰度）
    private var photoPlan: LensPlan.Photo?
    private var photoLong = 0
    private var videoNote = ""
    private var baseMeta: [String: Any] = [:]        // 這一步的鏡頭和設定（拍攝紀錄的共同部分）
    private var videoMeta: [String: Any] = [:]
    // liveQueue 上用
    private var liveLast: CMTime = .invalid
    private var livePlan: (plan: LensPlan.Photo, long: Int, short: Int)?
    /// 照評級盒算（liveQueue 上的那一份）：看過一次就一直是（靠近時盒子的外框會出畫面、就找不到了，不能因此改成裸卡）
    private var slabSeen = false
    /// 這張卡自己按過「卡片在評級盒裡」：預覽裡再看到外框也不改
    private var slabByHand = false
    private var slabFrames = 0
    /// 這一步預覽每一次的判斷有幾次（拍攝紀錄 live_gate：下一次實機測試量「可以拍的距離」夠不夠寬用）
    private var verdictCounts: [String: Int] = [:]
    private var lastLive: LensPlan.Live?

    @MainActor override init() {
        preview = CameraPreview.PreviewView()
        super.init()
        preview.previewLayer.session = session
        let center = NotificationCenter.default
        pauseWatch = [
            center.addObserver(forName: AVCaptureSession.wasInterruptedNotification, object: session, queue: nil) { [weak self] note in
                DispatchQueue.main.async { self?.interrupted(note) }
            },
            center.addObserver(forName: AVCaptureSession.interruptionEndedNotification, object: session, queue: nil) { [weak self] _ in
                self?.queue.async { self?.resume() }
            },
        ]
        #if DEBUG
        debugInterrupt()
        #endif
    }

    deinit {
        focusTimer?.cancel()
        if let errorWatch { NotificationCenter.default.removeObserver(errorWatch) }
        pauseWatch.forEach(NotificationCenter.default.removeObserver)
    }

    // MARK: 開關

    /// 拍攝畫面打開了：這張卡重新開始。上一個畫面拍到一半的還會拍完、交給它
    func open(_ id: UUID) {
        guard user != id else { return }
        user = id
        state = .starting
        resetSlab()
    }

    /// 拍攝畫面關了：相機關掉。已經換成新的畫面在用時不動（舊的比較晚才關）
    func close(_ id: UUID) {
        guard user == id else { return }
        level.stop()
        stop()
        user = nil
    }

    /// 量鏡頭、挑鏡頭、問權限、設定、startRunning 全部在 queue 上做，不卡畫面。照片和影片可能用不同的鏡頭：換模式時換鏡頭。
    /// 已經在跑、要的又是同一種設定時不停也不重設，畫面也不蓋住（重拍、關掉設定、點同一步）。
    func start(_ mode: Mode, lens choice: LensChoice) {
        guard user != nil else { return }
        let asked = ProcessInfo.processInfo.systemUptime
        if state != .ready || readyMode != mode {
            state = .starting
            info = ""
        }
        lockInfo = ""
        tooClose = false
        live = nil
        asking = false
        let turn = newest.withLock { $0 += 1; return $0 }
        DispatchQueue.main.asyncAfter(deadline: .now() + 15) {      // iOS 一直沒有回來：說怎麼辦，不要一直轉。後來好了的話 run 會換掉這句
            guard self.isNewest(turn), self.state == .starting, !self.asking else { return }
            self.state = .unavailable("相機一直沒有反應。再等一下；還是這樣的話，把 app 關掉再打開。")
        }
        #if DEBUG
        // 模擬器沒有相機：-debugPreview 0.45（卡片佔畫面寬度的比例）假裝相機好了，預覽是同一個放大的 CameraPreview（黑的）
        let fake = UserDefaults.standard.double(forKey: "debugPreview")
        if fake > 0 {
            cardWidth = fake
            if !UserDefaults.standard.bool(forKey: "debugRealOrder") {
                state = paused.map { .unavailable($0) } ?? .ready
                queue.async { self.requested = mode }
                if mode == .photo, UserDefaults.standard.bool(forKey: "debugLive") { debugLive() }
                if mode == .photo, UserDefaults.standard.bool(forKey: "debugSlab") { debugSlab() }
                return
            }
        }
        #endif
        queue.async {
            guard self.isNewest(turn) else { return }
            self.serving = turn
            self.requested = mode
            self.asked = asked
            #if DEBUG
            if fake > 0 { return self.debugConfigure(mode) }
            #endif
            let all = LensSurvey.back
            let (pick, why) = mode == .photo ? LensSurvey.pick(all, choice: choice) : LensSurvey.pickVideo(all, choice: choice)
            self.lens = pick
            self.lensWhy = why
            guard let lens = pick, let type = lens.kind.deviceType,
                  let device = self.device?.deviceType == type ? self.device : AVCaptureDevice.default(type, for: .video, position: .back) else {
                return self.publish { $0.state = .unavailable("這台裝置沒有後鏡頭（模擬器沒有相機）。請用「相簿」。") }
            }
            switch AVCaptureDevice.authorizationStatus(for: .video) {
            case .authorized:
                self.configure(device, mode)
            case .notDetermined:
                self.publish { $0.asking = true }
                AVCaptureDevice.requestAccess(for: .video) { ok in
                    if ok {
                        self.queue.async {
                            self.asked = ProcessInfo.processInfo.systemUptime      // 等人按的時間不算
                            if let m = self.requested { self.configure(device, m) }
                        }
                    } else {
                        self.publish { $0.state = .denied }
                    }
                }
            default:
                self.publish { $0.state = .denied }
            }
        }
    }

    private func isNewest(_ turn: Int) -> Bool { newest.withLock { $0 } == turn }

    #if DEBUG
    /// -debugRealOrder YES（配 -debugPreview）：走真的 start、stop、reuse，只有設定鏡頭這一段是替身：在 queue 上停、設定、startRunning，真的跑起來了才說 .ready
    /// （模擬器沒有鏡頭，空的 session 要等約 8 秒）。每次開、關記一行到 Documents/debugCamera.txt
    private func debugConfigure(_ mode: Mode) {
        if reuse(nil, mode) { return }
        if session.isRunning { session.stopRunning() }
        session.beginConfiguration()
        session.commitConfiguration()
        configured = mode
        debugLog("start")
        usleep(useconds_t(UserDefaults.standard.double(forKey: "debugStuck") * 1e6))     // -debugStuck 25：相機 25 秒都沒有反應
        run("configured")
    }

    private func debugLog(_ line: String) {
        guard UserDefaults.standard.bool(forKey: "debugRealOrder") else { return }
        let file = URL.documentsDirectory.appendingPathComponent("debugCamera.txt")
        let old = (try? String(contentsOf: file, encoding: .utf8)) ?? ""
        try? (old + line + "\n").write(to: file, atomically: true, encoding: .utf8)
    }

    /// -debugLive YES：距離的判斷每 0.7 秒在「太遠」和「沒找到卡片」之間跳（真的拿在邊界上時就是這樣）
    private func debugLive() {
        guard state == .ready else { return }
        live = live == nil ? LensPlan.Live(pxPerMM: 31, distanceMM: 97, verdict: .tooFar, slab: false) : nil
        DispatchQueue.main.asyncAfter(deadline: .now() + 0.7) { self.debugLive() }
    }

    /// -debugSlab YES：評級盒一直在畫面裡，每 0.3 秒找到一次外框
    private func debugSlab() {
        liveQueue.async { self.sawSlab() }
        DispatchQueue.main.asyncAfter(deadline: .now() + CameraController.liveEvery) { [weak self] in self?.debugSlab() }
    }

    /// 模擬器不會中斷相機：收到 tcg.debug.interrupt.<iOS 的原因代號> 就停下 session、發和 iOS 一樣的通知，tcg.debug.resume 是中斷結束。
    /// 從外面發：xcrun simctl spawn <裝置> notifyutil -p tcg.debug.interrupt.5
    private func debugInterrupt() {
        guard UserDefaults.standard.double(forKey: "debugPreview") > 0 else { return }
        var token: Int32 = 0
        for reason in 1...5 {
            notify_register_dispatch("tcg.debug.interrupt.\(reason)", &token, queue) { [weak self] _ in
                guard let self else { return }
                self.session.stopRunning()
                NotificationCenter.default.post(name: AVCaptureSession.wasInterruptedNotification, object: self.session,
                                                userInfo: [AVCaptureSessionInterruptionReasonKey: reason])
            }
        }
        notify_register_dispatch("tcg.debug.error", &token, queue) { [weak self] _ in      // 相機的系統服務重開（media services reset）
            self?.runtimeError(Notification(name: AVCaptureSession.runtimeErrorNotification,
                                            userInfo: [AVCaptureSessionErrorKey: AVError(.mediaServicesWereReset)]))
        }
        notify_register_dispatch("tcg.debug.latestart", &token, queue) { [weak self] _ in      // 已經放棄的那一段，「開始錄了」現在才到
            guard let self else { return }
            self.fileOutput(self.movieOutput, didStartRecordingTo: CameraController.temp("mov"), from: [])
        }
        notify_register_dispatch("tcg.debug.resume", &token, queue) { [weak self] _ in
            guard let self else { return }
            NotificationCenter.default.post(name: AVCaptureSession.interruptionEndedNotification, object: self.session)
        }
    }

    /// -debugTake 4：按下去 4 秒以後才交出 Documents/debugTake.jpg（錄影是 .mov），中間和真的一樣是 busy。-debugLostMovie YES：開始錄以後一直沒有回報。
    /// -debugUnseen YES：照片的拍攝紀錄寫「沒找到卡片」
    private func debugTake(_ ext: String, _ done: @escaping (Result<Captured, Error>) -> Void) -> Bool {
        let seconds = UserDefaults.standard.double(forKey: "debugTake")
        if ext == "mov", UserDefaults.standard.bool(forKey: "debugLostMovie") {
            queue.async {
                self.finish = done
                self.expect(CameraController.temp(ext))
            }
            return true
        }
        guard seconds > 0 else { return false }
        let unseen = ext == "jpg" && UserDefaults.standard.bool(forKey: "debugUnseen")
        queue.async {
            self.finish = done
            self.publish { if ext == "mov" { $0.recordingSince = Date() } else { $0.progress = "對焦中…" } }
            usleep(useconds_t(seconds * 1e6))
            let copy = CameraController.temp(ext)
            try? FileManager.default.copyItem(at: URL.documentsDirectory.appendingPathComponent("debugTake." + ext), to: copy)
            self.publish { $0.recordingSince = nil }
            self.deliver(.success(Captured(url: copy, note: "替身", meta: unseen ? ["card_found": false] : [:])))
        }
        return true
    }
    #endif

    func stop() {
        readyMode = nil
        newest.withLock { $0 += 1 }                      // 還在排隊、沒開始開的那一次不用開了（開完又馬上關，要一兩秒）
        queue.async {
            self.requested = nil
            if self.movieOutput.isRecording { self.movieOutput.stopRecording() }
            if self.session.isRunning { self.session.stopRunning() }
            #if DEBUG
            self.debugLog("stop")
            #endif
        }
    }

    // MARK: 設定

    /// 設定都還在（同一顆鏡頭、同一種）：在跑就直接用，停了就只要再跑起來。false = 要重新設定。模擬器的替身也走這裡
    private func reuse(_ device: AVCaptureDevice?, _ mode: Mode) -> Bool {
        guard configured == mode, self.device === device else { return false }
        baseMeta["lens_reason"] = lensWhy
        liveQueue.sync {
            slabFrames = 0
            verdictCounts = [:]
            lastLive = nil
        }
        #if DEBUG
        debugLog(session.isRunning ? "reuse" : "start")
        #endif
        run(session.isRunning ? "reused" : "restarted")
        return true
    }

    private func configure(_ device: AVCaptureDevice, _ mode: Mode) {
        if reuse(device, mode) { return }
        let turn = serving
        publish { if $0.isNewest(turn) { $0.state = .starting } }        // 設定裡換了鏡頭：模式一樣，畫面還以為能接著用
        // 換模式、換鏡頭時先停下來再設定：48MP 的尺寸要在 startRunning 之前設好（Apple 文件的建議），不然要重整個管線
        if session.isRunning { session.stopRunning() }
        configured = nil                                 // 設定到一半失敗的話，下一次要整個重來
        session.beginConfiguration()
        if self.device !== device {
            if let old = input { session.removeInput(old) }
            focusTimer?.cancel()
            guard let new = try? AVCaptureDeviceInput(device: device), session.canAddInput(new) else {
                if let old = input, session.canAddInput(old) { session.addInput(old) }
                session.commitConfiguration()
                publish { $0.state = .unavailable("相機打不開。關掉其他正在用相機的 app 再試一次。") }
                return
            }
            session.addInput(new)
            input = new
            self.device = device
            watchFocus(device)
            if errorWatch == nil {
                errorWatch = NotificationCenter.default.addObserver(forName: AVCaptureSession.runtimeErrorNotification, object: session, queue: nil) { [weak self] note in
                    self?.queue.async { self?.runtimeError(note) }
                }
            }
        }
        session.outputs.forEach { session.removeOutput($0) }
        var text = ""
        var width: Double?
        var plannedMM: Double?
        let minFocus = device.minimumFocusDistance       // 公釐；-1 = 手機沒有回報
        let name = lens?.kind.title ?? "鏡頭"
        let all = LensSurvey.back
        let videoPick = LensSurvey.pickVideo(all, choice: .auto).0?.kind
        baseMeta = [
            "lens": lens?.kind.rawValue ?? "?", "lens_reason": lensWhy, "min_focus_mm": minFocus,
            "focus_margin": LensPlan.focusMargin, "target_px_per_mm": LensPlan.targetPhotoPxPerMM,
            "min_working_mm": LensPlan.minWorkingMM,
            "lens_survey": LensSurvey.table(all, photo: LensSurvey.pick(all, choice: .auto).0?.kind, video: videoPick),
        ]
        if device.isGeometricDistortionCorrectionSupported, (try? device.lockForConfiguration()) != nil {
            device.isGeometricDistortionCorrectionEnabled = true   // 超廣角近拍：直線要是直的，卡片的邊才量得準
            device.unlockForConfiguration()
        }
        baseMeta["distortion_correction"] = device.isGeometricDistortionCorrectionSupported && device.isGeometricDistortionCorrectionEnabled
        photoPlan = nil
        liveQueue.sync {
            livePlan = nil
            slabFrames = 0
            verdictCounts = [:]
            lastLive = nil
        }

        switch mode {
        case .photo:
            guard session.canSetSessionPreset(.photo) else { return fail("相機不能拍照") }
            session.sessionPreset = .photo               // 只有 .photo 這個 preset 給得出 24/48MP
            guard session.canAddOutput(photoOutput) else { return fail("相機不能拍照") }
            session.addOutput(photoOutput)
            photoOutput.maxPhotoQualityPrioritization = .quality
            if session.canAddOutput(liveOutput) {       // 預覽找卡片用（小小的畫面、來不及就丟）
                liveOutput.alwaysDiscardsLateVideoFrames = true
                liveOutput.videoSettings = [kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_420YpCbCr8BiPlanarFullRange]
                liveOutput.setSampleBufferDelegate(self, queue: liveQueue)
                session.addOutput(liveOutput)
            }
            session.commitConfiguration()
            autoEverything(device, zoom: 1)              // 照片不用數位變焦：感光元件的原像素，畫面放大只放大預覽
            photoFraction = nil

            // 要等 commit 以後 activeFormat 才是 .photo 的那一個；最大尺寸要從它支援的清單裡挑（這時還沒 startRunning）
            let sizes = device.activeFormat.supportedMaxPhotoDimensions
            if let best = sizes.max(by: { Int($0.width) * Int($0.height) < Int($1.width) * Int($1.height) }) {
                photoOutput.maxPhotoDimensions = best
                let mp = Draft.megapixels(Int(best.width), Int(best.height))
                let (long, short) = (Double(max(best.width, best.height)), Double(min(best.width, best.height)))
                text = "\(name)（單顆，不會換鏡頭）· 感光元件 \(best.width) × \(best.height)（\(mp)MP）"
                if mp < 40 { text += "。這顆鏡頭在這裡最多只給 \(mp)MP" }
                let f = device.activeFormat
                let fov = device.isGeometricDistortionCorrectionEnabled && f.geometricDistortionCorrectedVideoFieldOfView > 1
                    ? f.geometricDistortionCorrectedVideoFieldOfView : f.videoFieldOfView
                baseMeta["fov_deg"] = fov
                baseMeta["sensor_photo"] = [best.width, best.height]
                if let plan = LensPlan.photo(fovDeg: Double(fov), minFocusMM: minFocus, longPx: Int(long), shortPx: Int(short),
                                             sharpShare: LensPlan.sharpShare(ultraWide: lens?.kind == .ultra)) {
                    photoPlan = plan
                    photoLong = Int(long)
                    photoFraction = plan.cardFraction
                    width = plan.cardFraction * long * 63 / 88 / short
                    plannedMM = plan.distanceMM
                    liveQueue.sync { livePlan = (plan, Int(long), Int(short)) }
                    let saved = Int(min(long, plan.cardFraction * long * (1 + 2 * LensPlan.cropMarginEnds))
                                    * min(short, plan.cardFraction * long * (63.0 / 88 + 2 * LensPlan.cropMargin)) / 1_000_000)
                    text += String(format: "。存檔只留黃框和四周（約 %dMP，原像素、不縮放）· 卡片約 %.0f px/mm", saved, plan.pxPerMM)
                    if plan.pxPerMM < LensPlan.targetPhotoPxPerMM {
                        text += String(format: "（這支手機最多 %.0f，目標 %.0f）", plan.pxPerMM, LensPlan.targetPhotoPxPerMM)
                    }
                    baseMeta["expected_px_per_mm"] = plan.pxPerMM
                    baseMeta["working_mm"] = plan.distanceMM
                    baseMeta["distance_limit"] = plan.limit.rawValue
                }
            }
            baseMeta["zoom"] = 1
            photoExt = photoOutput.availablePhotoCodecTypes.contains(.hevc) ? "heic" : "jpg"
            setPortrait(photoOutput.connection(with: .video))

        case .video:
            videoMeta = [:]
            guard session.canAddOutput(movieOutput) else { return fail("相機不能錄影") }
            session.addOutput(movieOutput)
            var hdr = "影片 HDR 沒有關（這個格式不支援切換）"
            let plan = lens?.videoPlan
            if let format = CameraController.sweepFormat(device, plan: plan), (try? device.lockForConfiguration()) != nil {
                device.activeFormat = format             // session 會自動變成 inputPriority，不會再改回去
                device.activeVideoMinFrameDuration = CMTime(value: 1, timescale: 60)
                device.activeVideoMaxFrameDuration = CMTime(value: 1, timescale: 60)
                // 影片 HDR 預設會自己打開，它的色調對應會隨畫面內容一格一格變，掃光的亮度就不能比了
                if format.isVideoHDRSupported {
                    device.automaticallyAdjustsVideoHDREnabled = false
                    device.isVideoHDREnabled = false
                }
                device.unlockForConfiguration()
            } else if session.canSetSessionPreset(.hd1920x1080) {
                session.sessionPreset = .hd1920x1080
            }
            session.commitConfiguration()
            if !device.isVideoHDREnabled && device.activeColorSpace != .HLG_BT2020 { hdr = "影片 HDR 關" }

            // 卡片在影片裡太小：用 videoZoomFactor（感光元件裁切，不損畫質）放大到卡片寬度佔畫面約 7 成。倍率照計畫（LensPlan.video）
            let format = device.activeFormat
            let d = CMVideoFormatDescriptionGetDimensions(format.formatDescription)
            var zoom = 1.0
            let lossless = Double(format.videoZoomFactorUpscaleThreshold)
            let fov = device.isGeometricDistortionCorrectionEnabled && format.geometricDistortionCorrectedVideoFieldOfView > 1
                ? format.geometricDistortionCorrectedVideoFieldOfView : format.videoFieldOfView
            let here = LensSurvey.videoFormat(format, corrected: device.isGeometricDistortionCorrectionEnabled)
            if let here, let v = LensPlan.video([here], minFocusMM: minFocus, sharpShare: LensPlan.sharpShare(ultraWide: lens?.kind == .ultra)) {
                zoom = min(v.zoom, Double(format.videoMaxZoomFactor))
                width = v.widthFill
                plannedMM = v.distanceMM
                videoMeta["expected_px_per_mm"] = v.pxPerMM
                videoMeta["zoom_wanted"] = LensPlan.sweepCardWidthFill / (v.widthFill / v.zoom)
                videoMeta["card_width_fill"] = v.widthFill
                videoMeta["working_mm"] = v.distanceMM
                videoMeta["distance_limit"] = v.limit.rawValue
            }
            autoEverything(device, zoom: zoom)

            let connection = movieOutput.connection(with: .video)
            setPortrait(connection)
            var codec = "HEVC"
            if let connection, movieOutput.availableVideoCodecTypes.contains(.h264) {
                movieOutput.setOutputSettings([AVVideoCodecKey: AVVideoCodecType.h264], for: connection)
                codec = "H.264"
            }
            movieOutput.maxRecordedDuration = CMTime(seconds: CameraController.sweepSeconds, preferredTimescale: 600)
            let frame = device.activeVideoMinFrameDuration.seconds
            let fps = frame > 0 ? Int((1 / frame).rounded()) : 0
            videoNote = "\(d.width) × \(d.height) · \(fps)fps · \(codec)"
            text = "\(name) · \(videoNote) · \(hdr) · 不錄聲音"
            if zoom > 1.01 {
                text += String(format: " · 裁切放大 %.1f 倍", zoom)
                text += "（感光元件裁切，不損畫質）"
            }
            if let wanted = videoMeta["zoom_wanted"] as? Double, wanted > zoom + 0.01 {
                text += String(format: " · 不損畫質最多只能放大 %.1f 倍，卡片只佔畫面寬度約 %.0f%%", zoom, (width ?? 0) * 100)
            }
            if let px = videoMeta["expected_px_per_mm"] as? Double { text += String(format: " · 卡片約 %.0f px/mm", px) }
            if fps < 60 { text += "。這支手機沒有 60fps，現在是 \(fps)fps。" }
            videoMeta.merge(["zoom": zoom, "zoom_lossless_limit": lossless, "fov_deg": fov,
                             "video": [d.width, d.height], "fps": fps, "codec": codec, "hdr_off": hdr == "影片 HDR 關"]) { $1 }
        }

        let distance = plannedMM.map { String(format: "手機離卡片約 %.1f 公分（%@）", $0 / 10, name) }
            ?? "手機沒有回報這顆鏡頭的最近對焦距離；畫面糊掉就拿遠一點"
        configured = mode
        let planned = photoPlan?.pxPerMM
        setPortrait(session.connections.first { $0.videoPreviewLayer != nil })   // 換鏡頭時預覽的 connection 是新的，要再轉一次
        shown = {
            $0.info = text
            $0.distance = distance
            $0.cardWidth = width
            $0.plannedPxPerMM = mode == .photo ? planned : nil
        }
        run("configured")
    }

    /// 設定好了：開始跑，跑起來才說 .ready，同時把 shown 換到畫面上。how：接著用（reused）、再跑起來（restarted）、重新設定（configured）
    private func run(_ how: String) {
        guard let mode = requested else { return }       // 設定到一半畫面已經關了：不要把相機打開
        if !session.isRunning { session.startRunning() }
        let running = session.isRunning && !session.isInterrupted    // 還在中斷時換步驟：那句話留著，不要露出按得到的快門
        let (turn, shown) = (serving, shown)
        log(mode, how)
        publish {
            guard $0.isNewest(turn) else { return }      // 後面還有一次在等：這時候露出快門，按了要等它開完
            shown($0)
            $0.readyMode = mode
            if running { $0.paused = nil }
            $0.state = $0.paused.map { .unavailable($0) } ?? .ready
        }
    }

    private func log(_ mode: Mode, _ how: String) {
        TimingLog.write("camera", ["mode": mode == .photo ? "photo" : "video", "how": how, "ms": TimingLog.ms(since: asked),
                                   "running": session.isRunning && !session.isInterrupted, "thermal": TimingLog.thermal])
    }

    private func fail(_ message: String) {
        session.commitConfiguration()
        publish { $0.state = .unavailable(message) }
    }

    private func runtimeError(_ note: Notification) {
        if let movie { recorded(movie, .failure(PlainError(text: "錄到一半相機出錯了，再錄一次"))) }     // 不會再有錄完的回報，不用等到 10 秒
        let error = note.userInfo?[AVCaptureSessionErrorKey] as? AVError
        if error?.code == .mediaServicesWereReset, requested != nil {
            session.startRunning()
        } else {
            configured = nil                             // 再開的時候整個重新設定
            publish { $0.state = .unavailable("相機出錯了。回上一頁再開一次，或用「相簿」。") }
        }
    }

    /// iOS 把相機拿走了（太熱、別的 app 在用）：寫出來、收起快門。每次切到背景也會收到這個，那時候不說話，回來會自己接著跑。
    private func interrupted(_ note: Notification) {
        let reason = (note.userInfo?[AVCaptureSessionInterruptionReasonKey] as? Int).flatMap(AVCaptureSession.InterruptionReason.init)
        guard reason != .videoDeviceNotAvailableInBackground else { return }
        let why: String
        switch reason {
        case .videoDeviceNotAvailableDueToSystemPressure: why = "手機太熱或太忙，iOS 先把相機停下來了。"
        case .videoDeviceInUseByAnotherClient: why = "別的 app 正在用相機，這裡先停下來了。"
        default: why = "iOS 先把相機停下來了。"
        }
        let text = why + "可以用的時候會自己再打開；也可以先用「相簿」。"
        if state == .ready || state == paused.map({ .unavailable($0) }) { state = .unavailable(text) }
        paused = text
        live = nil                                       // 停下來以前的距離不算了
    }

    /// 中斷結束（也包括從背景回來）：相機再打開，真的在跑了才把那句話收掉
    private func resume() {
        if let mode = requested, !session.isRunning {
            asked = ProcessInfo.processInfo.systemUptime
            session.startRunning()
            log(mode, "resumed")
        }
        guard session.isRunning else { return }
        publish {
            if let why = $0.paused, $0.state == .unavailable(why) { $0.state = .ready }
            $0.paused = nil
        }
    }

    /// 計畫裡的那個影片格式（同尺寸、60fps、8-bit；同尺寸有好幾個時挑不損畫質裁切倍率最大、再挑 full range）。
    /// 沒有計畫（手機沒回報對焦距離）時挑 60fps 8-bit 裡像素最多的。
    static func sweepFormat(_ device: AVCaptureDevice, plan: LensPlan.Video?) -> AVCaptureDevice.Format? {
        let ok = device.formats.filter { LensSurvey.videoFormat($0, corrected: false) != nil }
        let same = ok.filter { f in
            let d = CMVideoFormatDescriptionGetDimensions(f.formatDescription)
            return plan.map { Int(d.width) == $0.format.width && Int(d.height) == $0.format.height } ?? true
        }
        func key(_ f: AVCaptureDevice.Format) -> (Int, CGFloat, Int) {
            let d = CMVideoFormatDescriptionGetDimensions(f.formatDescription)
            let full = CMFormatDescriptionGetMediaSubType(f.formatDescription) == kCVPixelFormatType_420YpCbCr8BiPlanarFullRange ? 1 : 0
            return (Int(d.width) * Int(d.height), f.videoZoomFactorUpscaleThreshold, full)
        }
        return (same.isEmpty ? ok : same).max { key($0) < key($1) }
    }

    // MARK: 預覽裡找卡片

    func captureOutput(_ output: AVCaptureOutput, didOutput sampleBuffer: CMSampleBuffer, from connection: AVCaptureConnection) {
        let t = CMSampleBufferGetPresentationTimeStamp(sampleBuffer)
        if liveLast.isValid && (t - liveLast).seconds < CameraController.liveEvery { return }
        liveLast = t
        guard let plan = livePlan, let buffer = CMSampleBufferGetImageBuffer(sampleBuffer) else { return }
        let seen = CardFinder.look(buffer)
        if seen.slab != nil { sawSlab() }
        let reading = seen.card.flatMap {
            LensPlan.live(longShare: $0.longShare, plan: plan.plan, photoLongPx: plan.long, photoShortPx: plan.short, slab: slabSeen)
        }
        let key: String
        switch reading?.verdict {
        case .ok: key = "ok"
        case .tooFar: key = "too_far"
        case .tooClose: key = "too_close"
        case nil: key = "no_card"
        }
        verdictCounts[key, default: 0] += 1
        lastLive = reading
        publish { if $0.live != reading { $0.live = reading } }
    }

    /// 預覽裡看到評級盒的外框（在 liveQueue 上）：自己打開，除非這張卡已經自己按過
    private func sawSlab() {
        slabFrames += 1
        guard !slabSeen, !slabByHand else { return }
        slabSeen = true
        publish { $0.slab = true }
    }

    private func setPortrait(_ connection: AVCaptureConnection?) {
        if let connection, connection.videoRotationAngle != 90, connection.isVideoRotationAngleSupported(90) { connection.videoRotationAngle = 90 }
    }

    /// 對焦、曝光、白平衡都回到連續自動（預覽時用）。
    private func autoEverything(_ device: AVCaptureDevice, zoom: Double) {
        guard (try? device.lockForConfiguration()) != nil else { return }
        if device.isFocusModeSupported(.continuousAutoFocus) { device.focusMode = .continuousAutoFocus }
        if device.isAutoFocusRangeRestrictionSupported { device.autoFocusRangeRestriction = .near }
        if device.isExposureModeSupported(.continuousAutoExposure) { device.exposureMode = .continuousAutoExposure }
        if device.isWhiteBalanceModeSupported(.continuousAutoWhiteBalance) { device.whiteBalanceMode = .continuousAutoWhiteBalance }
        device.videoZoomFactor = CGFloat(zoom)
        device.unlockForConfiguration()
    }

    /// 等自動對焦／曝光／白平衡停下來（最多 1.5 秒），然後把「現在的數值」原樣鎖住，
    /// 並等手機回報「從這一格起已經是鎖住的數值」（最多 1 秒）才開始錄。回傳鎖住的數值給畫面顯示。
    private func lockEverything(_ device: AVCaptureDevice) -> String {
        let deadline = Date().addingTimeInterval(1.5)
        while (device.isAdjustingFocus || device.isAdjustingExposure || device.isAdjustingWhiteBalance) && Date() < deadline {
            usleep(50_000)
        }
        guard (try? device.lockForConfiguration()) != nil else { return "鎖定失敗：這段影片的亮度可能會自己變" }
        // 每一項自己一個 semaphore（和 moveLens 一樣）：DispatchGroup 還沒 leave 就被釋放的話 app 會當掉，iOS 不一定每一個回報都會呼叫
        var applied: [DispatchSemaphore] = []
        func report() -> (CMTime) -> Void {
            let done = DispatchSemaphore(value: 0)
            applied.append(done)
            return { _ in done.signal() }
        }
        var locked: [String] = []
        if device.isFocusModeSupported(.locked) && device.isLockingFocusWithCustomLensPositionSupported {
            device.setFocusModeLocked(lensPosition: device.lensPosition, completionHandler: report())
            locked.append("對焦")
        } else if device.isFocusModeSupported(.locked) {
            device.focusMode = .locked
            locked.append("對焦")
        }
        if device.isExposureModeSupported(.custom) {
            let f = device.activeFormat
            let duration = CMTimeClampToRange(device.exposureDuration, range: CMTimeRange(start: f.minExposureDuration, end: f.maxExposureDuration))
            let iso = min(max(device.iso, f.minISO), f.maxISO)
            device.setExposureModeCustom(duration: duration, iso: iso, completionHandler: report())
            locked.append("曝光")
        } else if device.isExposureModeSupported(.locked) {
            device.exposureMode = .locked
            locked.append("曝光")
        }
        if device.isWhiteBalanceModeSupported(.locked) {
            var g = device.deviceWhiteBalanceGains            // 鎖住的增益一定要在 1 到上限之間，不然會當掉
            let top = device.maxWhiteBalanceGain
            g.redGain = min(max(g.redGain, 1), top)
            g.greenGain = min(max(g.greenGain, 1), top)
            g.blueGain = min(max(g.blueGain, 1), top)
            device.setWhiteBalanceModeLocked(with: g, completionHandler: report())
            locked.append("白平衡")
        }
        device.unlockForConfiguration()
        let limit = DispatchTime.now() + 1
        let inForce = applied.allSatisfy { $0.wait(timeout: limit) == .success }
        let shutter = device.exposureDuration.seconds
        return "已鎖定：" + locked.joined(separator: "、")
            + String(format: "（ISO %.0f · 1/%.0f 秒）", device.iso, shutter > 0 ? 1 / shutter : 0)
            + (inForce ? "" : "。手機沒有及時回報鎖定完成，前幾格的亮度可能還在變")
    }

    /// 「可能太近」：鏡片推到最近那一端、而且一直還在找焦點超過 1 秒。
    /// 只停在最近那一端但已經對到焦（卡片剛好在最近對焦距離）不算。每 0.25 秒看一次，有變才通知畫面。
    private func watchFocus(_ device: AVCaptureDevice) {
        let timer = DispatchSource.makeTimerSource(queue: queue)
        timer.schedule(deadline: .now() + 0.25, repeating: 0.25)
        timer.setEventHandler { [weak self] in
            guard let self else { return }
            var close = false
            if self.session.isRunning && device.focusMode != .locked && device.lensPosition <= 0.02 {
                let now = Date()
                if self.limitSince == nil { (self.limitSince, self.limitSamples, self.limitHunting) = (now, 0, 0) }
                self.limitSamples += 1
                if device.isAdjustingFocus { self.limitHunting += 1 }
                close = now.timeIntervalSince(self.limitSince!) > 1 && self.limitHunting * 2 >= self.limitSamples
            } else {
                self.limitSince = nil
            }
            if close != self.lastClose {
                self.lastClose = close
                self.publish { $0.tooClose = close }
            }
        }
        timer.resume()
        focusTimer = timer
    }

    // MARK: 拍照

    /// 沒有在跑、或沒有接上影像時叫它拍，AVFoundation 會丟 exception、app 會當掉：先看，不能拍就照一般的錯誤說
    private func cannotTake(_ output: AVCaptureOutput) -> Error? {
        if session.isRunning, let c = output.connection(with: .video), c.isEnabled, c.isActive { return nil }
        return PlainError(text: "相機現在沒有在跑。點上面的步驟再打開一次")
    }

    /// 按一下快門：對焦 → 最多拍 3 張 → 量清晰度 → 只留最清楚的那一張，其他刪掉 → 裁成黃框 + 四周留邊。
    /// 手機不能指定鏡片位置、或包圍拍到一半出錯時，就用已經拍到的（至少自動對焦那一張）。
    func capturePhoto(_ done: @escaping (Result<Captured, Error>) -> Void) {
        busy = true
        #if DEBUG
        if debugTake("jpg", done) { return }
        #endif
        let pressed = Date()
        queue.async {
            self.finish = done
            if let error = self.cannotTake(self.photoOutput) { return self.deliver(.failure(error)) }
            guard let device = self.device else {
                return self.deliver(.failure(PlainError(text: "相機還沒準備好，關閉這一頁再開一次")))
            }
            let gate = self.liveGate()                      // 按下快門那時候預覽的判斷（還是要拍的話也記下來）
            self.publish { $0.progress = "對焦中…" }
            let (settled, start) = self.focusOnCentre(device)
            let exposure = ["iso": Double(device.iso), "exposure_s": device.exposureDuration.seconds]
            let nearEnd = start <= 0.02                     // 0 = 最近那一端（Apple 文件：lensPosition）
            var positions: [(lens: Float, name: String)] = [(start, "自動對焦那張")]
            if device.isFocusModeSupported(.locked) && device.isLockingFocusWithCustomLensPositionSupported {
                for (p, name) in [(start - CameraController.bracketStep, "近一點"), (start + CameraController.bracketStep, "遠一點")] {
                    let p = min(max(p, 0), 1)
                    if !positions.contains(where: { $0.lens == p }) { positions.append((p, name)) }
                }
            }

            var shots: [(url: URL, lens: Float, sharp: Double?, mp: Int, name: String, long: Int)] = []
            var firstError: Error?
            for (i, (lens, name)) in positions.enumerated() {
                self.publish { $0.progress = positions.count > 1 ? "拍 \(positions.count) 張挑最清楚的…（第 \(i + 1) 張）" : "拍照中…" }
                if i > 0 && !self.moveLens(device, to: lens) { break }
                switch self.shoot() {
                case .success(let (url, mp, long)):
                    shots.append((url, i == 0 ? device.lensPosition : lens, Sharpness.measure(url, cardFraction: self.photoFraction ?? 0.6), mp, name, long))
                case .failure(let error):
                    firstError = firstError ?? error
                }
                if shots.isEmpty { break }                  // 自動對焦那張就沒拍成：不再試別的位置
            }
            self.autoEverything(device, zoom: 1)            // 對焦、曝光回到連續自動，預覽照常

            guard let best = shots.indices.max(by: { (shots[$0].sharp ?? -1) < (shots[$1].sharp ?? -1) }) else {
                return self.deliver(.failure(firstError ?? CocoaError(.fileWriteUnknown)))
            }
            for (i, shot) in shots.enumerated() where i != best { try? FileManager.default.removeItem(at: shot.url) }

            let mp = shots[best].mp
            var note = mp < 40 ? "感光元件這次只給了 \(mp)MP" : "感光元件給了 \(mp)MP"
            let list = shots.map { String(format: "%.3f:%@", $0.lens, $0.sharp.map { String(format: "%.1f", $0) } ?? "?") }
            if shots.count > 1 {
                note += " · 對焦 \(shots.count) 張（鏡片位置:清晰度）" + list.joined(separator: "、") + " · 留第 \(best + 1) 張（\(shots[best].name)）"
            } else {
                note += " · 只拍了 1 張（鏡片位置:清晰度）" + list[0]
            }
            var warn: [String] = []
            if nearEnd {
                note += " · 鏡頭在最近那一端"
                warn.append("對焦時鏡頭已經推到最近那一端，卡片可能太近、對不到焦。建議把手機拿高一點重拍")
            }
            if !settled { warn.append("對焦 1.5 秒內沒有停下來，這張可能沒對準") }
            if shots.count == 1 && positions.count > 1 { warn.append("3 張只拍成 1 張，沒得挑") }

            var meta = self.baseMeta.merging(exposure) { $1 }
            meta["bracket"] = shots.map { ["lens_position": Double($0.lens), "sharpness": $0.sharp ?? -1] }
            meta["kept"] = best
            meta["kept_name"] = shots[best].name
            meta["focus_settled"] = settled
            meta["live_gate"] = gate
            if let f = self.photoFraction { meta["actual_px_per_mm"] = f * Double(shots[best].long) / 88 }

            // 量這一張：卡片實際有幾 px/mm（在照片裡找卡片的邊）、四個角比邊的中間糊多少（超廣角近拍四周會糊）
            self.publish { $0.progress = "量卡片…" }
            let check = PhotoCheck.run(shots[best].url, cardFraction: self.photoFraction ?? 0.6)
            meta["card_found"] = check.found
            if let px = check.pxPerMM { meta["measured_px_per_mm"] = px }
            if !check.corners.isEmpty { meta["corner_sharpness"] = ["corners": check.corners, "edge_middles": check.middles] }
            if let r = check.falloff { meta["corner_falloff"] = r }

            // 裁成黃框 + 四周留邊（原像素，不縮放）。裁不成就留整張，並且說出來
            var url = shots[best].url
            if let f = self.photoFraction {
                self.publish { $0.progress = "裁切、存檔中…" }
                // 手機比計畫近（裸卡可以近到約 4.8 公分）時卡片比黃框大：照量到的卡片裁，不然左右會被切掉
                let cut = LensPlan.cropFraction(planned: f, measuredPxPerMM: check.pxPerMM, photoLongPx: shots[best].long)
                if cut > f { meta["crop_card_fraction"] = cut }
                if let out = PhotoCrop.crop(url, cardLong: cut, margin: LensPlan.cropMargin, marginEnds: LensPlan.cropMarginEnds) {
                    try? FileManager.default.removeItem(at: url)
                    url = out.url
                    note += " · 存檔裁成 \(Int(out.rect.width)) × \(Int(out.rect.height))（只留黃框和四周，原像素）"
                    meta["crop"] = [out.rect.minX, out.rect.minY, out.rect.width, out.rect.height].map { Int($0) }
                    meta["full"] = [Int(out.full.width), Int(out.full.height)]
                    if let v = out.f35Before { meta["f35_before"] = v }
                    if let v = out.f35After { meta["f35_after"] = v }
                    meta["codec"] = out.codec
                } else {
                    warn.append("裁切沒成功，存的是整張照片")
                }
            }
            let seconds = Date().timeIntervalSince(pressed)
            meta["seconds"] = seconds
            note += String(format: " · 按快門到完成 %.1f 秒", seconds)
            self.deliver(.success(Captured(url: url, note: note, sharpness: shots[best].sharp,
                                           warning: warn.isEmpty ? nil : warn.joined(separator: "。"), meta: meta,
                                           pxPerMM: check.pxPerMM, plannedPxPerMM: self.photoPlan?.pxPerMM, falloff: check.falloff)))
        }
    }

    /// 「卡片在評級盒裡」按鈕：這張卡之後都照這個，自動的不再改
    func setSlab(_ on: Bool) {
        slab = on
        liveQueue.async { (self.slabSeen, self.slabByHand) = (on, true) }
    }

    /// 換一張卡：回到自動（在 liveQueue 上改，前一張還沒送到畫面的「看到了」不會晚到）
    func resetSlab() {
        liveQueue.async {
            (self.slabSeen, self.slabByHand) = (false, false)
            self.publish { $0.slab = false }
        }
    }

    /// 拍攝紀錄 live_gate：這一步預覽判斷了幾次 ok／太遠／太近／找不到卡片、看過評級盒沒有、按快門時的判斷
    private func liveGate() -> [String: Any] {
        liveQueue.sync {
            var g: [String: Any] = ["counts": verdictCounts, "slab": slabSeen, "slab_frames": slabFrames, "every_s": CameraController.liveEvery,
                                    "too_close_margin": slabSeen ? LensPlan.cropMarginEnds : LensPlan.cropMargin]
            if let plan = livePlan { g["plan_mm"] = plan.plan.distanceMM }
            if let live = lastLive {
                g["at_shutter"] = ["verdict": "\(live.verdict)", "distance_mm": live.distanceMM, "px_per_mm": live.pxPerMM, "slab": live.slab]
            }
            return g
        }
    }

    /// 對焦和曝光都對準畫面中間，做一次自動對焦（做完手機會自己鎖住）、一次自動曝光（做完也鎖住，3 張亮度一樣才好比）。
    /// 等它開始動（最多 0.3 秒）再等它停（總共最多 1.5 秒）。回傳「有沒有停下來」和停下來時的鏡片位置。
    private func focusOnCentre(_ device: AVCaptureDevice) -> (Bool, Float) {
        guard (try? device.lockForConfiguration()) != nil else { return (false, device.lensPosition) }
        let centre = CGPoint(x: 0.5, y: 0.5)
        // 文件：只設 point of interest 不會開始對焦，要再設一次 focusMode
        if device.isFocusPointOfInterestSupported { device.focusPointOfInterest = centre }
        if device.isFocusModeSupported(.autoFocus) { device.focusMode = .autoFocus }
        if device.isExposurePointOfInterestSupported { device.exposurePointOfInterest = centre }
        if device.isExposureModeSupported(.autoExpose) { device.exposureMode = .autoExpose }
        device.unlockForConfiguration()
        let begin = Date()
        while !device.isAdjustingFocus && Date().timeIntervalSince(begin) < 0.3 { usleep(20_000) }
        while (device.isAdjustingFocus || device.isAdjustingExposure) && Date().timeIntervalSince(begin) < 1.5 { usleep(20_000) }
        let settled = !device.isAdjustingFocus
        usleep(300_000)                                     // 見 moveLens：照片會用到按下前一點點的畫面
        return (settled, device.lensPosition)
    }

    /// 把鏡片鎖到指定位置，等手機回報「從這一格起已經到位」（最多 1 秒），再多等 0.3 秒：
    /// 零延遲快門會用到 capturePhoto 之前一點點的畫面（Apple 文件：zeroShutterLagEnabled），不能混到還在移動的那幾格。
    private func moveLens(_ device: AVCaptureDevice, to lens: Float) -> Bool {
        guard (try? device.lockForConfiguration()) != nil else { return false }
        let applied = DispatchSemaphore(value: 0)
        device.setFocusModeLocked(lensPosition: lens) { _ in applied.signal() }
        device.unlockForConfiguration()
        guard applied.wait(timeout: .now() + 1) == .success else { return false }
        usleep(300_000)
        return true
    }

    /// 拍一張、寫進暫存檔，等它整個處理完才回來（在 queue 上等；相機的回呼不在 queue 上，不會卡住自己）。
    private func shoot() -> Result<(URL, Int, Int), Error> {
        let settings = photoExt == "heic"
            ? AVCapturePhotoSettings(format: [AVVideoCodecKey: AVVideoCodecType.hevc])
            : AVCapturePhotoSettings()
        settings.maxPhotoDimensions = photoOutput.maxPhotoDimensions   // 每一張都要設，不設只會拿到 12MP
        settings.photoQualityPrioritization = .quality
        settings.flashMode = .off
        if let error = cannotTake(photoOutput) { return .failure(error) }
        let waiter = PhotoWaiter()
        photoOutput.capturePhoto(with: settings, delegate: waiter)
        guard waiter.done.wait(timeout: .now() + 15) == .success else { return .failure(PlainError(text: "相機 15 秒都沒有給照片")) }
        do {
            if let error = waiter.error { throw error }
            guard let data = waiter.data else { throw CocoaError(.fileWriteUnknown) }   // HEIC，帶完整 EXIF
            let url = CameraController.temp(photoExt)
            try data.write(to: url)
            let d = waiter.dimensions                                                     // 手機實際給的，不是我們要求的
            return .success((url, Draft.megapixels(Int(d.width), Int(d.height)), Int(max(d.width, d.height))))
        } catch {
            return .failure(error)
        }
    }

    // MARK: 錄影

    func startRecording(_ done: @escaping (Result<Captured, Error>) -> Void) {
        busy = true
        #if DEBUG
        if debugTake("mov", done) { return }
        #endif
        queue.async {
            self.finish = done
            if let error = self.cannotTake(self.movieOutput) { return self.deliver(.failure(error)) }
            guard let device = self.device else {
                return self.deliver(.failure(PlainError(text: "相機還沒準備好，關閉這一頁再開一次")))
            }
            let locked = self.lockEverything(device)
            self.videoMeta.merge(["iso": Double(device.iso), "exposure_s": device.exposureDuration.seconds, "locked": locked]) { $1 }
            self.publish { $0.lockInfo = locked }
            if let error = self.cannotTake(self.movieOutput) {      // 鎖定要等一兩秒，這中間可能被中斷
                self.autoEverything(device, zoom: Double(device.videoZoomFactor))
                return self.deliver(.failure(error))
            }
            let url = CameraController.temp("mov")
            self.expect(url)
            self.movieOutput.startRecording(to: url, recordingDelegate: self)
        }
    }

    /// 錄滿 5 秒就停：10 秒還沒有回報就當作沒錄成。相機是整個 app 共用的，不能一直停在「正在拍」
    private func expect(_ url: URL) {
        movie = url
        queue.asyncAfter(deadline: .now() + 10) { self.recorded(url, .failure(PlainError(text: "相機沒有交出影片，再錄一次"))) }
    }

    /// 一段錄完（或放棄）了：只交一次，晚到的不算
    private func recorded(_ url: URL, _ result: Result<Captured, Error>) {
        guard movie == url else { return }
        movie = nil
        if movieOutput.isRecording { movieOutput.stopRecording() }
        if let device { autoEverything(device, zoom: Double(device.videoZoomFactor)) }
        publish { $0.recordingSince = nil }
        deliver(result)
    }

    func stopRecording() {
        queue.async {
            if self.movieOutput.isRecording { self.movieOutput.stopRecording() }
        }
    }

    func fileOutput(_ output: AVCaptureFileOutput, didStartRecordingTo fileURL: URL, from connections: [AVCaptureConnection]) {
        queue.async {                                        // 已經放棄的那一段，回報才到：不算，不然「停止錄影」會一直在
            if self.movie == fileURL { self.publish { $0.recordingSince = Date() } }
        }
    }

    func fileOutput(_ output: AVCaptureFileOutput, didFinishRecordingTo outputFileURL: URL, from connections: [AVCaptureConnection], error: Error?) {
        // 錄滿 5 秒自己停也會帶一個 error 進來，但檔案是好的
        let good = error == nil || ((error as NSError?)?.userInfo[AVErrorRecordingSuccessfullyFinishedKey] as? Bool) == true
        let seconds = output.recordedDuration.seconds
        queue.async {
            if good && self.movie == outputFileURL {
                let meta = self.baseMeta.merging(self.videoMeta) { $1 }.merging(["seconds": seconds]) { $1 }
                self.recorded(outputFileURL, .success(Captured(url: outputFileURL, note: self.videoNote + String(format: " · %.1f 秒", seconds), meta: meta)))
            } else {
                try? FileManager.default.removeItem(at: outputFileURL)
                self.recorded(outputFileURL, .failure(error ?? CocoaError(.fileWriteUnknown)))
            }
        }
    }

    // MARK: 小工具

    private func deliver(_ result: Result<Captured, Error>) {
        let done = finish
        finish = nil
        DispatchQueue.main.async {
            self.busy = false
            self.progress = ""
            done?(result)
        }
    }

    private func publish(_ change: @escaping (CameraController) -> Void) {
        DispatchQueue.main.async { change(self) }
    }

    static func temp(_ ext: String) -> URL {
        FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString + "." + ext)
    }
}

/// 等一張照片：didFinishCapture 一定是最後一個回呼，照片和錯誤在它之前就收到了。
private final class PhotoWaiter: NSObject, AVCapturePhotoCaptureDelegate {
    let done = DispatchSemaphore(value: 0)
    private(set) var data: Data?
    private(set) var dimensions = CMVideoDimensions(width: 0, height: 0)
    private(set) var error: Error?

    func photoOutput(_ output: AVCapturePhotoOutput, didFinishProcessingPhoto photo: AVCapturePhoto, error: Error?) {
        self.error = error
        data = photo.fileDataRepresentation()
        dimensions = photo.resolvedSettings.photoDimensions
    }

    func photoOutput(_ output: AVCapturePhotoOutput, didFinishCaptureFor resolvedSettings: AVCaptureResolvedPhotoSettings, error: Error?) {
        if self.error == nil { self.error = error }
        done.signal()
    }
}

// MARK: - 清晰度

/// 照片中間卡片那一塊（黃框往內縮 10%，避開卡片邊和桌面）縮小一半、轉灰階，算 Laplacian（3×3）的標準差。
/// 數字越大越清楚。不用 ML，同一張照片每次算出來都一樣；只拿來挑最清楚的一張和提醒，不改照片的任何像素。
enum Sharpness {
    /// 暫定門檻，還沒在手機上校正過。來源：Mac 上已轉正的卡片圖（30 px/mm）用同一個函式量，
    /// 清楚的 5 張 19.7～41.1、糊掉的 2 張（第一次 48MP 上傳）6.0～7.0，取中間偏低的 12。
    /// 手機上卡片約 39 px/mm、縮一半約 20 px/mm，和這些圖（縮一半 15 px/mm）不一樣，數字會有差。
    /// 低於它只提醒「建議重拍」，不擋。數字一律顯示，等手機上累積幾張再改。
    static let provisionalThreshold = 12.0

    /// cardFraction = 卡片長邊佔照片長邊的比例（黃框的大小）。讀不出來時是 nil。
    static func measure(_ url: URL, cardFraction: Double) -> Double? {
        guard let src = CGImageSourceCreateWithURL(url as CFURL, nil),
              let p = CGImageSourceCopyPropertiesAtIndex(src, 0, nil) as? [CFString: Any],
              let w = p[kCGImagePropertyPixelWidth] as? Int, let h = p[kCGImagePropertyPixelHeight] as? Int else { return nil }
        let options: [CFString: Any] = [                     // 解碼時直接縮一半、轉正，不把 48MP 整張解開
            kCGImageSourceCreateThumbnailFromImageAlways: true,
            kCGImageSourceCreateThumbnailWithTransform: true,
            kCGImageSourceThumbnailMaxPixelSize: max(w, h) / 2,
        ]
        guard let image = CGImageSourceCreateThumbnailAtIndex(src, 0, options as CFDictionary) else { return nil }
        let (iw, ih) = (Double(image.width), Double(image.height))
        let long = max(iw, ih) * min(max(cardFraction, 0.1), 1) * 0.8
        let short = long * 63 / 88
        let (cw, ch) = ih >= iw ? (short, long) : (long, short)
        return laplacianStd(image, in: CGRect(x: (iw - cw) / 2, y: (ih - ch) / 2, width: cw, height: ch).integral)
    }

    static func laplacianStd(_ image: CGImage, in rect: CGRect) -> Double? {
        guard let crop = image.cropping(to: rect), crop.width >= 8, crop.height >= 8 else { return nil }
        let (w, h) = (crop.width, crop.height)
        var gray = [UInt8](repeating: 0, count: w * h)
        let drawn = gray.withUnsafeMutableBytes { buf -> Bool in
            guard let ctx = CGContext(data: buf.baseAddress, width: w, height: h, bitsPerComponent: 8, bytesPerRow: w,
                                      space: CGColorSpaceCreateDeviceGray(), bitmapInfo: CGImageAlphaInfo.none.rawValue) else { return false }
            ctx.interpolationQuality = .none
            ctx.draw(crop, in: CGRect(x: 0, y: 0, width: w, height: h))
            return true
        }
        guard drawn else { return nil }
        var src = [Float](repeating: 0, count: w * h)
        vDSP.convertElements(of: gray, to: &src)
        var dst = [Float](repeating: 0, count: w * h)
        let kernel: [Float] = [0, 1, 0, 1, -4, 1, 0, 1, 0]
        let status = src.withUnsafeMutableBufferPointer { s in
            dst.withUnsafeMutableBufferPointer { d in
                var a = vImage_Buffer(data: s.baseAddress, height: vImagePixelCount(h), width: vImagePixelCount(w), rowBytes: w * 4)
                var b = vImage_Buffer(data: d.baseAddress, height: vImagePixelCount(h), width: vImagePixelCount(w), rowBytes: w * 4)
                return vImageConvolve_PlanarF(&a, &b, nil, 0, 0, kernel, 3, 3, 0, vImage_Flags(kvImageEdgeExtend))
            }
        }
        guard status == kvImageNoError else { return nil }
        var mean: Float = 0, std: Float = 0
        vDSP_normalize(dst, 1, nil, 1, &mean, &std, vDSP_Length(w * h))
        return Double(std)
    }
}
