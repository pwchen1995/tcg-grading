import Accelerate
import AVFoundation
import CoreGraphics
import ImageIO

/// 拍好的一個檔案（在暫存資料夾裡）和一句說明。
/// 相機拍的照片另外帶清晰度（Sharpness.measure）和一句黃字提醒；從相簿選的、影片都是 nil。
/// meta = 拍攝紀錄（鏡頭、距離、裁切、對焦包圍……），上傳後另外傳給 Mac；從相簿選的是空的。
struct Captured {
    let url: URL
    let note: String
    var sharpness: Double? = nil
    var warning: String? = nil
    var meta: [String: Any] = [:]
}

/// 相機：只開一顆實體鏡頭（不用會自己換鏡頭的「三鏡頭」虛擬裝置）。用哪一顆是量過才決定的（LensSurvey），設定裡可以改。
/// 照片：.photo preset、這顆鏡頭給得出的最大尺寸、品質優先、不用數位變焦。按一下快門：先對準畫面中間對焦，
/// 再拍 3 張（自動對焦那一點、近一點、遠一點），只留最清楚的那一張（不修圖，只挑），再在手機上裁成「黃框 + 四周留邊」存成 HEIC。
/// 掃光影片：1080p 60fps、H.264、不錄聲音、影片 HDR 關掉；用 videoZoomFactor（感光元件裁切）讓卡片佔畫面寬度約 7 成；
/// 開始錄之前鎖住對焦、曝光、白平衡，5 秒自己停。
/// 除了 @Published 的東西（只在主執行緒改），其他狀態都只在 queue 上讀寫。
final class CameraController: NSObject, ObservableObject, AVCaptureFileOutputRecordingDelegate {
    enum Mode { case photo, video }

    enum State: Equatable {
        case starting, ready, denied
        case unavailable(String)
    }

    static let sweepSeconds = 5.0
    /// 改成 true 就錄 4K（3840 × 2160）；Mac 那邊目前是照 1080p 調的，先不要開
    static let sweep4K = false
    static var sweepSize: (width: Int32, height: Int32) { sweep4K ? (3840, 2160) : (1920, 1080) }
    /// 掃光影片裡卡片寬度（63 mm）佔畫面寬度（直拿的短邊）多少：0.7 × 1080 ÷ 63 ≈ 12 px/mm
    static let sweepCardWidthFill = 0.70
    /// 框比「最近對焦距離」再遠 15%。對焦現在是按快門時先對一次、再前後各拍一張挑最清楚的，不必再留 30%
    static let focusMargin = 1.15
    /// 存檔的照片：黃框（卡片）四周每一邊再多留卡片長邊的 18%（約 16 mm），Mac 找卡片要看得到卡片四周的背景
    static let cropMargin = 0.18
    /// 卡片短邊外面（上下）多留卡片長邊的 45%（約 40 mm）：評級盒的標籤在卡片上緣外 10～35 mm，要留在照片裡才讀得到分數
    static let cropMarginEnds = 0.45
    /// 對焦包圍：自動對焦的鏡片位置前後各拍一張，差這麼多（lensPosition 是 0～1、沒有單位）。
    /// 推算：f/1.78、卡片約 14 公分時，景深（模糊 2 像素以內）大約 ±1.8 mm，換成鏡片位置約 ±0.01；
    /// 0.02 ≈ 一整個景深，3 張合起來蓋住自動對焦前後各約 1.5 個景深的誤差。只是推算，要在手機上看鏡片位置和清晰度再調。
    static let bracketStep: Float = 0.02

    @Published private(set) var state: State = .starting
    @Published private(set) var info = ""            // 這一步實際會拍成什麼
    @Published private(set) var distance = ""        // 「手機離卡片大約 18 公分」
    @Published private(set) var lockInfo = ""        // 錄影時鎖住了什麼
    /// 卡片寬度佔預覽畫面寬度的比例（卡片放滿黃框時）。nil = 算不出來（手機沒有回報最近對焦距離）
    @Published private(set) var cardWidth: Double?
    @Published private(set) var tooClose = false
    @Published private(set) var busy = false
    @Published private(set) var progress = ""        // 按下快門後正在做什麼（對焦中、拍第幾張）
    @Published private(set) var recordingSince: Date?

    let session = AVCaptureSession()
    private let queue = DispatchQueue(label: "tcg.camera")
    private var device: AVCaptureDevice?
    private var lens: LensReport?
    private var lensWhy = ""
    private var configured: Mode?
    /// 畫面現在要的模式；nil = 畫面已經關了（權限視窗晚回來時不要再把相機打開）
    private var requested: Mode?
    private let photoOutput = AVCapturePhotoOutput()
    private let movieOutput = AVCaptureMovieFileOutput()
    private var focusTimer: DispatchSourceTimer?
    private var limitSince: Date?
    private var limitSamples = 0
    private var limitHunting = 0
    private var lastClose = false
    private var errorWatch: NSObjectProtocol?
    private var finish: ((Result<Captured, Error>) -> Void)?
    private var photoExt = "heic"
    private var photoFraction: Double?               // 卡片長邊佔照片長邊的比例（queue 上用：裁切、算清晰度）
    private var videoNote = ""
    private var baseMeta: [String: Any] = [:]        // 這一步的鏡頭和設定（拍攝紀錄的共同部分）
    private var videoMeta: [String: Any] = [:]

    deinit {
        focusTimer?.cancel()
        if let errorWatch { NotificationCenter.default.removeObserver(errorWatch) }
    }

    // MARK: 開關

    /// 找鏡頭、問權限、設定、startRunning 全部在 queue 上做，不卡畫面。
    func start(_ mode: Mode, lens choice: LensChoice) {
        state = .starting
        info = ""
        lockInfo = ""
        tooClose = false
        queue.async {
            self.requested = mode
            if self.device == nil && self.lens == nil {
                let (pick, why) = LensSurvey.pick(LensSurvey.survey(), choice: choice)
                self.lens = pick
                self.lensWhy = why
            }
            guard let lens = self.lens, let type = lens.kind.deviceType,
                  let device = self.device ?? AVCaptureDevice.default(type, for: .video, position: .back) else {
                return self.publish { $0.state = .unavailable("這台裝置沒有後鏡頭（模擬器沒有相機）。請用「從相簿選」。") }
            }
            switch AVCaptureDevice.authorizationStatus(for: .video) {
            case .authorized:
                self.configure(device, mode)
            case .notDetermined:
                AVCaptureDevice.requestAccess(for: .video) { ok in
                    if ok {
                        self.queue.async { if let m = self.requested { self.configure(device, m) } }
                    } else {
                        self.publish { $0.state = .denied }
                    }
                }
            default:
                self.publish { $0.state = .denied }
            }
        }
    }

    func stop() {
        queue.async {
            self.requested = nil
            if self.movieOutput.isRecording { self.movieOutput.stopRecording() }
            if self.session.isRunning { self.session.stopRunning() }
        }
    }

    // MARK: 設定

    private func configure(_ device: AVCaptureDevice, _ mode: Mode) {
        // 換模式時先停下來再設定：48MP 的尺寸要在 startRunning 之前設好（Apple 文件的建議），不然要重整個管線
        if session.isRunning && configured != mode { session.stopRunning() }
        session.beginConfiguration()
        if self.device == nil {
            guard let input = try? AVCaptureDeviceInput(device: device), session.canAddInput(input) else {
                session.commitConfiguration()
                publish { $0.state = .unavailable("相機打不開。關掉其他正在用相機的 app 再試一次。") }
                return
            }
            session.addInput(input)
            self.device = device
            watchFocus(device)
            errorWatch = NotificationCenter.default.addObserver(forName: AVCaptureSession.runtimeErrorNotification, object: session, queue: nil) { [weak self] note in
                self?.queue.async { self?.runtimeError(note) }
            }
        }
        session.outputs.forEach { session.removeOutput($0) }
        var text = ""
        var width: Double?
        let minFocus = device.minimumFocusDistance       // 公釐；-1 = 手機沒有回報
        let name = lens?.kind.title ?? "鏡頭"
        baseMeta = [
            "lens": lens?.kind.rawValue ?? "?", "lens_reason": lensWhy, "min_focus_mm": minFocus,
            "focus_margin": CameraController.focusMargin,
        ]
        if minFocus > 0 { baseMeta["working_mm"] = Double(minFocus) * CameraController.focusMargin }

        switch mode {
        case .photo:
            guard session.canSetSessionPreset(.photo) else { return fail("相機不能拍照") }
            session.sessionPreset = .photo               // 只有 .photo 這個 preset 給得出 24/48MP
            guard session.canAddOutput(photoOutput) else { return fail("相機不能拍照") }
            session.addOutput(photoOutput)
            photoOutput.maxPhotoQualityPrioritization = .quality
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
                let fov = device.activeFormat.videoFieldOfView
                baseMeta["fov_deg"] = fov
                baseMeta["sensor_photo"] = [best.width, best.height]
                if let f = CameraController.cardFraction(fov: fov, minFocusMM: minFocus) {
                    photoFraction = f
                    width = f * long * 63 / 88 / short
                    let pxPerMM = f * long / 88               // 卡片放滿黃框時，照片上 1 mm 有幾個像素
                    let m = CameraController.cropMargin
                    let saved = Int(min(long, f * long * (1 + 2 * CameraController.cropMarginEnds)) * min(short, f * long * (63.0 / 88 + 2 * m)) / 1_000_000)
                    text += String(format: "。存檔只留黃框和四周（約 %dMP，原像素、不縮放）· 卡片約 %.0f px/mm", saved, pxPerMM)
                    baseMeta["expected_px_per_mm"] = pxPerMM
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
            if let format = CameraController.sweepFormat(device), (try? device.lockForConfiguration()) != nil {
                device.activeFormat = format             // session 會自動變成 inputPriority，不會再改回去
                device.activeVideoMinFrameDuration = CMTime(value: 1, timescale: 60)
                device.activeVideoMaxFrameDuration = CMTime(value: 1, timescale: 60)
                // 影片 HDR 預設會自己打開，它的色調對應會隨畫面內容一格一格變，掃光的亮度就不能比了
                if format.isVideoHDRSupported {
                    device.automaticallyAdjustsVideoHDREnabled = false
                    device.isVideoHDREnabled = false
                }
                device.unlockForConfiguration()
            } else if session.canSetSessionPreset(CameraController.sweep4K ? .hd4K3840x2160 : .hd1920x1080) {
                session.sessionPreset = CameraController.sweep4K ? .hd4K3840x2160 : .hd1920x1080
            }
            session.commitConfiguration()
            if !device.isVideoHDREnabled && device.activeColorSpace != .HLG_BT2020 { hdr = "影片 HDR 關" }

            // 同一個距離（卡片放滿照片的黃框）下，卡片在影片裡太小：用 videoZoomFactor（感光元件裁切）放大到卡片寬度佔畫面約 7 成
            let format = device.activeFormat
            let d = CMVideoFormatDescriptionGetDimensions(format.formatDescription)
            var zoom = 1.0
            let lossless = Double(format.videoZoomFactorUpscaleThreshold)
            if let natural = CameraController.cardFraction(fov: format.videoFieldOfView, minFocusMM: minFocus) {
                let naturalWidth = natural * 63 / 88 * Double(max(d.width, d.height)) / Double(min(d.width, d.height))
                // 只用感光元件裁切（不損畫質的上限）以內的放大；超過的部分是數位放大，不會多出細節，回報的 px/mm 就會灌水
                let wanted = max(CameraController.sweepCardWidthFill / naturalWidth, 1)
                zoom = min(wanted, Double(format.videoMaxZoomFactor), max(lossless, 1))
                width = naturalWidth * zoom
                videoMeta["expected_px_per_mm"] = naturalWidth * zoom * Double(min(d.width, d.height)) / 63
                videoMeta["zoom_wanted"] = wanted
                videoMeta["card_width_fill"] = naturalWidth * zoom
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
            if fps < 60 { text += "。這支手機沒有 1080p 60fps，現在是 \(fps)fps。" }
            videoMeta.merge(["zoom": zoom, "zoom_lossless_limit": lossless, "fov_deg": format.videoFieldOfView,
                             "video": [d.width, d.height], "fps": fps, "codec": codec, "hdr_off": hdr == "影片 HDR 關"]) { $1 }
        }

        let distance = minFocus > 0
            ? String(format: "手機離卡片大約 %.0f 公分", Double(minFocus) * CameraController.focusMargin / 10)
            : "手機沒有回報這顆鏡頭的最近對焦距離；畫面糊掉就拿遠一點"
        let focusNote = minFocus > 0 ? String(format: "（%@最近能對焦約 %.0f 公分）", name, Double(minFocus) / 10) : ""
        configured = mode
        guard requested != nil else { return }           // 設定到一半畫面已經關了：不要把相機打開
        if !session.isRunning { session.startRunning() }
        publish {
            $0.info = text
            $0.distance = distance + focusNote
            $0.cardWidth = width
            $0.state = .ready
        }
    }

    private func fail(_ message: String) {
        session.commitConfiguration()
        publish { $0.state = .unavailable(message) }
    }

    private func runtimeError(_ note: Notification) {
        let error = note.userInfo?[AVCaptureSessionErrorKey] as? AVError
        if error?.code == .mediaServicesWereReset, requested != nil {
            session.startRunning()
        } else {
            publish { $0.state = .unavailable("相機出錯了。關閉這一頁再開一次，或用「從相簿選」。") }
        }
    }

    /// 卡片（長邊 88 mm）在「最近對焦距離 × focusMargin」時佔畫面長邊的比例。距離和視角都是手機回報的，沒有寫死的數字。
    /// 不設下限：黃框要和真的卡片一樣大，裁切才對得上。
    static func cardFraction(fov: Float, minFocusMM: Int) -> Double? {
        guard minFocusMM > 0, fov > 1, fov < 179 else { return nil }
        let longSideMM = 2 * Double(minFocusMM) * focusMargin * tan(Double(fov) / 2 * .pi / 180)
        return min(88 / longSideMM, 1)
    }

    /// sweepSize（1920×1080，或 4K）、給得出 60fps 的格式。有 8-bit（420v）的就只從裡面挑（不要 10-bit HDR），
    /// 再挑感光元件像素最多（不損畫質的裁切倍率最大）、視角最寬的那一個。
    static func sweepFormat(_ device: AVCaptureDevice) -> AVCaptureDevice.Format? {
        let ok = device.formats.filter { f in
            let d = CMVideoFormatDescriptionGetDimensions(f.formatDescription)
            return d.width == sweepSize.width && d.height == sweepSize.height && f.videoSupportedFrameRateRanges.contains { $0.minFrameRate <= 60 && $0.maxFrameRate >= 60 }
        }
        let eightBit = ok.filter { CMFormatDescriptionGetMediaSubType($0.formatDescription) == kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange }
        return (eightBit.isEmpty ? ok : eightBit).max { a, b in
            (a.videoZoomFactorUpscaleThreshold, a.videoFieldOfView) < (b.videoZoomFactorUpscaleThreshold, b.videoFieldOfView)
        }
    }

    private func setPortrait(_ connection: AVCaptureConnection?) {
        if let connection, connection.isVideoRotationAngleSupported(90) { connection.videoRotationAngle = 90 }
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
        let applied = DispatchGroup()
        var locked: [String] = []
        if device.isFocusModeSupported(.locked) && device.isLockingFocusWithCustomLensPositionSupported {
            applied.enter()
            device.setFocusModeLocked(lensPosition: device.lensPosition) { _ in applied.leave() }
            locked.append("對焦")
        } else if device.isFocusModeSupported(.locked) {
            device.focusMode = .locked
            locked.append("對焦")
        }
        if device.isExposureModeSupported(.custom) {
            let f = device.activeFormat
            let duration = CMTimeClampToRange(device.exposureDuration, range: CMTimeRange(start: f.minExposureDuration, end: f.maxExposureDuration))
            let iso = min(max(device.iso, f.minISO), f.maxISO)
            applied.enter()
            device.setExposureModeCustom(duration: duration, iso: iso) { _ in applied.leave() }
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
            applied.enter()
            device.setWhiteBalanceModeLocked(with: g) { _ in applied.leave() }
            locked.append("白平衡")
        }
        device.unlockForConfiguration()
        let inForce = applied.wait(timeout: .now() + 1) == .success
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

    /// 按一下快門：對焦 → 最多拍 3 張 → 量清晰度 → 只留最清楚的那一張，其他刪掉 → 裁成黃框 + 四周留邊。
    /// 手機不能指定鏡片位置、或包圍拍到一半出錯時，就用已經拍到的（至少自動對焦那一張）。
    func capturePhoto(_ done: @escaping (Result<Captured, Error>) -> Void) {
        busy = true
        let pressed = Date()
        queue.async {
            self.finish = done
            guard let device = self.device else {
                return self.deliver(.failure(PlainError(text: "相機還沒準備好，關閉這一頁再開一次")))
            }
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
            if let f = self.photoFraction { meta["actual_px_per_mm"] = f * Double(shots[best].long) / 88 }

            // 裁成黃框 + 四周留邊（原像素，不縮放）。裁不成就留整張，並且說出來
            var url = shots[best].url
            if let f = self.photoFraction {
                self.publish { $0.progress = "裁切、存檔中…" }
                if let out = PhotoCrop.crop(url, cardLong: f, margin: CameraController.cropMargin, marginEnds: CameraController.cropMarginEnds) {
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
                                           warning: warn.isEmpty ? nil : warn.joined(separator: "。"), meta: meta)))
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
        queue.async {
            self.finish = done
            guard let device = self.device else {
                return self.deliver(.failure(PlainError(text: "相機還沒準備好，關閉這一頁再開一次")))
            }
            let locked = self.lockEverything(device)
            self.videoMeta.merge(["iso": Double(device.iso), "exposure_s": device.exposureDuration.seconds, "locked": locked]) { $1 }
            self.publish { $0.lockInfo = locked }
            self.movieOutput.startRecording(to: CameraController.temp("mov"), recordingDelegate: self)
        }
    }

    func stopRecording() {
        queue.async {
            if self.movieOutput.isRecording { self.movieOutput.stopRecording() }
        }
    }

    func fileOutput(_ output: AVCaptureFileOutput, didStartRecordingTo fileURL: URL, from connections: [AVCaptureConnection]) {
        publish { $0.recordingSince = Date() }
    }

    func fileOutput(_ output: AVCaptureFileOutput, didFinishRecordingTo outputFileURL: URL, from connections: [AVCaptureConnection], error: Error?) {
        // 錄滿 5 秒自己停也會帶一個 error 進來，但檔案是好的
        let good = error == nil || ((error as NSError?)?.userInfo[AVErrorRecordingSuccessfullyFinishedKey] as? Bool) == true
        let seconds = output.recordedDuration.seconds
        queue.async {
            if let device = self.device { self.autoEverything(device, zoom: Double(device.videoZoomFactor)) }
            self.publish { $0.recordingSince = nil }
            if good {
                let meta = self.baseMeta.merging(self.videoMeta) { $1 }.merging(["seconds": seconds]) { $1 }
                self.deliver(.success(Captured(url: outputFileURL, note: self.videoNote + String(format: " · %.1f 秒", seconds), meta: meta)))
            } else {
                try? FileManager.default.removeItem(at: outputFileURL)
                self.deliver(.failure(error ?? CocoaError(.fileWriteUnknown)))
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
