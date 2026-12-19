import AVFoundation
import CoreGraphics

/// 拍好的一個檔案（在暫存資料夾裡）和一句說明。
struct Captured {
    let url: URL
    let note: String
}

/// 相機：只用後面的主鏡頭這一顆實體鏡頭（不用會自己換鏡頭的「三鏡頭」虛擬裝置）。
/// 照片：.photo preset、這顆鏡頭給得出的最大尺寸、品質優先、HEIC。
/// 掃光影片：1080p 60fps、H.264、不錄聲音、影片 HDR 關掉；開始錄之前鎖住對焦、曝光、白平衡，5 秒自己停。
/// 除了 @Published 的東西（只在主執行緒改），其他狀態都只在 queue 上讀寫。
final class CameraController: NSObject, ObservableObject, AVCapturePhotoCaptureDelegate, AVCaptureFileOutputRecordingDelegate {
    enum Mode { case photo, video }

    enum State: Equatable {
        case starting, ready, denied
        case unavailable(String)
    }

    static let sweepSeconds = 5.0
    /// Mac 的掃光流程是照「1080p 影片裡卡片約 14 px/mm」調的（tcg_grader/sweep.py）：88 mm × 14 ÷ 1920 px
    static let sweepCardFraction = 88.0 * 14.0 / 1920.0
    /// 框比「最近對焦距離」再遠 10%，留一點餘裕
    static let focusMargin = 1.1

    @Published private(set) var state: State = .starting
    @Published private(set) var info = ""            // 這一步實際會拍成什麼
    @Published private(set) var focusInfo = ""       // 最近對焦距離
    @Published private(set) var lockInfo = ""        // 錄影時鎖住了什麼
    @Published private(set) var guideFraction = 0.6  // 卡片框的高度佔畫面長邊的比例
    @Published private(set) var tooClose = false
    @Published private(set) var busy = false
    @Published private(set) var recordingSince: Date?

    let session = AVCaptureSession()
    private let queue = DispatchQueue(label: "tcg.camera")
    private var device: AVCaptureDevice?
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
    private var videoNote = ""

    deinit {
        focusTimer?.cancel()
        if let errorWatch { NotificationCenter.default.removeObserver(errorWatch) }
    }

    // MARK: 開關

    func start(_ mode: Mode) {
        state = .starting
        info = ""
        lockInfo = ""
        tooClose = false
        guard let device = AVCaptureDevice.default(.builtInWideAngleCamera, for: .video, position: .back) else {
            state = .unavailable("這台裝置沒有後鏡頭（模擬器沒有相機）。請用「從相簿選」。")
            return
        }
        queue.async { self.requested = mode }
        switch AVCaptureDevice.authorizationStatus(for: .video) {
        case .authorized:
            queue.async { self.configure(device, mode) }
        case .notDetermined:
            AVCaptureDevice.requestAccess(for: .video) { ok in
                if ok {
                    self.queue.async { if let m = self.requested { self.configure(device, m) } }
                } else {
                    DispatchQueue.main.async { self.state = .denied }
                }
            }
        default:
            state = .denied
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
        var fraction = 0.6
        let minFocus = device.minimumFocusDistance       // 公釐；-1 = 手機沒有回報

        switch mode {
        case .photo:
            guard session.canSetSessionPreset(.photo) else { return fail("相機不能拍照") }
            session.sessionPreset = .photo               // 只有 .photo 這個 preset 給得出 24/48MP
            guard session.canAddOutput(photoOutput) else { return fail("相機不能拍照") }
            session.addOutput(photoOutput)
            photoOutput.maxPhotoQualityPrioritization = .quality
            session.commitConfiguration()
            autoEverything(device, zoom: 1)

            // 要等 commit 以後 activeFormat 才是 .photo 的那一個；最大尺寸要從它支援的清單裡挑（這時還沒 startRunning）
            let sizes = device.activeFormat.supportedMaxPhotoDimensions
            if let best = sizes.max(by: { Int($0.width) * Int($0.height) < Int($1.width) * Int($1.height) }) {
                photoOutput.maxPhotoDimensions = best
                let mp = Draft.megapixels(Int(best.width), Int(best.height))
                text = "主鏡頭（單顆，不會換鏡頭）· 會拍 \(best.width) × \(best.height)（\(mp)MP）"
                if mp < 40 { text += "。這支手機的主鏡頭在這裡最多只給 \(mp)MP，拿不到 48MP。" }
                if let f = CameraController.cardFraction(fov: device.activeFormat.videoFieldOfView, minFocusMM: minFocus) {
                    fraction = f
                    // 卡片放滿黃框時，照片上 1 mm 有幾個像素（網頁版微距約 32，Mac 習慣約 40）
                    let pxPerMM = f * Double(max(best.width, best.height)) / 88
                    text += String(format: "。卡片放滿黃框時約 %.0f px/mm", pxPerMM)
                }
            }
            photoExt = photoOutput.availablePhotoCodecTypes.contains(.hevc) ? "heic" : "jpg"
            setPortrait(photoOutput.connection(with: .video))

        case .video:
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
            } else if session.canSetSessionPreset(.hd1920x1080) {
                session.sessionPreset = .hd1920x1080
            }
            session.commitConfiguration()
            if !device.isVideoHDREnabled && device.activeColorSpace != .HLG_BT2020 { hdr = "影片 HDR 關" }

            // 鏡頭對得到焦的最近距離下，卡片在 1080p 裡會比 Mac 那邊習慣的小；用不損畫質的裁切（感光元件像素夠）補回來
            let format = device.activeFormat
            var zoom = 1.0
            if let natural = CameraController.cardFraction(fov: format.videoFieldOfView, minFocusMM: minFocus) {
                let lossless = min(Double(format.videoZoomFactorUpscaleThreshold), Double(format.videoMaxZoomFactor))
                zoom = min(max(CameraController.sweepCardFraction / natural, 1), max(lossless, 1))
                fraction = min(natural * zoom, 0.8)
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
            let d = CMVideoFormatDescriptionGetDimensions(format.formatDescription)
            let frame = device.activeVideoMinFrameDuration.seconds
            let fps = frame > 0 ? Int((1 / frame).rounded()) : 0
            videoNote = "\(d.width) × \(d.height) · \(fps)fps · \(codec)"
            text = "主鏡頭 · \(videoNote) · \(hdr) · 不錄聲音" + (zoom > 1.01 ? String(format: " · 裁切放大 %.1f 倍（不損畫質）", zoom) : "")
            if fps < 60 { text += "。這支手機沒有 1080p 60fps，現在是 \(fps)fps。" }
        }

        let focus = minFocus > 0
            ? String(format: "這顆鏡頭最近能對焦約 %.0f 公分（手機回報）。卡片剛好放滿黃框，就是對得到焦的最近距離。", Double(minFocus) / 10)
            : "手機沒有回報這顆鏡頭的最近對焦距離；畫面糊掉就拿遠一點。"
        configured = mode
        guard requested != nil else { return }           // 設定到一半畫面已經關了：不要把相機打開
        if !session.isRunning { session.startRunning() }
        publish {
            $0.info = text
            $0.focusInfo = focus
            $0.guideFraction = fraction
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

    /// 卡片（長邊 88 mm）在「最近對焦距離 × 1.1」時佔畫面長邊的比例。距離和視角都是手機回報的，沒有寫死的數字。
    static func cardFraction(fov: Float, minFocusMM: Int) -> Double? {
        guard minFocusMM > 0, fov > 1, fov < 179 else { return nil }
        let longSideMM = 2 * Double(minFocusMM) * focusMargin * tan(Double(fov) / 2 * .pi / 180)
        return min(max(88 / longSideMM, 0.2), 0.8)
    }

    /// 1920×1080、給得出 60fps 的格式。有 8-bit（420v）的就只從裡面挑（不要 10-bit HDR），
    /// 再挑感光元件像素最多（不損畫質的裁切倍率最大）、視角最寬的那一個。
    static func sweepFormat(_ device: AVCaptureDevice) -> AVCaptureDevice.Format? {
        let ok = device.formats.filter { f in
            let d = CMVideoFormatDescriptionGetDimensions(f.formatDescription)
            return d.width == 1920 && d.height == 1080 && f.videoSupportedFrameRateRanges.contains { $0.minFrameRate <= 60 && $0.maxFrameRate >= 60 }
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

    func capturePhoto(_ done: @escaping (Result<Captured, Error>) -> Void) {
        busy = true
        queue.async {
            self.finish = done
            let settings = self.photoExt == "heic"
                ? AVCapturePhotoSettings(format: [AVVideoCodecKey: AVVideoCodecType.hevc])
                : AVCapturePhotoSettings()
            settings.maxPhotoDimensions = self.photoOutput.maxPhotoDimensions   // 每一張都要設，不設只會拿到 12MP
            settings.photoQualityPrioritization = .quality
            settings.flashMode = .off
            self.photoOutput.capturePhoto(with: settings, delegate: self)
        }
    }

    func photoOutput(_ output: AVCapturePhotoOutput, didFinishProcessingPhoto photo: AVCapturePhoto, error: Error?) {
        queue.async {
            let result: Result<Captured, Error>
            do {
                if let error { throw error }
                guard let data = photo.fileDataRepresentation() else { throw CocoaError(.fileWriteUnknown) }   // HEIC，帶完整 EXIF
                let url = CameraController.temp(self.photoExt)
                try data.write(to: url)
                let d = photo.resolvedSettings.photoDimensions                                               // 手機實際給的，不是我們要求的
                let mp = Draft.megapixels(Int(d.width), Int(d.height))
                result = .success(Captured(url: url, note: mp < 40 ? "手機這次只給了 \(mp)MP" : "手機實際給了 \(mp)MP"))
            } catch {
                result = .failure(error)
            }
            self.deliver(result)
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
                self.deliver(.success(Captured(url: outputFileURL, note: self.videoNote + String(format: " · %.1f 秒", seconds))))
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
