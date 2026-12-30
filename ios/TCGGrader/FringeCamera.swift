import AVFoundation
import Foundation

/// 條紋掃描的前鏡頭：60fps 裡像素最多的格式、防手震關、鏡像關、影片 HDR 關、Center Stage 關。
/// 用 AVCaptureVideoDataOutput + AVAssetWriter 自己寫檔，才拿得到每一格的時間（換成主機時鐘，和畫條紋用的同一個時鐘）。
/// 畫面像素是感光元件原本的方向：不旋轉、不鏡像、檔案也不帶旋轉標記。
/// 控制（對焦、鎖定）在 queue 上做，影像在 videoQueue 上收；錄影狀態只在 videoQueue 上讀寫。
final class FringeCamera: NSObject, AVCaptureVideoDataOutputSampleBufferDelegate {
    let session = AVCaptureSession()
    private let queue = DispatchQueue(label: "tcg.fringe.control")
    private let videoQueue = DispatchQueue(label: "tcg.fringe.video")
    private let output = AVCaptureVideoDataOutput()
    private var device: AVCaptureDevice?
    private var ready = false
    /// 相機的設定和鎖住的數值（拍攝紀錄的 camera 那一塊和一些附註）
    private(set) var info: [String: Any] = [:]

    // 只在 videoQueue 上用
    private var writer: AVAssetWriter?
    private var input: AVAssetWriterInput?
    private var recording = false
    private var firstPTS: CMTime?
    private var frames = 0
    private var skipped = 0                // writer 來不及收、沒寫進去的格數
    private var late = 0                   // 相機自己丟掉的格數
    private var onFirstFrame: ((Double) -> Void)?
    private var onDone: ((Result<(URL, [String: Any]), Error>) -> Void)?
    /// 錄影中整片白那幾段（FringeSpec.flats）每一格亮部（99 百分位）的最大值和格數：看反光有沒有過曝
    private var flatP99: Double?
    private var flatFrames = 0
    /// 鎖定後量亮度用：從 after 這個時間起的 need 格，各算一次亮部（99 百分位）
    private var meter: (after: CMTime, need: Int, values: [Double], done: ([Double]) -> Void)?

    // MARK: 準備

    /// 問權限、設定、startRunning；對焦、曝光、白平衡先連續自動（曝光補償 −1 EV）。done 在主執行緒回報錯誤（nil = 好了）。
    func prepare(_ done: @escaping (String?) -> Void) {
        let asked = ProcessInfo.processInfo.systemUptime
        queue.async {
            let finish: (String?) -> Void = { m in DispatchQueue.main.async { done(m) } }
            let log: (String) -> Void = { how in
                TimingLog.write("camera", ["mode": "fringe", "how": how, "ms": TimingLog.ms(since: asked), "running": self.session.isRunning, "thermal": TimingLog.thermal])
            }
            if self.ready {
                let how = self.session.isRunning ? "reused" : "restarted"
                if !self.session.isRunning { self.session.startRunning() }     // 停過的（例如中斷以後）：不打開的話等不到畫面
                log(how)
                return finish(nil)
            }
            guard let device = LensSurvey.frontDevice() else {
                return finish("這台裝置沒有前鏡頭（模擬器沒有相機）")
            }
            switch AVCaptureDevice.authorizationStatus(for: .video) {
            case .authorized:
                finish(self.configure(device))
                log("configured")
            case .notDetermined:
                AVCaptureDevice.requestAccess(for: .video) { ok in
                    self.queue.async { finish(ok ? self.configure(device) : "沒有相機權限：到「設定 > TCG 預評」把相機打開") }
                }
            default:
                finish("沒有相機權限：到「設定 > TCG 預評」把相機打開")
            }
        }
    }

    private func configure(_ device: AVCaptureDevice) -> String? {
        // Center Stage 會自己裁切、跟著移動畫面：一定要關
        AVCaptureDevice.centerStageControlMode = .app
        AVCaptureDevice.isCenterStageEnabled = false
        guard let format = LensSurvey.bestFrontVideoFormat(device) else { return "前鏡頭沒有 60fps 的格式" }
        session.beginConfiguration()
        session.automaticallyConfiguresApplicationAudioSession = false   // 不錄聲音，也不要動到倒數的語音
        guard let input = try? AVCaptureDeviceInput(device: device), session.canAddInput(input), session.canAddOutput(output) else {
            session.commitConfiguration()
            return "前鏡頭打不開。關掉其他正在用相機的 app 再試一次。"
        }
        session.addInput(input)
        session.addOutput(output)
        let subtype = CMFormatDescriptionGetMediaSubType(format.formatDescription)
        if output.availableVideoPixelFormatTypes.contains(subtype) {
            output.videoSettings = [kCVPixelBufferPixelFormatTypeKey as String: subtype]
        }
        output.alwaysDiscardsLateVideoFrames = false
        output.setSampleBufferDelegate(self, queue: videoQueue)

        var hdrOff = true
        var colorSpace = "default"
        if (try? device.lockForConfiguration()) != nil {
            device.activeFormat = format                 // session 會自己變成 inputPriority
            device.activeVideoMinFrameDuration = CMTime(value: 1, timescale: 60)
            device.activeVideoMaxFrameDuration = CMTime(value: 1, timescale: 60)
            if format.isVideoHDRSupported {
                device.automaticallyAdjustsVideoHDREnabled = false
                device.isVideoHDREnabled = false
            }
            if format.supportedColorSpaces.contains(.sRGB) {
                device.activeColorSpace = .sRGB
                colorSpace = "sRGB"
            }
            hdrOff = !device.isVideoHDREnabled && device.activeColorSpace != .HLG_BT2020
            device.unlockForConfiguration()
        }
        if let c = output.connection(with: .video) {
            if c.isVideoStabilizationSupported { c.preferredVideoStabilizationMode = .off }
            if c.isVideoMirroringSupported {
                c.automaticallyAdjustsVideoMirroring = false
                c.isVideoMirrored = false
            }
        }
        session.commitConfiguration()
        session.startRunning()
        self.device = device
        auto(device)
        let d = CMVideoFormatDescriptionGetDimensions(format.formatDescription)
        info = [
            "fov_deg": Double(format.videoFieldOfView),
            "format": [Int(d.width), Int(d.height)],
            "fps": 60,
            "min_focus_mm": device.minimumFocusDistance,
            "pixel_format": String(format: "%c%c%c%c", (subtype >> 24) & 255, (subtype >> 16) & 255, (subtype >> 8) & 255, subtype & 255),
            "hdr_off": hdrOff,
            "color_space": colorSpace,
            "stabilization": "off",
            "mirrored": false,
            "center_stage": device.isCenterStageActive,
            "portrait_effect": device.isPortraitEffectActive,
            "studio_light": device.isStudioLightActive,
            "geometric_distortion_correction": device.isGeometricDistortionCorrectionSupported && device.isGeometricDistortionCorrectionEnabled,
            "orientation": "raw sensor buffers: not rotated, not mirrored, no rotation tag",
        ]
        ready = true
        return nil
    }

    /// 對焦、曝光、白平衡連續自動；測光點在畫面中間，曝光補償 −1 EV（白螢幕的反光很亮，先往暗的方向留空間）。
    /// 鎖住之後還會再量一次亮部、過曝就往下調（stepDown）。
    private func auto(_ device: AVCaptureDevice) {
        guard (try? device.lockForConfiguration()) != nil else { return }
        if device.isFocusModeSupported(.continuousAutoFocus) { device.focusMode = .continuousAutoFocus }
        if device.isExposurePointOfInterestSupported { device.exposurePointOfInterest = CGPoint(x: 0.5, y: 0.5) }
        if device.isExposureModeSupported(.continuousAutoExposure) { device.exposureMode = .continuousAutoExposure }   // 設了測光點要再設一次模式才生效
        if device.isWhiteBalanceModeSupported(.continuousAutoWhiteBalance) { device.whiteBalanceMode = .continuousAutoWhiteBalance }
        device.setExposureTargetBias(max(FringeSpec.exposureBiasEV, device.minExposureTargetBias), completionHandler: nil)
        device.unlockForConfiguration()
    }

    // MARK: 鎖定、錄影

    /// 對準中間自動對焦一次再鎖住鏡片位置 → 在整片白上等 0.4 秒 → 鎖曝光和白平衡 → 量亮部、過曝就調暗 → 開始寫檔。
    /// 第一格到的時候 firstFrame(主機時間) 馬上在 videoQueue 上呼叫（條紋要立刻照它對時間，不能等主執行緒）；錄滿 8 秒自己停，done 在主執行緒回報。
    func lockAndRecord(firstFrame: @escaping @Sendable (Double) -> Void, done: @escaping (Result<(URL, [String: Any]), Error>) -> Void) {
        queue.async {
            guard let device = self.device else {
                return DispatchQueue.main.async { done(.failure(PlainError(text: "相機還沒準備好"))) }
            }
            self.focusOnce(device)
            usleep(useconds_t(FringeSpec.settleSeconds * 1_000_000))
            let sync = self.lockExposure(device)
            self.stepDown(device, after: sync)
            do {
                let url = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString + ".mov")
                let writer = try AVAssetWriter(outputURL: url, fileType: .mov)
                var codec: AVVideoCodecType = self.output.availableVideoCodecTypesForAssetWriter(writingTo: .mov).contains(.hevc) ? .hevc : .h264
                var settings = self.output.recommendedVideoSettings(forVideoCodecType: codec, assetWriterOutputFileType: .mov)
                if settings == nil {                      // 沒有建議值就退回 H.264（沒有設定會寫成未壓縮的檔）
                    codec = .h264
                    settings = self.output.recommendedVideoSettings(forVideoCodecType: .h264, assetWriterOutputFileType: .mov)
                }
                guard settings != nil else { throw PlainError(text: "這支手機給不出影片的壓縮設定") }
                let input = AVAssetWriterInput(mediaType: .video, outputSettings: settings)
                input.expectsMediaDataInRealTime = true
                guard writer.canAdd(input) else { throw PlainError(text: "影片檔開不出來") }
                writer.add(input)
                guard writer.startWriting() else { throw writer.error ?? PlainError(text: "影片檔開不出來") }
                self.info["codec"] = codec == .hevc ? "HEVC" : "H.264"
                self.videoQueue.async {
                    if let stale = self.writer {               // 保險：上一次沒收乾淨的檔案不要留著
                        stale.cancelWriting()
                        try? FileManager.default.removeItem(at: stale.outputURL)
                    }
                    self.writer = writer
                    self.input = input
                    self.firstPTS = nil
                    (self.frames, self.skipped, self.late) = (0, 0, 0)
                    (self.flatP99, self.flatFrames) = (nil, 0)
                    self.onFirstFrame = firstFrame
                    self.onDone = done
                    self.recording = true
                }
            } catch {
                DispatchQueue.main.async { done(.failure(error)) }
            }
        }
    }

    private func focusOnce(_ device: AVCaptureDevice) {
        guard (try? device.lockForConfiguration()) != nil else { return }
        if device.isFocusPointOfInterestSupported { device.focusPointOfInterest = CGPoint(x: 0.5, y: 0.5) }
        let canAuto = device.isFocusModeSupported(.autoFocus)
        if canAuto { device.focusMode = .autoFocus }
        device.unlockForConfiguration()
        if canAuto {
            usleep(100_000)                               // 讓它開始動
            let deadline = Date().addingTimeInterval(1.2)
            while device.isAdjustingFocus && Date() < deadline { usleep(30_000) }
        }
        guard (try? device.lockForConfiguration()) != nil else { return }
        if device.isLockingFocusWithCustomLensPositionSupported {
            device.setFocusModeLocked(lensPosition: device.lensPosition, completionHandler: nil)
        } else if device.isFocusModeSupported(.locked) {
            device.focusMode = .locked
        }
        device.unlockForConfiguration()
        info["lens_position"] = Double(device.lensPosition)
    }

    /// 把自動曝光（−1 EV）停下來的亮度原樣鎖住，但快門改成 1/120 秒、用 ISO 補回來：
    /// 比較不會被手移動拖糊，又夠長，蓋得過 OLED 螢幕調光的閃爍（約 480 Hz 時是 4 個週期）。ISO 不夠才放寬快門。
    /// 回傳新曝光開始生效的那一格的時間（之後的畫面才是鎖住的亮度）。
    private func lockExposure(_ device: AVCaptureDevice) -> CMTime {
        guard (try? device.lockForConfiguration()) != nil else { return .invalid }
        var sync = CMTime.invalid
        let f = device.activeFormat
        var waits: [DispatchSemaphore] = []                // 每一項自己一個，見 CameraController.lockEverything
        let lightness = device.exposureDuration.seconds * Double(device.iso)
        let maxD = min(f.maxExposureDuration.seconds, 1.0 / 60), minD = f.minExposureDuration.seconds
        var d = min(max(1.0 / 120, minD), maxD)
        var iso = lightness / d
        if iso > Double(f.maxISO) { d = min(lightness / Double(f.maxISO), maxD); iso = lightness / d }
        if iso < Double(f.minISO) { d = max(lightness / Double(f.minISO), minD); iso = lightness / d }
        iso = min(max(iso, Double(f.minISO)), Double(f.maxISO))
        if device.isExposureModeSupported(.custom), lightness > 0 {
            let done = DispatchSemaphore(value: 0)
            waits.append(done)
            device.setExposureModeCustom(duration: CMTime(seconds: d, preferredTimescale: 1_000_000), iso: Float(iso)) { t in sync = t; done.signal() }
        } else if device.isExposureModeSupported(.locked) {
            device.exposureMode = .locked
        }
        if device.isWhiteBalanceModeSupported(.locked) {
            var g = device.deviceWhiteBalanceGains            // 增益一定要在 1 到上限之間，不然會當掉
            let top = device.maxWhiteBalanceGain
            g.redGain = min(max(g.redGain, 1), top)
            g.greenGain = min(max(g.greenGain, 1), top)
            g.blueGain = min(max(g.blueGain, 1), top)
            let done = DispatchSemaphore(value: 0)
            waits.append(done)
            device.setWhiteBalanceModeLocked(with: g) { _ in done.signal() }
            info["wb_gains"] = [Double(g.redGain), Double(g.greenGain), Double(g.blueGain)]
        }
        device.unlockForConfiguration()
        let limit = DispatchTime.now() + 1
        let inForce = waits.allSatisfy { $0.wait(timeout: limit) == .success }
        info["iso"] = Double(device.iso)
        info["exposure_s"] = device.exposureDuration.seconds
        info["exposure_bias_ev"] = Double(device.exposureTargetBias)
        info["locked_in_time"] = inForce
        return inForce ? sync : .invalid
    }

    /// 鎖住以後量整個畫面的亮部（99 百分位，0 = 黑、1 = 最亮的編碼值）：超過 0.90 就把曝光往下調再量，最多 5 次。
    /// 先降 ISO，ISO 到底才縮短快門（最短 1/480 秒，再短 OLED 螢幕調光的閃爍會變成亮暗條）。只往暗的方向調。
    private func stepDown(_ device: AVCaptureDevice, after first: CMTime) {
        var after = first
        var steps = 0
        var p99 = measure(after: after)
        info["flat_p99_at_lock"] = p99 ?? NSNull()
        let f = device.activeFormat
        while let p = p99, p > 0.90, steps < 5, device.isExposureModeSupported(.custom) {
            let factor = p >= 0.98 ? 0.5 : max(0.5, 0.85 / p)     // 已經頂到最亮時看不出超過多少：一次減一級
            let want = device.exposureDuration.seconds * Double(device.iso) * factor
            var d = device.exposureDuration.seconds
            var iso = want / d
            if iso < Double(f.minISO) {
                iso = Double(f.minISO)
                d = max(want / iso, max(f.minExposureDuration.seconds, 1.0 / 480))
            }
            if abs(d - device.exposureDuration.seconds) < 1e-6 && abs(iso - Double(device.iso)) < 0.5 { break }   // 已經到底了
            guard (try? device.lockForConfiguration()) != nil else { break }
            let wait = DispatchSemaphore(value: 0)
            var sync = CMTime.invalid
            device.setExposureModeCustom(duration: CMTime(seconds: d, preferredTimescale: 1_000_000), iso: Float(iso)) { t in sync = t; wait.signal() }
            device.unlockForConfiguration()
            guard wait.wait(timeout: .now() + 0.5) == .success else { break }
            after = sync
            steps += 1
            p99 = measure(after: after)
        }
        info["exposure_steps_down"] = steps
        info["flat_p99_locked"] = p99 ?? NSNull()
        info["iso"] = Double(device.iso)
        info["exposure_s"] = device.exposureDuration.seconds
    }

    /// 控制 queue 上：等 after 之後的 3 格，回傳裡面最亮的那一格的亮部（99 百分位）。量不到（格式讀不了、等太久）是 nil。
    private func measure(after: CMTime) -> Double? {
        let wait = DispatchSemaphore(value: 0)
        var out: [Double] = []
        videoQueue.async {
            self.meter = (after, 3, [], { v in out = v; wait.signal() })
        }
        guard wait.wait(timeout: .now() + 0.5) == .success else {
            videoQueue.sync { self.meter = nil }
            return nil
        }
        return out.max()
    }

    /// 亮度那一層（Y）的 99 百分位，換成 0–1（影片範圍 16–235 / 64–940 換成 0–1，可能略超過 1）。
    /// 每 8 個像素取 1 個（4K 一格約 13 萬個點）。讀不了的像素格式回傳 nil。
    static func lumaP99(_ pb: CVPixelBuffer) -> Double? {
        let type = CVPixelBufferGetPixelFormatType(pb)
        let (wide, lo, hi): (Bool, Double, Double)
        switch type {
        case kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange: (wide, lo, hi) = (false, 16, 235)
        case kCVPixelFormatType_420YpCbCr8BiPlanarFullRange: (wide, lo, hi) = (false, 0, 255)
        case kCVPixelFormatType_420YpCbCr10BiPlanarVideoRange: (wide, lo, hi) = (true, 64, 940)
        case kCVPixelFormatType_420YpCbCr10BiPlanarFullRange: (wide, lo, hi) = (true, 0, 1023)
        default: return nil
        }
        guard CVPixelBufferLockBaseAddress(pb, .readOnly) == kCVReturnSuccess else { return nil }
        defer { CVPixelBufferUnlockBaseAddress(pb, .readOnly) }
        guard let base = CVPixelBufferGetBaseAddressOfPlane(pb, 0) else { return nil }
        let w = CVPixelBufferGetWidthOfPlane(pb, 0), h = CVPixelBufferGetHeightOfPlane(pb, 0)
        let row = CVPixelBufferGetBytesPerRowOfPlane(pb, 0)
        var hist = [Int](repeating: 0, count: 1024)
        var n = 0
        for y in stride(from: 0, to: h, by: 8) {
            let line = base + y * row
            for x in stride(from: 0, to: w, by: 8) {
                let v = wide ? Int(line.load(fromByteOffset: x * 2, as: UInt16.self) >> 6)   // 10 bit 放在 16 bit 的高位
                             : Int(line.load(fromByteOffset: x, as: UInt8.self))
                hist[v] += 1
                n += 1
            }
        }
        guard n > 0 else { return nil }
        var seen = 0
        for (v, c) in hist.enumerated() {
            seen += c
            if seen * 100 >= n * 99 { return (Double(v) - lo) / (hi - lo) }
        }
        return 1
    }

    func captureOutput(_ output: AVCaptureOutput, didOutput sample: CMSampleBuffer, from connection: AVCaptureConnection) {
        if !recording, var m = meter {
            let pts = CMSampleBufferGetPresentationTimeStamp(sample)
            if !m.after.isValid || CMTimeCompare(pts, m.after) >= 0 {
                guard let pb = CMSampleBufferGetImageBuffer(sample), let p = FringeCamera.lumaP99(pb) else {
                    meter = nil
                    return m.done([])
                }
                m.values.append(p)
                if m.values.count >= m.need {
                    meter = nil
                    m.done(m.values)
                } else {
                    meter = m
                }
            }
            return
        }
        guard recording, let writer, let input else { return }
        let pts = CMSampleBufferGetPresentationTimeStamp(sample)
        guard writer.status == .writing else { return finish(endAt: pts) }     // 寫檔已經失敗（例如空間滿了）：不要再碰它
        if firstPTS == nil {
            firstPTS = pts
            writer.startSession(atSourceTime: pts)
            // 這一格的時間換成主機時鐘（CACurrentMediaTime 用的同一個），條紋就照這個時間對齊
            let clock = session.synchronizationClock ?? CMClockGetHostTimeClock()
            let host = CMSyncConvertTime(pts, from: clock, to: CMClockGetHostTimeClock()).seconds
            info["t_video_start"] = host
            onFirstFrame?(host)
        }
        let rel = (pts - firstPTS!).seconds
        if rel >= FringeSpec.recordSeconds {
            finish(endAt: pts)
            return
        }
        if FringeSpec.flats.contains(where: { rel >= $0.t0 && rel < $0.t1 }),
           let pb = CMSampleBufferGetImageBuffer(sample), let p = FringeCamera.lumaP99(pb) {
            flatP99 = max(flatP99 ?? 0, p)
            flatFrames += 1
        }
        if input.isReadyForMoreMediaData, input.append(sample) { frames += 1 } else { skipped += 1 }
    }

    func captureOutput(_ output: AVCaptureOutput, didDrop sample: CMSampleBuffer, from connection: AVCaptureConnection) {
        if recording && firstPTS != nil { late += 1 }
    }

    /// videoQueue 上：停止寫檔、交出檔案。
    private func finish(endAt pts: CMTime) {
        guard recording, let writer, let input else { return }
        recording = false
        let done = onDone
        defer {
            self.writer = nil
            self.input = nil
            onDone = nil
            onFirstFrame = nil
        }
        guard writer.status == .writing else {               // 失敗以後再叫它收尾，AVFoundation 會丟 exception
            let error = writer.error ?? PlainError(text: "影片沒存成功")
            writer.cancelWriting()
            try? FileManager.default.removeItem(at: writer.outputURL)
            return DispatchQueue.main.async { done?(.failure(error)) }
        }
        input.markAsFinished()
        writer.endSession(atSourceTime: pts)
        var meta = info
        meta["frames"] = frames
        meta["frames_not_written"] = skipped
        meta["frames_dropped_by_camera"] = late
        meta["flat_p99_recorded"] = flatP99 ?? NSNull()
        meta["flat_p99_frames"] = flatFrames
        writer.finishWriting {
            DispatchQueue.main.async {
                if writer.status == .completed {
                    done?(.success((writer.outputURL, meta)))
                } else {
                    try? FileManager.default.removeItem(at: writer.outputURL)
                    done?(.failure(writer.error ?? PlainError(text: "影片沒存成功")))
                }
            }
        }
    }

    /// 這一次（或上一次）相機給了幾格：寫進檔案的、來不及寫的、相機自己丟掉的
    func counts(_ done: @escaping (Int, Int, Int) -> Void) {
        videoQueue.async { done(self.frames, self.skipped, self.late) }
    }

    /// 中途放棄（被打斷、關掉畫面）：不交檔案，暫存檔刪掉。
    /// 先排到控制 queue 上：如果 lockAndRecord 還在對焦／等曝光，要等它把「開始錄」排進 videoQueue 之後，
    /// 這裡的收尾才排進去，所以一定是收尾在後，不會被它又打開錄影。
    func abort() {
        queue.async {
            self.videoQueue.async {
                self.recording = false
                self.onDone = nil
                self.onFirstFrame = nil
                self.meter = nil
                if let w = self.writer {
                    w.cancelWriting()
                    try? FileManager.default.removeItem(at: w.outputURL)
                }
                self.writer = nil
                self.input = nil
            }
            if let device = self.device { self.auto(device) }
        }
    }

    /// 回到自動（重拍前）
    func reset() {
        queue.async { if let device = self.device { self.auto(device) } }
    }

    func stop() {
        abort()
        queue.async {
            if self.session.isRunning { self.session.stopRunning() }
            self.ready = false
            self.session.beginConfiguration()
            self.session.inputs.forEach { self.session.removeInput($0) }
            self.session.outputs.forEach { self.session.removeOutput($0) }
            self.session.commitConfiguration()
            self.device = nil
        }
    }
}
