import AVFoundation
import Foundation
import MachO

/// 設定裡「用哪顆鏡頭」：自動 = 照下面 LensSurvey.pick 的規則挑。
enum LensChoice: String, CaseIterable, Identifiable {
    case auto, wide, tele, ultra
    static let key = "lensChoice"

    var id: String { rawValue }
    var title: String {
        switch self {
        case .auto: return "自動"
        case .wide: return "主鏡頭"
        case .tele: return "望遠"
        case .ultra: return "超廣角"
        }
    }
    var deviceType: AVCaptureDevice.DeviceType? {
        switch self {
        case .auto: return nil
        case .wide: return .builtInWideAngleCamera
        case .tele: return .builtInTelephotoCamera
        case .ultra: return .builtInUltraWideCamera
        }
    }
}

/// 一顆後鏡頭量到的數字：全部是手機自己回報的，沒有寫死的鏡頭規格。怎麼拿、拿多遠、會有幾 px/mm 由 LensPlan 算。
struct LensReport: Identifiable {
    let kind: LensChoice
    let minFocusMM: Int                 // -1 = 手機沒有回報
    let fov: Float                      // 最大照片那個格式的水平視角（感光元件長邊），度
    let maxPhoto: CMVideoDimensions
    /// 同一個格式、變形校正打開後的水平視角（超廣角會小一點）。nil = 這顆鏡頭沒有變形校正
    var fovCorrected: Float? = nil
    /// 這顆鏡頭所有格式給得出的照片尺寸（去掉重複），寫進拍攝紀錄
    var photoSizes: [CMVideoDimensions] = []
    /// 給得出 60fps 的 8-bit 影片格式（每個尺寸留一個：不損畫質的裁切倍率最大的那個）
    var videoFormats: [LensPlan.VideoFormat] = []
    var id: String { kind.rawValue }

    /// 照片用的視角：有變形校正就用校正後的（拍照時會打開）
    var photoFOV: Double { Double(fovCorrected ?? fov) }

    /// 照片的計畫：手機拿多遠、卡片會有幾 px/mm（LensPlan.photo）
    var plan: LensPlan.Photo? {
        LensPlan.photo(fovDeg: photoFOV, minFocusMM: minFocusMM, longPx: Int(max(maxPhoto.width, maxPhoto.height)),
                       shortPx: Int(min(maxPhoto.width, maxPhoto.height)), sharpShare: LensPlan.sharpShare(ultraWide: kind == .ultra))
    }
    /// 卡片放滿黃框時手機離卡片多遠（公釐）
    var workingMM: Double? { plan?.distanceMM }
    /// 在 workingMM 時，卡片平面上 1 mm 在這顆鏡頭的最大照片裡有幾個像素
    var pxPerMM: Double? { plan?.pxPerMM }

    /// 掃光影片的計畫：60fps 格式裡卡片像素最多的那一個
    var videoPlan: LensPlan.Video? {
        LensPlan.video(videoFormats, minFocusMM: minFocusMM, sharpShare: LensPlan.sharpShare(ultraWide: kind == .ultra))
    }
}

enum LensSurvey {
    /// 鏡頭不會變：整個 app 只量一次（拍照和設定共用）。第一次會讀 device.formats，不要在主執行緒拿
    static let back = survey()
    static let frontReport = front()

    /// 量每一顆後鏡頭。會讀 device.formats，不要在主執行緒呼叫。
    static func survey() -> [LensReport] {
        [LensChoice.wide, .tele, .ultra].compactMap { kind in
            guard let type = kind.deviceType,
                  let device = AVCaptureDevice.default(type, for: .video, position: .back) else { return nil }
            var best: (dims: CMVideoDimensions, format: AVCaptureDevice.Format)?
            var sizes: [CMVideoDimensions] = []
            var videos: [LensPlan.VideoFormat] = []
            let corrects = device.isGeometricDistortionCorrectionSupported
            for f in device.formats {
                for d in f.supportedMaxPhotoDimensions {
                    if !sizes.contains(where: { $0.width == d.width && $0.height == d.height }) { sizes.append(d) }
                    let area = Int(d.width) * Int(d.height)
                    if best.map({ area > Int($0.dims.width) * Int($0.dims.height) }) ?? true { best = (d, f) }
                }
                if let v = videoFormat(f, corrected: corrects) {
                    if let i = videos.firstIndex(where: { $0.width == v.width && $0.height == v.height }) {
                        if v.losslessZoom > videos[i].losslessZoom { videos[i] = v }
                    } else {
                        videos.append(v)
                    }
                }
            }
            guard let best else { return nil }
            let fovC = corrects ? best.format.geometricDistortionCorrectedVideoFieldOfView : nil
            return LensReport(kind: kind, minFocusMM: device.minimumFocusDistance, fov: best.format.videoFieldOfView, maxPhoto: best.dims,
                              fovCorrected: fovC.flatMap { $0 > 1 ? $0 : nil }, photoSizes: sizes, videoFormats: videos)
        }
    }

    /// 掃光影片可以用的格式：給得出 60fps、8-bit（10-bit 多半是 HDR，亮度會一格一格變）
    static func videoFormat(_ f: AVCaptureDevice.Format, corrected: Bool) -> LensPlan.VideoFormat? {
        guard f.videoSupportedFrameRateRanges.contains(where: { $0.minFrameRate <= 60 && $0.maxFrameRate >= 60 }) else { return nil }
        let sub = CMFormatDescriptionGetMediaSubType(f.formatDescription)
        guard sub == kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange || sub == kCVPixelFormatType_420YpCbCr8BiPlanarFullRange else { return nil }
        let d = CMVideoFormatDescriptionGetDimensions(f.formatDescription)
        let fov = corrected && f.geometricDistortionCorrectedVideoFieldOfView > 1 ? f.geometricDistortionCorrectedVideoFieldOfView : f.videoFieldOfView
        return LensPlan.VideoFormat(width: Int(d.width), height: Int(d.height), fovDeg: Double(fov),
                                    losslessZoom: Double(f.videoZoomFactorUpscaleThreshold), maxZoom: Double(f.videoMaxZoomFactor))
    }

    /// 照片用哪顆。自動：每一顆都用 LensPlan 算出「對得到焦、放得下、卡片在清楚的範圍、不擋光」時的 px/mm，挑最高的
    /// （超廣角可以近拍，這支手機上應該是它）。回傳挑到的鏡頭和一句為什麼。
    static func pick(_ reports: [LensReport], choice: LensChoice) -> (LensReport?, String) {
        if choice != .auto {
            if let r = reports.first(where: { $0.kind == choice }) { return (r, "設定裡指定用\(choice.title)") }
            let (r, why) = pick(reports, choice: .auto)
            return (r, "這支手機沒有\(choice.title)，改用自動：" + why)
        }
        let planned = reports.filter { $0.plan != nil }
        if let best = planned.max(by: { $0.plan!.pxPerMM < $1.plan!.pxPerMM }), let p = best.plan {
            var why = String(format: "%@ px/mm 最高（%.0f，手機離卡片 %.1f 公分，距離由%@決定）", best.kind.title, p.pxPerMM, p.distanceMM / 10, p.limit.text)
            if p.pxPerMM < LensPlan.targetPhotoPxPerMM {
                why += String(format: "。這支手機最多只到 %.0f px/mm，比目標 %.0f 低", p.pxPerMM, LensPlan.targetPhotoPxPerMM)
            }
            return (best, why)
        }
        if let w = reports.first(where: { $0.kind == .wide }) { return (w, "手機沒有回報對焦距離，用主鏡頭") }
        return (reports.first, "只有這一顆")
    }

    /// 掃光影片用哪顆：60fps 裡卡片像素最多的；差不到 5% 挑手機離卡片比較遠的（比較不擋燈光）。設定裡指定的鏡頭照用。
    static func pickVideo(_ reports: [LensReport], choice: LensChoice) -> (LensReport?, String) {
        if choice != .auto, let r = reports.first(where: { $0.kind == choice }) { return (r, "設定裡指定用\(choice.title)") }
        guard let i = LensPlan.pickVideo(reports.map(\.videoPlan)), let v = reports[i].videoPlan else {
            return pick(reports, choice: .auto)
        }
        return (reports[i], String(format: "%@ 影片 px/mm 最高（%d × %d · %.0f px/mm，手機離卡片 %.1f 公分）",
                                   reports[i].kind.title, v.format.width, v.format.height, v.pxPerMM, v.distanceMM / 10))
    }

    /// 整張鏡頭表（拍攝紀錄 lens_survey）：每一顆的最近對焦、視角、照片尺寸、60fps 影片格式、在它自己的距離會有幾 px/mm、
    /// 有沒有被選、為什麼。下一次實機測試看上傳的紀錄就知道手機回報了什麼，不用截圖。
    static func table(_ reports: [LensReport], photo: LensChoice?, video: LensChoice?) -> [[String: Any]] {
        let topPhoto = reports.compactMap(\.pxPerMM).max()
        return reports.map { r in
            var row: [String: Any] = [
                "lens": r.kind.rawValue, "min_focus_mm": r.minFocusMM, "fov_deg": Double(r.fov),
                "max_photo": [Int(r.maxPhoto.width), Int(r.maxPhoto.height)],
                "photo_sizes": r.photoSizes.map { [Int($0.width), Int($0.height)] },
                "video_60fps": r.videoFormats.map { ["size": [$0.width, $0.height], "fov_deg": $0.fovDeg, "lossless_zoom": $0.losslessZoom] },
                "sharp_share": LensPlan.sharpShare(ultraWide: r.kind == .ultra),
                "chosen_photo": r.kind == photo, "chosen_video": r.kind == video,
            ]
            if let c = r.fovCorrected { row["fov_corrected_deg"] = Double(c) }
            if let p = r.plan {
                row["photo_plan"] = ["distance_mm": p.distanceMM, "px_per_mm": p.pxPerMM, "card_fraction": p.cardFraction, "limit": p.limit.rawValue]
            }
            if let v = r.videoPlan {
                row["video_plan"] = ["size": [v.format.width, v.format.height], "distance_mm": v.distanceMM, "zoom": v.zoom,
                                     "card_width_fill": v.widthFill, "px_per_mm": v.pxPerMM, "limit": v.limit.rawValue]
            }
            if r.kind == photo {
                row["why"] = "照片用這顆"
            } else if let px = r.pxPerMM, let top = topPhoto {
                row["why"] = String(format: "照片沒用：%.0f px/mm，比最高的 %.0f 低", px, top)
            } else {
                row["why"] = "照片沒用：手機沒有回報最近對焦距離或視角，算不出來"
            }
            return row
        }
    }
}

/// 前鏡頭（條紋掃描用）量到的數字：最近對焦距離、最好的影片格式（60fps 裡像素最多的）和它的視角。
struct FrontCameraReport {
    let minFocusMM: Int                 // -1 = 手機沒有回報
    let fov: Float                      // 那個影片格式的水平視角，度
    let format: CMVideoDimensions
    let fps: Int
}

extension LensSurvey {
    static func frontDevice() -> AVCaptureDevice? {
        AVCaptureDevice.default(.builtInWideAngleCamera, for: .video, position: .front)
    }

    /// 前鏡頭給得出 60fps 的格式裡，像素最多的那一個。有 8-bit（420f／420v）就只從裡面挑（10-bit 多半是 HDR），
    /// 同樣大小先挑 full range（420f，亮暗多一點層次），再挑視角最寬的。
    static func bestFrontVideoFormat(_ device: AVCaptureDevice) -> AVCaptureDevice.Format? {
        let ok = device.formats.filter { f in
            f.videoSupportedFrameRateRanges.contains { $0.minFrameRate <= 60 && $0.maxFrameRate >= 60 }
        }
        func sub(_ f: AVCaptureDevice.Format) -> FourCharCode { CMFormatDescriptionGetMediaSubType(f.formatDescription) }
        let full = kCVPixelFormatType_420YpCbCr8BiPlanarFullRange, video = kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange
        let eight = ok.filter { sub($0) == full || sub($0) == video }
        func key(_ f: AVCaptureDevice.Format) -> (Int, Int, Float) {
            let d = CMVideoFormatDescriptionGetDimensions(f.formatDescription)
            return (Int(d.width) * Int(d.height), sub(f) == full ? 1 : 0, f.videoFieldOfView)
        }
        return (eight.isEmpty ? ok : eight).max { key($0) < key($1) }
    }

    /// 量前鏡頭。會讀 device.formats，不要在主執行緒呼叫。沒有前鏡頭（模擬器）是 nil。
    static func front() -> FrontCameraReport? {
        guard let device = frontDevice(), let f = bestFrontVideoFormat(device) else { return nil }
        let top = f.videoSupportedFrameRateRanges.map(\.maxFrameRate).max() ?? 0
        return FrontCameraReport(minFocusMM: device.minimumFocusDistance, fov: f.videoFieldOfView,
                                 format: CMVideoFormatDescriptionGetDimensions(f.formatDescription), fps: min(60, Int(top)))
    }
}

/// 裝在手機上的是哪一版：程式碼那一個執行檔的 UUID 前 8 碼（每次 build 都不一樣）和它的檔案時間。
enum BuildStamp {
    static let (id, date): (String, String) = {
        var id = "?"
        let header = #dsohandle.assumingMemoryBound(to: mach_header_64.self)
        var p = #dsohandle + MemoryLayout<mach_header_64>.size
        for _ in 0..<header.pointee.ncmds {
            let lc = p.loadUnaligned(as: load_command.self)
            if lc.cmd == UInt32(LC_UUID) {
                let u = p.loadUnaligned(as: uuid_command.self).uuid
                id = withUnsafeBytes(of: u) { $0.prefix(4).map { String(format: "%02x", $0) }.joined() }
                break
            }
            p += Int(lc.cmdsize)
        }
        var date = "?"
        var info = Dl_info()
        if dladdr(#dsohandle, &info) != 0, let name = info.dli_fname,
           let when = (try? FileManager.default.attributesOfItem(atPath: String(cString: name)))?[.modificationDate] as? Date {
            let f = DateFormatter()
            f.dateFormat = "yyyy-MM-dd HH:mm"
            date = f.string(from: when)
        }
        return (id, date)
    }()

    static var text: String { "版本 \(date) · \(id)" }

    /// 例如 "iPhone18,2"（型號代碼，不是使用者取的手機名稱）
    static var deviceModel: String {
        var u = utsname()
        uname(&u)
        return withUnsafeBytes(of: u.machine) { String(decoding: $0.prefix { $0 != 0 }, as: UTF8.self) }
    }
}
