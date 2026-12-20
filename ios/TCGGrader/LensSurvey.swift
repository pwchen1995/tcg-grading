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

/// 一顆後鏡頭量到的數字：全部是手機自己回報的，沒有寫死的鏡頭規格。
struct LensReport: Identifiable {
    let kind: LensChoice
    let minFocusMM: Int                 // -1 = 手機沒有回報
    let fov: Float                      // 最大照片那個格式的水平視角（感光元件長邊），度
    let maxPhoto: CMVideoDimensions
    var id: String { kind.rawValue }

    /// 卡片放滿黃框時手機離卡片多遠 = 最近對焦距離 × focusMargin（公釐）
    var workingMM: Double? { minFocusMM > 0 ? Double(minFocusMM) * CameraController.focusMargin : nil }

    /// 在 workingMM 時，卡片平面上 1 mm 在這顆鏡頭的最大照片裡有幾個像素
    var pxPerMM: Double? {
        guard let d = workingMM, fov > 1, fov < 179 else { return nil }
        let field = 2 * d * tan(Double(fov) / 2 * .pi / 180)
        return Double(max(maxPhoto.width, maxPhoto.height)) / field
    }
}

enum LensSurvey {
    /// 超廣角只有在「只有它超過這個 px/mm」而且工作距離夠遠時才用
    static let ultraMinPxPerMM = 30.0
    static let ultraMinWorkingMM = 80.0

    /// 量每一顆後鏡頭。會讀 device.formats，不要在主執行緒呼叫。
    static func survey() -> [LensReport] {
        [LensChoice.wide, .tele, .ultra].compactMap { kind in
            guard let type = kind.deviceType,
                  let device = AVCaptureDevice.default(type, for: .video, position: .back) else { return nil }
            var best: (dims: CMVideoDimensions, fov: Float)?
            for f in device.formats {
                for d in f.supportedMaxPhotoDimensions {
                    let area = Int(d.width) * Int(d.height)
                    if best.map({ area > Int($0.dims.width) * Int($0.dims.height) }) ?? true {
                        best = (d, f.videoFieldOfView)
                    }
                }
            }
            guard let best else { return nil }
            return LensReport(kind: kind, minFocusMM: device.minimumFocusDistance, fov: best.fov, maxPhoto: best.dims)
        }
    }

    /// 挑鏡頭。自動：主鏡頭和望遠之中，對得到焦時 px/mm 最高的那顆（望遠從比較遠的地方拍，也沒有手機自己的影子和倒影）；
    /// 超廣角只有在「只有它超過 30 px/mm」而且工作距離至少 8 公分時才用。回傳挑到的鏡頭和一句為什麼。
    static func pick(_ reports: [LensReport], choice: LensChoice) -> (LensReport?, String) {
        if choice != .auto {
            if let r = reports.first(where: { $0.kind == choice }) { return (r, "設定裡指定用\(choice.title)") }
            let (r, why) = pick(reports, choice: .auto)
            return (r, "這支手機沒有\(choice.title)，改用自動：" + why)
        }
        let main = reports.filter { $0.kind == .wide || $0.kind == .tele }
        let best = main.filter { $0.pxPerMM != nil }.max { $0.pxPerMM! < $1.pxPerMM! }
        if let u = reports.first(where: { $0.kind == .ultra }), let px = u.pxPerMM, px > ultraMinPxPerMM,
           let d = u.workingMM, d >= ultraMinWorkingMM, main.allSatisfy({ ($0.pxPerMM ?? 0) <= ultraMinPxPerMM }) {
            return (u, "只有超廣角超過 30 px/mm，工作距離也夠遠")
        }
        if let best { return (best, "主鏡頭和望遠之中 px/mm 最高的") }
        if let w = reports.first(where: { $0.kind == .wide }) { return (w, "手機沒有回報對焦距離，用主鏡頭") }
        return (reports.first, "只有這一顆")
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
