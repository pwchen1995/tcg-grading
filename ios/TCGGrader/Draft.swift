import AVFoundation
import Foundation
import ImageIO

/// 一張卡要交的檔案。前四個是一般的四步（順序就是拍攝順序），後兩個是「條紋掃描（實驗）」。rawValue 是伺服器的欄位名稱。
/// 上傳順序 = allCases 的順序，所以條紋影片排最後：Mac 不收它們時，其他檔案已經傳完了。
enum Slot: String, CaseIterable, Identifiable {
    case front
    case frontSweep = "front_sweep"
    case back
    case backSweep = "back_sweep"
    case frontFringe = "front_fringe"
    case backFringe = "back_fringe"

    /// 一般的四步拍攝流程（「照順序拍」、第幾步共幾步），不含實驗的條紋掃描
    static let steps: [Slot] = [.front, .frontSweep, .back, .backSweep]

    var id: String { rawValue }
    var isVideo: Bool { self != .front && self != .back }
    var isFringe: Bool { self == .frontFringe || self == .backFringe }
    /// 同一面的照片那一格
    var photo: Slot { self == .front || self == .frontSweep || self == .frontFringe ? .front : .back }

    var title: String {
        switch self {
        case .front: return "正面照片"
        case .frontSweep: return "正面掃光影片"
        case .back: return "背面照片"
        case .backSweep: return "背面掃光影片"
        case .frontFringe: return "正面條紋掃描（實驗）"
        case .backFringe: return "背面條紋掃描（實驗）"
        }
    }
}

/// Mac 上已經開好的那一筆掃描：在哪一台、編號、哪幾格已經傳過去了。
struct ServerScan: Codable, Equatable {
    var base: String
    var id: String
    var sent: Set<String> = []
}

/// 上傳的進度要記在手機上，關掉 app、退出上傳頁再進來，都接著用 Mac 上同一筆，不會多開一筆空的。
struct UploadMemo: Codable {
    var current: ServerScan?
    /// 不要了的那幾筆（例如傳過去的檔案後來在手機上刪了），下次連得到 Mac 時請它刪掉
    var discard: [ServerScan] = []
}

/// 還沒上傳的檔案。存在 app 自己的資料夾裡，關掉 app 再開還在；上傳成功或按「全部清掉」才刪。
@MainActor
final class Draft: ObservableObject {
    /// 和 phone_server.py 的上限一樣，太大的先在手機上擋下來
    static let maxPhotoBytes = 80 * 1_048_576
    static let maxVideoBytes = 400 * 1_048_576

    @Published private(set) var files: [Slot: URL] = [:]
    @Published private(set) var notes: [Slot: String] = [:]
    /// 黃字提醒，例如影片太長、不是 60fps、檔案超過 Mac 的上限
    @Published private(set) var warnings: [Slot: String] = [:]
    @Published private(set) var memo = UploadMemo()
    private var origin: [Slot: String] = [:]          // 「從相簿選的」「手機實際給了 48MP」這種說明
    private let folder: URL
    private var memoFile: URL { folder.appendingPathComponent("upload.json") }

    init(folder: URL? = nil) {
        var folder = folder ?? FileManager.default.urls(for: .applicationSupportDirectory, in: .userDomainMask)[0]
            .appendingPathComponent("Draft", isDirectory: true)
        try? FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
        var noBackup = URLResourceValues()
        noBackup.isExcludedFromBackup = true             // 還沒上傳的原檔不進 iCloud 備份
        try? folder.setResourceValues(noBackup)
        self.folder = folder
        if let data = try? Data(contentsOf: memoFile), let m = try? JSONDecoder().decode(UploadMemo.self, from: data) {
            memo = m
        }
        let found = (try? FileManager.default.contentsOfDirectory(at: folder, includingPropertiesForKeys: nil)) ?? []
        for url in found {
            if let slot = Slot(rawValue: url.deletingPathExtension().lastPathComponent) {
                files[slot] = url
                describe(slot)
            }
        }
    }

    /// 拍攝紀錄（Captured.meta）存在這一格旁邊，上傳時一起送給 Mac
    private func metaFile(_ slot: Slot) -> URL { folder.appendingPathComponent("meta-" + slot.rawValue + ".json") }

    /// tcggrader://capture?card=<編號> 帶進來的卡片編號（沒有就是 nil），放進拍攝紀錄
    var card: String?

    /// 把拍好（或從相簿複製出來）的暫存檔搬進來，換掉這一格原來的檔案。
    func put(_ slot: Slot, from tmp: URL, note: String? = nil, meta: [String: Any] = [:]) throws {
        let ext = tmp.pathExtension.isEmpty ? (slot.isVideo ? "mov" : "jpg") : tmp.pathExtension.lowercased()
        let dst = folder.appendingPathComponent(slot.rawValue + "." + ext)
        deleteFile(slot)
        try FileManager.default.moveItem(at: tmp, to: dst)
        files[slot] = dst
        origin[slot] = note
        if !meta.isEmpty, JSONSerialization.isValidJSONObject(meta),
           let data = try? JSONSerialization.data(withJSONObject: meta) {
            try? data.write(to: metaFile(slot))
        }
        // Mac 上那一格是舊檔：重傳這一格就會換掉（伺服器同一格重傳會覆蓋），不用開新的一筆
        memo.current?.sent.remove(slot.rawValue)
        saveMemo()
        describe(slot)
    }

    func remove(_ slot: Slot) {
        deleteFile(slot)
        if memo.current?.sent.contains(slot.rawValue) == true {
            // 這個檔案已經在 Mac 上了，只刪手機這份的話 Mac 那一筆會多一個檔案：整筆放棄，下次重開一筆
            discardCurrent()
        }
    }

    /// 「全部清掉」：手機上的檔案刪掉，Mac 上那一筆沒算過的也請它刪掉。
    func clear() {
        Slot.allCases.forEach(deleteFile)
        discardCurrent()
    }

    /// 上傳成功、Mac 開始算了：手機這份可以刪，Mac 上那一筆要留著。
    /// keep：Mac 不收、略過的條紋影片不刪，搬到「檔案」app 看得到的資料夾（見 keepForLab），回傳實際留下來的檔名。
    @discardableResult
    func finished(keep: Set<Slot> = []) -> [String] {
        let scan = memo.current?.id
        var kept: [String] = []
        for slot in Slot.allCases where keep.contains(slot) {
            if let name = keepForLab(slot, scan: scan) { kept.append(name) }
        }
        Slot.allCases.forEach(deleteFile)
        memo.current = nil
        saveMemo()
        return kept
    }

    /// 「檔案」app →「我的 iPhone」→「TCG 預評」→「條紋影片」
    nonisolated static let labFolderName = "條紋影片"

    /// 把這一格的影片和拍攝紀錄搬到 Documents/條紋影片/，檔名帶日期、Mac 上那一筆的編號、欄位，
    /// 例如 20261220-0130-<編號>-front_fringe.mov ＋ 同名 .json（拍攝紀錄，多了 scan_id）。之後可以 AirDrop 到 Mac 給實驗室用。
    /// 不放回草稿：下一張卡上傳時不會被當成那張卡的檔案。
    private func keepForLab(_ slot: Slot, scan: String?) -> String? {
        guard let file = files[slot],
              let docs = FileManager.default.urls(for: .documentDirectory, in: .userDomainMask).first else { return nil }
        let dir = docs.appendingPathComponent(Draft.labFolderName, isDirectory: true)
        try? FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        let stamp = DateFormatter()
        stamp.locale = Locale(identifier: "en_US_POSIX")
        stamp.dateFormat = "yyyyMMdd-HHmmss"
        let base = [stamp.string(from: Date()), scan, slot.rawValue].compactMap { $0 }.joined(separator: "-")
        let video = dir.appendingPathComponent(base + "." + file.pathExtension)
        do { try FileManager.default.moveItem(at: file, to: video) } catch { return nil }
        var meta: [String: Any] = [:]
        if let data = try? Data(contentsOf: metaFile(slot)), let j = try? JSONSerialization.jsonObject(with: data) as? [String: Any] { meta = j }
        meta["scan_id"] = scan ?? NSNull()
        meta["slot"] = slot.rawValue
        meta["device_model"] = BuildStamp.deviceModel
        meta["app_build"] = BuildStamp.id
        if let card { meta["card"] = card }
        if JSONSerialization.isValidJSONObject(meta), let data = try? JSONSerialization.data(withJSONObject: meta, options: [.prettyPrinted, .sortedKeys]) {
            try? data.write(to: dir.appendingPathComponent(base + ".json"))
        }
        return video.lastPathComponent
    }

    // MARK: Mac 上那一筆

    func began(_ scan: ServerScan) {
        memo.current = scan
        saveMemo()
    }

    func markSent(_ slot: Slot) {
        memo.current?.sent.insert(slot.rawValue)
        saveMemo()
    }

    func discardCurrent() {
        if let c = memo.current { memo.discard.append(c) }
        memo.current = nil
        saveMemo()
    }

    /// Mac 上已經沒有這一筆（刪掉了，或伺服器換了資料夾）：直接忘掉，不用請它刪。
    func forget(_ scan: ServerScan) {
        if memo.current == scan { memo.current = nil }
        memo.discard.removeAll { $0 == scan }
        saveMemo()
    }

    private func saveMemo() {
        if let data = try? JSONEncoder().encode(memo) { try? data.write(to: memoFile, options: .atomic) }
    }

    /// 要送給 Mac 的拍攝紀錄：每一格一份（從相簿選的沒有），加上手機型號和 app 版本。沒有位置、沒有名字。
    func captureMeta() -> [String: Any] {
        var shots: [String: Any] = [:]
        for slot in Slot.allCases where files[slot] != nil {
            if let data = try? Data(contentsOf: metaFile(slot)), let j = try? JSONSerialization.jsonObject(with: data) {
                shots[slot.rawValue] = j
            }
        }
        var meta: [String: Any] = ["device_model": BuildStamp.deviceModel, "app_build": BuildStamp.id,
                                   "app_build_date": BuildStamp.date, "shots": shots]
        if let card { meta["card"] = card }
        return meta
    }

    private func deleteFile(_ slot: Slot) {
        try? FileManager.default.removeItem(at: metaFile(slot))
        if let old = files[slot] { try? FileManager.default.removeItem(at: old) }
        files[slot] = nil
        notes[slot] = nil
        warnings[slot] = nil
        origin[slot] = nil
    }

    // MARK: 說明文字

    /// 現在不能上傳的原因；可以上傳時是 nil。規則和網頁版一樣。
    var problem: String? {
        if files[.front] == nil && files[.back] == nil { return "至少要有一張正面或背面的照片" }
        for sweep in [Slot.frontSweep, .backSweep] where files[sweep] != nil && files[sweep.photo] == nil {
            return sweep.title + "有了，但沒有" + sweep.photo.title + "：補一張照片，或刪掉這段影片"
        }
        return nil
    }

    /// 這個檔案超過 Mac 的上限時的說明；沒超過是 nil。
    func tooBig(_ slot: Slot) -> String? {
        guard let url = files[slot], let bytes = Draft.bytes(url) else { return nil }
        let isVideo = Draft.isVideoFile(url)
        let limit = isVideo ? Draft.maxVideoBytes : Draft.maxPhotoBytes
        guard bytes > limit else { return nil }
        return String(format: "檔案太大（%.0f MB），Mac 只收%@最多 %d MB", Double(bytes) / 1_048_576, isVideo ? "影片" : "照片", limit / 1_048_576)
    }

    /// 先寫出檔案大小和照片尺寸；影片的解析度、fps、秒數要另外讀，讀到再補上。
    private func describe(_ slot: Slot) {
        guard let url = files[slot] else { return }
        notes[slot] = [origin[slot], Draft.basicFacts(url)].compactMap { $0 }.joined(separator: " · ")
        warnings[slot] = tooBig(slot)
        guard Draft.isVideoFile(url) else { return }
        Task {
            guard let facts = await Draft.videoFacts(url, fringe: slot.isFringe), files[slot] == url else { return }
            notes[slot] = [origin[slot], facts.text, Draft.sizeText(url)].compactMap { $0 }.joined(separator: " · ")
            let w = [tooBig(slot), facts.warning].compactMap { $0 }
            warnings[slot] = w.isEmpty ? nil : w.joined(separator: "。")
        }
    }

    nonisolated static func isVideoFile(_ url: URL) -> Bool {
        ["mov", "mp4", "m4v"].contains(url.pathExtension.lowercased())
    }

    nonisolated static func bytes(_ url: URL) -> Int? {
        try? url.resourceValues(forKeys: [.fileSizeKey]).fileSize
    }

    nonisolated static func sizeText(_ url: URL) -> String? {
        bytes(url).map { String(format: "%.1f MB", Double($0) / 1_048_576) }
    }

    /// 「4032 × 3024（12MP）· 3.1 MB」：從檔案本身讀出來的，不是猜的。
    nonisolated static func basicFacts(_ url: URL) -> String {
        var parts: [String] = []
        if isVideoFile(url) {
            parts.append("影片")
        } else if let (w, h) = pixelSize(url) {
            parts.append("\(w) × \(h)（\(megapixels(w, h))MP）")
        }
        if let size = sizeText(url) { parts.append(size) }
        return parts.joined(separator: " · ")
    }

    /// 影片的「1080 × 1920 · 60fps · 5.0 秒」，和跟 Mac 那邊調的條件（1080p、60fps、3–5 秒）不合的地方。
    /// 條紋掃描（fringe）用前鏡頭最高解析度錄 8 秒：只看 fps 和秒數。
    nonisolated static func videoFacts(_ url: URL, fringe: Bool = false) async -> (text: String, warning: String?)? {
        let asset = AVURLAsset(url: url)
        guard let track = try? await asset.loadTracks(withMediaType: .video).first,
              let (size, fps, transform) = try? await track.load(.naturalSize, .nominalFrameRate, .preferredTransform),
              let duration = try? await asset.load(.duration) else { return nil }
        let shown = size.applying(transform)
        let w = Int(abs(shown.width).rounded()), h = Int(abs(shown.height).rounded())
        let seconds = duration.seconds
        let text = String(format: "%d × %d · %.0ffps · %.1f 秒", w, h, fps, seconds)
        var warn: [String] = []
        if fringe {
            if fps < 50 { warn.append(String(format: "只有 %.0ffps（條紋掃描要 60fps）", fps)) }
            if seconds < FringeSpec.recordSeconds - 0.5 { warn.append(String(format: "只有 %.1f 秒（要 8 秒）", seconds)) }
            return (text, warn.isEmpty ? nil : "這段影片" + warn.joined(separator: "、"))
        }
        if min(w, h) != 1080 { warn.append("不是 1080p") }
        if fps < 50 { warn.append(String(format: "只有 %.0ffps（Mac 是照 60fps 調的）", fps)) }
        if seconds > 6 { warn.append(String(format: "有 %.0f 秒，比 3–5 秒長很多", seconds)) }
        return (text, warn.isEmpty ? nil : "這段影片" + warn.joined(separator: "、"))
    }

    /// 8064 × 6048 = 48.8 百萬像素，一般叫 48MP，所以無條件捨去。
    nonisolated static func megapixels(_ w: Int, _ h: Int) -> Int {
        w * h / 1_000_000
    }

    nonisolated static func pixelSize(_ url: URL) -> (Int, Int)? {
        guard let src = CGImageSourceCreateWithURL(url as CFURL, nil),
              let p = CGImageSourceCopyPropertiesAtIndex(src, 0, nil) as? [CFString: Any],
              let w = p[kCGImagePropertyPixelWidth] as? Int, let h = p[kCGImagePropertyPixelHeight] as? Int else { return nil }
        return (w, h)
    }
}
