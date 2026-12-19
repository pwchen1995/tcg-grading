import AVFoundation
import Foundation
import ImageIO

/// 一張卡要交的四個檔案，順序就是拍攝順序。rawValue 是伺服器的欄位名稱。
enum Slot: String, CaseIterable, Identifiable {
    case front
    case frontSweep = "front_sweep"
    case back
    case backSweep = "back_sweep"

    var id: String { rawValue }
    var isVideo: Bool { self == .frontSweep || self == .backSweep }
    /// 同一面的照片那一格
    var photo: Slot { self == .front || self == .frontSweep ? .front : .back }

    var title: String {
        switch self {
        case .front: return "正面照片"
        case .frontSweep: return "正面掃光影片"
        case .back: return "背面照片"
        case .backSweep: return "背面掃光影片"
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

    /// 把拍好（或從相簿複製出來）的暫存檔搬進來，換掉這一格原來的檔案。
    func put(_ slot: Slot, from tmp: URL, note: String? = nil) throws {
        let ext = tmp.pathExtension.isEmpty ? (slot.isVideo ? "mov" : "jpg") : tmp.pathExtension.lowercased()
        let dst = folder.appendingPathComponent(slot.rawValue + "." + ext)
        deleteFile(slot)
        try FileManager.default.moveItem(at: tmp, to: dst)
        files[slot] = dst
        origin[slot] = note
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
    func finished() {
        Slot.allCases.forEach(deleteFile)
        memo.current = nil
        saveMemo()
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

    private func deleteFile(_ slot: Slot) {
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
            guard let facts = await Draft.videoFacts(url), files[slot] == url else { return }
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
    nonisolated static func videoFacts(_ url: URL) async -> (text: String, warning: String?)? {
        let asset = AVURLAsset(url: url)
        guard let track = try? await asset.loadTracks(withMediaType: .video).first,
              let (size, fps, transform) = try? await track.load(.naturalSize, .nominalFrameRate, .preferredTransform),
              let duration = try? await asset.load(.duration) else { return nil }
        let shown = size.applying(transform)
        let w = Int(abs(shown.width).rounded()), h = Int(abs(shown.height).rounded())
        let seconds = duration.seconds
        let text = String(format: "%d × %d · %.0ffps · %.1f 秒", w, h, fps, seconds)
        var warn: [String] = []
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
