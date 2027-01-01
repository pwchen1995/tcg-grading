import AVFoundation
import Foundation
import ImageIO

/// Mac 上已經開好的那一筆掃描：在哪一台、編號、哪幾格已經傳過去了。
struct ServerScan: Codable, Equatable {
    var base: String
    var id: String
    var sent: Set<String> = []
}

/// 草稿的紀錄，跟著檔案存在手機上。
struct UploadMemo: Codable {
    /// 上一版傳到一半的那一筆（現在上傳都在寄件匣，見 OutboxRecord.scan）：搬進寄件匣時一起帶過去
    var current: ServerScan?
    /// 不要了的那幾筆（例如傳過去的檔案後來在手機上刪了），下次連得到 Mac 時請它刪掉
    var discard: [ServerScan] = []
    /// 草稿裡的檔案是哪一張卡的（tcggrader://capture?card=<編號>；nil = 新的一張）。跟著檔案存，關掉 app 再開還在
    var card: String?
    /// 最後一個檔案拍好了，檢查過就要放進寄件匣（Outbox.finish）
    var finishing: String?
}

/// 正在拍的這一張卡的檔案。存在 app 自己的資料夾裡，關掉 app 再開還在；拍完整個搬進寄件匣（Outbox），按「全部清掉」才刪。
@MainActor
final class Draft: ObservableObject {
    /// 和 phone_server.py 的上限一樣，太大的先在手機上擋下來
    nonisolated static let maxPhotoBytes = 80 * 1_048_576
    nonisolated static let maxVideoBytes = 400 * 1_048_576

    @Published private(set) var files: [Slot: URL] = [:]
    @Published private(set) var notes: [Slot: String] = [:]
    /// 黃字提醒，例如影片太長、不是 60fps、檔案超過 Mac 的上限
    @Published private(set) var warnings: [Slot: String] = [:]
    @Published private(set) var memo = UploadMemo()
    private var origin: [Slot: String] = [:]          // 「從相簿選的」「手機實際給了 48MP」這種說明
    /// 按了快門、還沒放進來的那一張。清掉、放進寄件匣以後就不是這張卡的了
    private(set) var taking: UUID?
    private let folder: URL
    private var memoFile: URL { folder.appendingPathComponent("upload.json") }

    init(folder: URL? = nil) {
        let folder = folder ?? FileManager.default.urls(for: .applicationSupportDirectory, in: .userDomainMask)[0]
            .appendingPathComponent("Draft", isDirectory: true)
        self.folder = folder
        makeFolder()
        if let data = try? Data(contentsOf: memoFile), let m = try? JSONDecoder().decode(UploadMemo.self, from: data) {
            memo = m
        }
        let found = (try? FileManager.default.contentsOfDirectory(at: folder, includingPropertiesForKeys: nil)) ?? []
        func added(_ url: URL) -> Date { (try? url.resourceValues(forKeys: [.addedToDirectoryDateKey]).addedToDirectoryDate) ?? .distantPast }
        for url in found.sorted(by: { added($0) < added($1) }) {
            if let slot = Slot(rawValue: url.deletingPathExtension().lastPathComponent) {
                if let old = files[slot] { try? FileManager.default.removeItem(at: old) }      // put 換到一半被關掉：後來放進來的那一個才算
                files[slot] = url
                describe(slot)
            }
        }
    }

    /// 開 app 時、相機打開以前：清掉暫存資料夾裡沒收走的照片和影片（拍到一半被關掉、沒存成的）。
    /// 只刪名字是 UUID 的檔案（CameraController.temp 那一種）；草稿和寄件匣在別的資料夾，不會碰到
    nonisolated static func clearTemp(_ folder: URL = FileManager.default.temporaryDirectory) {
        let found = (try? FileManager.default.contentsOfDirectory(at: folder, includingPropertiesForKeys: nil)) ?? []
        for url in found where !url.pathExtension.isEmpty && UUID(uuidString: url.deletingPathExtension().lastPathComponent) != nil {
            try? FileManager.default.removeItem(at: url)
        }
    }

    private func makeFolder() {
        var folder = folder
        try? FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
        var noBackup = URLResourceValues()
        noBackup.isExcludedFromBackup = true             // 還沒上傳的原檔不進 iCloud 備份
        try? folder.setResourceValues(noBackup)
    }

    /// 拍攝紀錄（Captured.meta）存在這一格旁邊，上傳時一起送給 Mac
    nonisolated static func metaFile(_ slot: Slot, in folder: URL) -> URL { folder.appendingPathComponent("meta-" + slot.rawValue + ".json") }
    private func metaFile(_ slot: Slot) -> URL { Draft.metaFile(slot, in: folder) }

    /// 草稿是哪一張卡的（沒有就是 nil = 新的一張），放進拍攝紀錄。
    /// 只在草稿是空的、或整個清掉以後才換（HomeShell 用 ScanFlow.resume 決定），不會把別張卡的照片改算成這張的。
    var card: String? { memo.card }

    func start(for card: String?) {
        memo.card = card
        saveMemo()
    }

    /// 最後一步的檔案剛拍好、照片檢查過了，還差影片和檔案大小的檢查就放進寄件匣。記在手機上：這時候離開或 app 被關掉也不會卡在草稿裡
    var finishing: Slot? {
        get { memo.finishing.flatMap(Slot.init(rawValue:)) }
        set {
            memo.finishing = newValue?.rawValue
            saveMemo()
        }
    }

    /// 這一格拍好以後要當場停下來的原因：影片（格數、長度、畫質）和檔案大小。放到背景以後卡片已經收起來了
    func stops(_ slot: Slot) async -> [String] {
        guard let file = files[slot] else { return [] }
        let video = slot.isVideo ? await Draft.videoFacts(file, fringe: slot.isFringe)?.warning : nil
        return [video, Draft.tooBig(file)].compactMap { $0 }
    }

    /// 按下快門：拍好的時候拿這個來問還算不算這張卡的
    func take() -> UUID {
        let id = UUID()
        taking = id
        return id
    }

    /// 那一張拍好（或沒拍成）了。false = 草稿已經換成別張卡，不能放進來
    func took(_ id: UUID) -> Bool {
        guard taking == id else { return false }
        taking = nil
        return true
    }

    /// 把拍好（或從相簿複製出來）的暫存檔搬進來，換掉這一格原來的檔案。
    func put(_ slot: Slot, from tmp: URL, note: String? = nil, meta: [String: Any] = [:]) throws {
        let ext = tmp.pathExtension.isEmpty ? (slot.isVideo ? "mov" : "jpg") : tmp.pathExtension.lowercased()
        let dst = folder.appendingPathComponent(slot.rawValue + "." + ext)
        // 一次改名蓋過去（暫存資料夾在同一個磁碟上）：沒搬成的話，舊的那一個還好好的
        guard rename(tmp.path, dst.path) == 0 else { throw POSIXError(POSIXErrorCode(rawValue: errno) ?? .EIO) }
        if files[slot]?.lastPathComponent == dst.lastPathComponent { files[slot] = nil }     // 同名的舊檔已經蓋掉了，下面不能刪到新的
        deleteFile(slot)
        files[slot] = dst
        origin[slot] = note
        if !meta.isEmpty, JSONSerialization.isValidJSONObject(meta),
           let data = try? JSONSerialization.data(withJSONObject: meta) {
            try? data.write(to: metaFile(slot))
        }
        memo.finishing = nil
        memo.current?.sent.remove(slot.rawValue)         // Mac 上那一格是舊檔：重傳就會換掉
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
        taking = nil
        memo.card = nil
        memo.finishing = nil
        discardCurrent()
    }

    /// 拍完了：整個草稿資料夾搬進寄件匣，變成 <寄件匣>/<編號>/。紀錄先在草稿裡寫好，再一次改名搬過去：
    /// 中間不管在哪裡停掉，不是還完整在草稿裡，就是已經完整在寄件匣裡。
    func putAway(into outbox: URL) throws -> OutboxRecord {
        let record = OutboxRecord(id: UUID().uuidString, created: Date(), card: card,
                                  files: Dictionary(uniqueKeysWithValues: files.map { ($0.key.rawValue, $0.value.lastPathComponent) }),
                                  scan: memo.current)
        try JSONSerialization.data(withJSONObject: captureMeta()).write(to: folder.appendingPathComponent("capture.json"), options: .atomic)
        try JSONEncoder().encode(record).write(to: folder.appendingPathComponent("record.json"), options: .atomic)
        try FileManager.default.moveItem(at: folder, to: outbox.appendingPathComponent(record.id, isDirectory: true))
        files = [:]
        notes = [:]
        warnings = [:]
        origin = [:]
        taking = nil
        makeFolder()
        memo = UploadMemo(discard: memo.discard)
        saveMemo()
        return record
    }

    /// 「檔案」app →「我的 iPhone」→「TCG 預評」→「條紋影片」
    nonisolated static let labFolderName = "條紋影片"

    /// 把這一格的影片和拍攝紀錄搬到 Documents/條紋影片/，檔名帶日期、Mac 上那一筆的編號、欄位，
    /// 例如 20261220-0130-<編號>-front_fringe.mov ＋ 同名 .json（拍攝紀錄，多了 scan_id）。之後可以 AirDrop 到 Mac 給實驗室用。
    nonisolated static func keepForLab(_ slot: Slot, file: URL, meta metaFile: URL, card: String?, scan: String?) {
        guard let docs = FileManager.default.urls(for: .documentDirectory, in: .userDomainMask).first else { return }
        let dir = docs.appendingPathComponent(Draft.labFolderName, isDirectory: true)
        try? FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        let stamp = DateFormatter()
        stamp.locale = Locale(identifier: "en_US_POSIX")
        stamp.dateFormat = "yyyyMMdd-HHmmss"
        let base = [stamp.string(from: Date()), scan, slot.rawValue].compactMap { $0 }.joined(separator: "-")
        let video = dir.appendingPathComponent(base + "." + file.pathExtension)
        do { try FileManager.default.moveItem(at: file, to: video) } catch { return }
        var meta: [String: Any] = [:]
        if let data = try? Data(contentsOf: metaFile), let j = try? JSONSerialization.jsonObject(with: data) as? [String: Any] { meta = j }
        meta["scan_id"] = scan ?? NSNull()
        meta["slot"] = slot.rawValue
        meta["device_model"] = BuildStamp.deviceModel
        meta["app_build"] = BuildStamp.id
        if let card { meta["card"] = card }
        if JSONSerialization.isValidJSONObject(meta), let data = try? JSONSerialization.data(withJSONObject: meta, options: [.prettyPrinted, .sortedKeys]) {
            try? data.write(to: dir.appendingPathComponent(base + ".json"))
        }
    }

    // MARK: Mac 上那一筆

    /// 不要了的一筆：下次連得到 Mac 時請它刪掉（Outbox.purge）
    func discard(_ scan: ServerScan) {
        memo.discard.append(scan)
        saveMemo()
    }

    /// 同一台 Mac 換了位址（Outbox.follow）
    func follow(_ old: String, to new: String) {
        if memo.current?.base == old { memo.current?.base = new }
        for i in memo.discard.indices where memo.discard[i].base == old { memo.discard[i].base = new }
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
        // 鏡頭表每一格都一樣：只放一份在最上層（Mac 收拍攝紀錄最多 256 kB，條紋掃描的紀錄已經各約 50 kB）
        var survey: Any?
        for (k, v) in shots {
            guard var shot = v as? [String: Any], let table = shot.removeValue(forKey: "lens_survey") else { continue }
            survey = survey ?? table
            shots[k] = shot
        }
        var meta: [String: Any] = ["device_model": BuildStamp.deviceModel, "app_build": BuildStamp.id,
                                   "app_build_date": BuildStamp.date, "shots": shots]
        if let survey { meta["lens_survey"] = survey }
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
        if let sweep = loneSweep { return sweep.title + "有了，但沒有" + sweep.photo.title + "：補一張照片，或刪掉這段影片" }
        return nil
    }

    /// 有掃光影片、沒有同一面照片的那一段
    var loneSweep: Slot? { [Slot.frontSweep, .backSweep].first { files[$0] != nil && files[$0.photo] == nil } }

    /// 這個檔案超過 Mac 的上限時的說明；沒超過是 nil。
    nonisolated static func tooBig(_ url: URL) -> String? {
        guard let bytes = Draft.bytes(url) else { return nil }
        let isVideo = Draft.isVideoFile(url)
        let limit = isVideo ? Draft.maxVideoBytes : Draft.maxPhotoBytes
        guard bytes > limit else { return nil }
        return String(format: "檔案太大（%.0f MB），Mac 只收%@最多 %d MB", Double(bytes) / 1_048_576, isVideo ? "影片" : "照片", limit / 1_048_576)
    }

    /// 先寫出檔案大小和照片尺寸；影片的解析度、fps、秒數要另外讀，讀到再補上。
    private func describe(_ slot: Slot) {
        guard let url = files[slot] else { return }
        notes[slot] = [origin[slot], Draft.basicFacts(url)].compactMap { $0 }.joined(separator: " · ")
        warnings[slot] = Draft.tooBig(url)
        guard Draft.isVideoFile(url) else { return }
        Task {
            guard let facts = await Draft.videoFacts(url, fringe: slot.isFringe), files[slot] == url else { return }
            notes[slot] = [origin[slot], facts.text, Draft.sizeText(url)].compactMap { $0 }.joined(separator: " · ")
            let w = [Draft.tooBig(url), facts.warning].compactMap { $0 }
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
        warn = ScanFlow.sweepVideoProblems(width: w, height: h, fps: Double(fps), seconds: seconds)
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
