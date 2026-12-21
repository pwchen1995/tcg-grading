import Foundation
import UIKit

/// 給人看的錯誤：發生什麼事、怎麼辦。status 是 HTTP 狀態碼，沒連上伺服器時是 0。
struct APIError: Error, Equatable {
    let message: String
    let advice: String
    var status = 0

    static let unreachableAdvice = "確認手機和 Mac 在同一個 Wi-Fi、Mac 上的 phone_server.py 還在跑、設定裡的位址正確。第一次使用會跳出「區域網路」權限，按允許以後再按一次；之前按了不允許的話：設定 > 隱私權與安全性 > 區域網路 > TCG 預評。"

    static func network(_ e: URLError) -> APIError {
        switch e.code {
        case .cancelled:
            return APIError(message: "已取消", advice: "檔案還在，可以再傳一次")
        case .timedOut:
            return APIError(message: "Mac 沒有回應（等太久）", advice: unreachableAdvice)
        case .cannotConnectToHost, .cannotFindHost, .dnsLookupFailed, .notConnectedToInternet:
            return APIError(message: "連不上 Mac", advice: unreachableAdvice)
        case .networkConnectionLost:
            return APIError(message: "傳到一半斷線了", advice: "檔案還在。確認 Wi-Fi 以後再試一次；上傳時不要離開 app 或鎖螢幕")
        case .appTransportSecurityRequiresSecureConnection:
            return APIError(message: "iOS 不允許連這個位址", advice: "位址要是家裡網路的 IP（例如 http://192.168.0.196:8790）或 .local 結尾的名稱")
        default:
            return APIError(message: "連線失敗（代碼 \(e.code.rawValue)）", advice: unreachableAdvice)
        }
    }
}

/// Mac 上 phone_server.py 的 HTTP API。只連使用者自己填的那一台，沒有別的連線。
struct ServerAPI {
    static let addressKey = "serverAddress"
    static let defaultAddress = "http://192.168.0.196:8790"

    /// 例如 "http://192.168.0.196:8790"，結尾沒有斜線
    let base: String

    /// 位址寫錯（空的、不是 http、帶了路徑、有中文字）回傳 nil。沒寫 http:// 會自動補。
    init?(address: String) {
        var s = address.trimmingCharacters(in: .whitespacesAndNewlines)
        if !s.contains("://") { s = "http://" + s }
        while s.hasSuffix("/") { s.removeLast() }
        guard s.allSatisfy(\.isASCII),
              let c = URLComponents(string: s), c.scheme == "http" || c.scheme == "https",
              let host = c.host, !host.isEmpty, c.path.isEmpty, c.query == nil, c.fragment == nil else { return nil }
        base = s
    }

    private static let session: URLSession = {
        let c = URLSessionConfiguration.ephemeral        // 不留快取、不留 cookie
        c.timeoutIntervalForRequest = 20                 // 20 秒完全沒有資料進出才算逾時（上傳中不算）
        c.timeoutIntervalForResource = 600
        c.waitsForConnectivity = false                   // 連不上就馬上說，讓人按「再試一次」
        return URLSession(configuration: c)
    }()

    /// 紀錄有幾筆。「測試連線」用。
    func history() async throws -> Int {
        let j = try await send("/api/history")
        guard let scans = j["scans"] as? [Any] else { throw ServerAPI.notOurs(200) }
        return scans.count
    }

    func createScan() async throws -> String {
        let j = try await send("/api/scan", method: "POST", body: Data("{}".utf8))
        guard let id = j["id"] as? String else { throw ServerAPI.notOurs(200) }
        return id
    }

    /// 整個檔案當 POST 的內容，直接從磁碟送，不會整個讀進記憶體。progress 是 0–1。
    func upload(scan: String, slot: String, file: URL, progress: @escaping (Double) -> Void) async throws {
        _ = try await send("/api/scan/\(scan)/file/\(slot)", method: "POST", file: file, progress: progress)
    }

    /// 拍攝紀錄（Draft.captureMeta）。盡力而為：Mac 還不認得這一格會回 400，呼叫的地方不理它。
    func postMeta(scan: String, meta: [String: Any]) async throws {
        guard JSONSerialization.isValidJSONObject(meta) else { return }
        _ = try await send("/api/scan/\(scan)/file/meta", method: "POST", body: try JSONSerialization.data(withJSONObject: meta))
    }

    /// 回傳 Mac 的回答（有 card_id 時，傳好以後打開卡片頁：ScanFlow.landing）
    func start(scan: String) async throws -> [String: Any] {
        try await send("/api/scan/\(scan)/start", method: "POST", body: Data("{}".utf8))
    }

    func delete(scan: String) async throws {
        _ = try await send("/api/scan/\(scan)/delete", method: "POST", body: Data("{}".utf8))
    }

    /// 結果頁：直接用網頁版的那一頁，它自己會等結果。
    func resultURL(scan: String) -> URL? {
        URL(string: base + "/#/scan/" + scan)
    }

    static let notOursMessage = "這個位址有回應，但不是 TCG 預評的伺服器"

    private static func notOurs(_ status: Int) -> APIError {
        APIError(message: notOursMessage, advice: "檢查位址和埠號（預設 8790）", status: status)
    }

    private func send(_ path: String, method: String = "GET", body: Data? = nil, file: URL? = nil,
                      progress: ((Double) -> Void)? = nil) async throws -> [String: Any] {
        guard let url = URL(string: base + path) else { throw ServerAPI.notOurs(0) }
        var req = URLRequest(url: url)
        req.httpMethod = method
        let data: Data
        let response: URLResponse
        do {
            if let file {
                req.setValue("application/octet-stream", forHTTPHeaderField: "Content-Type")
                (data, response) = try await ServerAPI.session.upload(for: req, fromFile: file, delegate: progress.map(ProgressDelegate.init))
            } else {
                if let body {
                    req.httpBody = body
                    req.setValue("application/json", forHTTPHeaderField: "Content-Type")
                }
                (data, response) = try await ServerAPI.session.data(for: req)
            }
        } catch let e as URLError {
            throw APIError.network(e)
        } catch {
            throw APIError(message: "連線失敗", advice: error.localizedDescription)
        }
        let json = (try? JSONSerialization.jsonObject(with: data)) as? [String: Any]
        let code = (response as? HTTPURLResponse)?.statusCode ?? 0
        guard code == 200 else {
            if let message = json?["error"] as? String {      // 伺服器自己的錯誤訊息本來就是白話
                throw APIError(message: message, advice: json?["advice"] as? String ?? "", status: code)
            }
            throw ServerAPI.notOurs(code)                       // 回的不是我們的 JSON：多半是位址或埠號填到別的伺服器
        }
        guard let json else { throw ServerAPI.notOurs(code) }
        return json
    }
}

private final class ProgressDelegate: NSObject, URLSessionTaskDelegate {
    let report: (Double) -> Void
    init(_ report: @escaping (Double) -> Void) { self.report = report }

    func urlSession(_ session: URLSession, task: URLSessionTask, didSendBodyData bytesSent: Int64,
                    totalBytesSent: Int64, totalBytesExpectedToSend: Int64) {
        if totalBytesExpectedToSend > 0 { report(Double(totalBytesSent) / Double(totalBytesExpectedToSend)) }
    }
}

/// 一次上傳：用 Mac 上同一筆掃描（記在 Draft 裡）→ 一個一個檔案傳 → 請 Mac 開始算。
/// 失敗、退出這一頁、關掉 app 再回來，都從沒傳完的那個檔案接著傳，不會在 Mac 上多開一筆。
@MainActor
final class UploadModel: ObservableObject {
    enum Phase: Equatable {
        case idle, running
        case failed(APIError)
        case done(URL)
    }

    @Published private(set) var phase: Phase = .idle
    @Published private(set) var step = ""
    /// 這一次正在傳的進度（0–1）；已經在 Mac 上的看 Draft.memo
    @Published private(set) var progress: [Slot: Double] = [:]
    /// 出錯的那一格，和 Mac 是不是明確拒收（拒收的話再試也沒用，要換檔案或刪掉）
    @Published private(set) var failedSlot: Slot?
    @Published private(set) var rejected = false
    /// 這一次略過的條紋掃描（實驗）影片：Mac 不收或沒傳成，不擋其他檔案
    @Published private(set) var skipped: Set<Slot> = []
    /// 略過的條紋影片留在手機「檔案」app 裡的檔名（Draft.labFolderName 資料夾）
    @Published private(set) var kept: [String] = []

    func run(draft: Draft, address: String) async {
        if phase == .running { return }
        if case .done = phase { return }
        guard let api = ServerAPI(address: address) else {
            phase = .failed(APIError(message: "Mac 的位址格式不對", advice: "到設定改成像 \(ServerAPI.defaultAddress) 這樣"))
            return
        }
        phase = .running
        failedSlot = nil
        rejected = false
        progress = [:]
        skipped = []
        kept = []
        Task { await UploadModel.purge(draft) }
        // 切到背景時多要一點時間把這個檔案傳完（大約 30 秒），不然 iOS 會把連線停掉
        let background = UIApplication.shared.beginBackgroundTask(withName: "upload")
        defer { UIApplication.shared.endBackgroundTask(background) }
        do {
            if let c = draft.memo.current, c.base != api.base {   // 位址改過：之前那筆在另一台
                draft.discardCurrent()
            }
            if draft.memo.current == nil {
                step = "向 Mac 開一筆新的掃描"
                draft.began(ServerScan(base: api.base, id: try await api.createScan()))
            }
            guard let id = draft.memo.current?.id, api.resultURL(scan: id) != nil else { throw APIError(message: "Mac 的位址格式不對", advice: "") }
            let labOn = Lab.fringeOn(.standard)
            let stray = ScanFlow.strayFringe(have: Set(draft.files.keys), labOn: labOn)
            for slot in Slot.allCases where ScanFlow.uploads(slot, labOn: labOn) {
                guard let file = draft.files[slot], draft.memo.current?.sent.contains(slot.rawValue) != true else { continue }
                failedSlot = slot
                if slot.isFringe {
                    // 實驗的條紋影片：不管什麼原因沒傳成（Mac 拒收、太大、斷線）都略過，不擋其他檔案
                    // （Mac 上找不到這一筆的 404 例外：那是整筆的問題，照一般流程處理）
                    step = "上傳" + slot.title
                    progress[slot] = 0
                    do {
                        if draft.tooBig(slot) != nil { throw APIError(message: "太大", advice: "", status: 413) }
                        try await api.upload(scan: id, slot: slot.rawValue, file: file) { p in
                            Task { @MainActor in self.progress[slot] = max(self.progress[slot] ?? 0, p) }
                        }
                        draft.markSent(slot)
                    } catch let e as APIError where e.status == 404 && e.message != ServerAPI.notOursMessage {
                        throw e
                    } catch {
                        skipped.insert(slot)
                    }
                    progress[slot] = nil
                    continue
                }
                if let tooBig = draft.tooBig(slot) {
                    throw APIError(message: slot.title + "：" + tooBig, advice: "回首頁換一個檔案，或刪掉這一格", status: 413)
                }
                step = "上傳" + slot.title
                progress[slot] = 0
                try await api.upload(scan: id, slot: slot.rawValue, file: file) { p in
                    Task { @MainActor in self.progress[slot] = max(self.progress[slot] ?? 0, p) }
                }
                progress[slot] = nil
                draft.markSent(slot)
            }
            failedSlot = nil
            step = "傳拍攝紀錄"
            try? await api.postMeta(scan: id, meta: draft.captureMeta())   // 失敗不管：Mac 下一版才會收這一格
            step = "請 Mac 開始計算"
            let answer = try await api.start(scan: id)
            kept = draft.finished(keep: skipped.union(stray))   // 都在 Mac 上了，手機這份可以刪；略過的、沒傳的條紋影片搬到「檔案」app 留著
            phase = .done(ScanFlow.landing(base: api.base, scan: id, answer: answer) ?? api.resultURL(scan: id)!)
        } catch var e as APIError {
            if e.status == 404, e.message != ServerAPI.notOursMessage, let c = draft.memo.current {
                // Mac 上已經沒有這一筆（例如在 Mac 的「紀錄」裡刪掉了）：忘掉它，再試一次就會重開一筆
                draft.forget(c)
                failedSlot = nil
                e = APIError(message: "Mac 上找不到這一筆了", advice: "按「再試一次」會在 Mac 上重新開一筆，全部重傳", status: 404)
            }
            rejected = failedSlot != nil && (400..<500).contains(e.status) && e.status != 408
            phase = .failed(e)
        } catch {
            phase = .failed(APIError(message: "上傳失敗", advice: error.localizedDescription))
        }
    }

    /// 請 Mac 刪掉不要了的那幾筆。連不上就下次再說；Mac 上已經沒有了就忘掉。
    static func purge(_ draft: Draft) async {
        for scan in draft.memo.discard {
            guard let api = ServerAPI(address: scan.base) else { draft.forget(scan); continue }
            do {
                try await api.delete(scan: scan.id)
                draft.forget(scan)
            } catch let e as APIError where e.status == 404 {
                draft.forget(scan)
            } catch {}
        }
    }
}
