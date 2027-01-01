import Foundation

/// 給人看的錯誤：發生什麼事、怎麼辦。status 是 HTTP 狀態碼，沒連上伺服器時是 0。
struct APIError: Error, Equatable {
    let message: String
    let advice: String
    var status = 0

    static var unreachableAdvice: String {
        "確認 Mac 開著、上面的 phone_server.py 在跑，手機和 Mac 連同一個 Wi-Fi。第一次使用會跳出「區域網路」權限，按允許以後再按一次；之前按了不允許的話：設定 > 隱私權與安全性 > 區域網路 > TCG 預評。"
            + (MacFinder.on ? "" : "位址是自己填的：也看一下設定裡的位址對不對。")
    }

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
            return APIError(message: "iOS 不允許連這個位址", advice: "位址要是家裡網路的 IP（例如 \(ServerAPI.exampleAddress)）或 .local 結尾的名稱")
        default:
            return APIError(message: "連線失敗（代碼 \(e.code.rawValue)）", advice: unreachableAdvice)
        }
    }
}

/// Mac 上 phone_server.py 的 HTTP API。只連使用者自己的那一台（自己找到的，或他填的），沒有別的連線。
struct ServerAPI {
    static let addressKey = "serverAddress"
    /// 只是給人看的例子，不會拿去連
    static let exampleAddress = "http://192.168.1.20:8790"

    /// 例如 "http://192.168.1.20:8790"，結尾沒有斜線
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

    /// 這個位址上現在有沒有我們的伺服器（4 秒內）。回的不是我們的 JSON 也算沒有：位址可能已經給了別的裝置
    func answers() async -> Bool {
        (try? await send("/api/history", timeout: 4)["scans"]) is [Any]
    }

    /// 紀錄裡算完的那幾筆的編號
    func finished() async throws -> Set<String> {
        let j = try await send("/api/history")
        guard let scans = j["scans"] as? [[String: Any]] else { throw ServerAPI.notOurs(200) }
        return Set(scans.filter { $0["status"] as? String == "done" }.compactMap { $0["id"] as? String })
    }

    func createScan() async throws -> String {
        let j = try await send("/api/scan", method: "POST", body: Data("{}".utf8), timeout: 120)      // 等多久由 Outbox.create 決定：晚到的編號也要知道，才能請 Mac 刪掉
        guard let id = j["id"] as? String else { throw ServerAPI.notOurs(200) }
        return id
    }

    /// 整個檔案當 POST 的內容，直接從磁碟送，不會整個讀進記憶體。progress 是 0–1。
    func upload(scan: String, slot: String, file: URL, progress: @escaping (Double) -> Void) async throws {
        _ = try await send("/api/scan/\(scan)/file/\(slot)", method: "POST", file: file, progress: progress)
    }

    /// 拍攝紀錄（Draft.captureMeta）。Mac 不收（400）的話呼叫的地方不理它。
    func postMeta(scan: String, meta: [String: Any]) async throws {
        guard JSONSerialization.isValidJSONObject(meta) else { return }
        _ = try await send("/api/scan/\(scan)/file/meta", method: "POST", body: try JSONSerialization.data(withJSONObject: meta))
    }

    /// 算到哪裡：state = queued / running / done / failed / lost，step 是現在在做什麼
    func status(scan: String) async throws -> [String: Any] {
        try await send("/api/scan/\(scan)")
    }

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

    /// 網頁現在是不是「我的收藏」（# 後面是空的，或只有 /）
    static func isCollection(_ url: URL?) -> Bool {
        guard let url else { return false }
        return ["", "/"].contains(url.fragment ?? "") && ["", "/"].contains(url.path)
    }

    static let notOursMessage = "這個位址有回應，但不是 TCG 預評的伺服器"

    /// 沒有能用的位址
    static var noAddress: APIError {
        if MacFinder.on { return APIError(message: "還沒找到 Mac", advice: APIError.unreachableAdvice) }
        return APIError(message: "Mac 的位址格式不對", advice: "到設定改成像 \(exampleAddress) 這樣，或打開「自己找 Mac」")
    }

    private static func notOurs(_ status: Int) -> APIError {
        APIError(message: notOursMessage, advice: MacFinder.on ? "可能是別的裝置在用這個位址。Mac 開著、上面的 phone_server.py 在跑，app 就會自己找到，不用改" : "檢查位址和埠號（預設 8790）", status: status)
    }

    private func send(_ path: String, method: String = "GET", body: Data? = nil, file: URL? = nil, timeout: TimeInterval? = nil,
                      progress: ((Double) -> Void)? = nil) async throws -> [String: Any] {
        guard let url = URL(string: base + path) else { throw ServerAPI.notOurs(0) }
        var req = URLRequest(url: url)
        req.httpMethod = method
        if let timeout { req.timeoutInterval = timeout }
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
    private var told = 0.0
    init(_ report: @escaping (Double) -> Void) { self.report = report }

    func urlSession(_ session: URLSession, task: URLSessionTask, didSendBodyData bytesSent: Int64,
                    totalBytesSent: Int64, totalBytesExpectedToSend: Int64) {
        guard totalBytesExpectedToSend > 0 else { return }
        let now = ProcessInfo.processInfo.systemUptime       // 每送 16 kB 就會叫一次：最多 0.25 秒說一次，送完的那一次一定說
        guard now - told >= 0.25 || totalBytesSent == totalBytesExpectedToSend else { return }
        told = now
        report(Double(totalBytesSent) / Double(totalBytesExpectedToSend))
    }
}
