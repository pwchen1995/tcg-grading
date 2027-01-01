import Foundation

/// 測試用的假 Mac：在測試程式自己裡面開一個只有本機連得到的小伺服器，記下每一個請求。
/// GET 的回答和真的一樣帶 ETag、Cache-Control: no-cache，問過的沒有變就回 304，超過 1 kB 的用 gzip 送。
/// 照真的 API：開一筆、收檔案、開始算、問狀態、紀錄。fault 可以換掉某一個請求的回答（drop = 直接斷線）。
final class FakeMac: @unchecked Sendable {
    enum Answer { case json(Int, [String: Any]), page(String), csv(String), drop }
    struct Request { let time: Date, method: String, path: String }
    struct Sent { let path: String, code: Int, bytes: Int }

    let base: String
    private let sock: Int32
    private let lock = NSLock()
    private var log: [Request] = []
    private var sent: [Sent] = []
    private var scans: [String: [String]] = [:]                 // 編號 → 收到的檔案
    private var states: [String: [String: Any]] = [:]           // 編號 → 狀態的回答
    private var faults: ((String, String) -> Answer?)?
    /// 收檔案時每 64 KB 停多久（微秒）：慢慢的 Wi-Fi，手機上的進度一直在動
    var pace: useconds_t = 0

    /// port 0：系統給一個空的（ios/UITests 要固定的）
    init(port: UInt16 = 0) {
        sock = socket(AF_INET, SOCK_STREAM, 0)
        var a = sockaddr_in()
        a.sin_family = sa_family_t(AF_INET)
        a.sin_addr.s_addr = inet_addr("127.0.0.1")
        a.sin_port = port.bigEndian
        var reuse: Int32 = 1
        setsockopt(sock, SOL_SOCKET, SO_REUSEADDR, &reuse, socklen_t(MemoryLayout<Int32>.size))
        var size = socklen_t(MemoryLayout<sockaddr_in>.size)
        let s = sock
        _ = withUnsafeMutablePointer(to: &a) { $0.withMemoryRebound(to: sockaddr.self, capacity: 1) { p in
            bind(s, p, size) == 0 && listen(s, 16) == 0 && getsockname(s, p, &size) == 0
        } }
        base = "http://127.0.0.1:\(UInt16(bigEndian: a.sin_port))"
        signal(SIGPIPE, SIG_IGN)
        Thread.detachNewThread { [self] in
            while true {
                let c = accept(s, nil, nil)
                if c < 0 { return }
                Thread.detachNewThread { self.serve(c) }
            }
        }
    }

    deinit { close(sock) }

    var requests: [Request] { lock.withLock { log } }
    /// 這個路徑每一次回了什麼
    func answers(_ path: String) -> [Sent] { lock.withLock { sent.filter { $0.path == path } } }
    /// 請求的樣子，例如 "POST file/front"（編號拿掉）
    var short: [String] { requests.map { $0.method + " " + $0.path.split(separator: "/").filter { !$0.hasPrefix("s") || $0 == "start" || $0 == "scan" }.dropFirst().joined(separator: "/") } }
    func count(_ s: String) -> Int { short.filter { $0 == s }.count }
    func files(_ id: String) -> [String] { lock.withLock { scans[id] ?? [] } }
    func fault(_ f: ((String, String) -> Answer?)?) { lock.withLock { faults = f } }
    /// 這一筆之後的狀態（沒設就是開始算以後「排隊中」）
    func set(_ id: String, _ answer: [String: Any]) { lock.withLock { states[id] = answer } }
    /// 同一台 Mac 換了埠：收過的都還在
    func become(_ old: FakeMac) {
        let had = old.lock.withLock { (old.scans, old.states) }
        lock.withLock { (scans, states) = had }
    }
    func forget() { lock.withLock { scans = [:]; states = [:] } }

    private func serve(_ c: Int32) {
        defer { close(c) }
        var data = Data(), buffer = [UInt8](repeating: 0, count: 65536)
        let end = Data("\r\n\r\n".utf8)
        while data.range(of: end) == nil {
            let n = recv(c, &buffer, buffer.count, 0)
            if n <= 0 { return }
            data.append(contentsOf: buffer[0..<n])
        }
        let cut = data.range(of: end)!
        let head = String(decoding: data[..<cut.lowerBound], as: UTF8.self).components(separatedBy: "\r\n")
        let length = head.first { $0.lowercased().hasPrefix("content-length:") }.flatMap { Int($0.dropFirst(15).trimmingCharacters(in: .whitespaces)) } ?? 0
        var body = data.count - cut.upperBound
        while body < length {
            let n = recv(c, &buffer, buffer.count, 0)
            if n <= 0 { return }
            body += n
            if pace > 0 { usleep(pace) }
        }
        let words = head[0].split(separator: " ").map(String.init)
        let f = lock.withLock { log.append(Request(time: Date(), method: words[0], path: words[1])); return faults }
        var code: Int, type: String, out: Data
        switch f?(words[0], words[1]) ?? reply(words[0], words[1]) {
        case .drop: return
        case .page(let html): (code, type, out) = (200, "text/html; charset=utf-8", Data(html.utf8))
        case .csv(let text): (code, type, out) = (200, "text/csv; charset=utf-8\r\nContent-Disposition: attachment; filename=\"export.csv\"", Data(text.utf8))
        case .json(let c, let obj): (code, type, out) = (c, "application/json", try! JSONSerialization.data(withJSONObject: obj))
        }
        func header(_ name: String) -> String { head.first { $0.lowercased().hasPrefix(name + ":") }.map { $0.dropFirst(name.count + 1).trimmingCharacters(in: .whitespaces) } ?? "" }
        var extra = ""
        if words[0] == "GET", code == 200 {
            var tag = String(crc32(out), radix: 16)
            if out.count > 1024, header("accept-encoding").contains("gzip") {
                (out, tag) = (gzip(out), tag + "-gz")
                extra = "Content-Encoding: gzip\r\n"
            }
            extra += "ETag: \"\(tag)\"\r\nCache-Control: no-cache\r\nVary: Accept-Encoding\r\n"
            if header("if-none-match").contains("\"\(tag)\"") { (code, out) = (304, Data()) }
        }
        lock.withLock { sent.append(Sent(path: words[1], code: code, bytes: out.count)) }
        let all = Data("HTTP/1.1 \(code) X\r\nContent-Type: \(type)\r\n\(extra)Content-Length: \(out.count)\r\nConnection: close\r\n\r\n".utf8) + out
        all.withUnsafeBytes { _ = send(c, $0.baseAddress, $0.count, 0) }
    }

    private func crc32(_ data: Data) -> UInt32 {
        ~data.reduce(~UInt32(0)) { crc, byte in (0..<8).reduce(crc ^ UInt32(byte)) { c, _ in c >> 1 ^ (c & 1 == 1 ? 0xEDB8_8320 : 0) } }
    }
    private func gzip(_ data: Data) -> Data {
        func little(_ v: UInt32) -> Data { withUnsafeBytes(of: v.littleEndian) { Data($0) } }
        return Data([0x1f, 0x8b, 8, 0, 0, 0, 0, 0, 0, 3]) + (try! (data as NSData).compressed(using: .zlib) as Data) + little(crc32(data)) + little(UInt32(data.count))
    }

    private func reply(_ method: String, _ path: String) -> Answer {
        lock.withLock {
            let p = path.split(separator: "/").map(String.init)
            if p == ["api", "history"] { return .json(200, ["scans": states.compactMap { $1["state"] as? String == "done" ? ["id": $0, "status": "done"] : nil }]) }
            if p == ["api", "scan"] {
                let id = "s\(scans.count + 1)"
                scans[id] = []
                return .json(200, ["id": id])
            }
            guard p.count >= 3, scans[p[2]] != nil else { return .json(404, ["error": "沒有這筆掃描"]) }
            if p.count == 5 { scans[p[2]]!.append(p[4]) }
            if p.count == 4, p[3] == "start" {
                if states[p[2]] == nil || states[p[2]]?["state"] as? String == "lost" { states[p[2]] = ["state": "queued"] }
                return .json(200, states[p[2]]!)
            }
            return .json(200, p.count == 3 ? states[p[2]] ?? ["state": "lost"] : ["ok": true])
        }
    }
}
