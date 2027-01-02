import Foundation
import Network

/// 家裡網路上找到的一台 Mac（phone_server.py 用 Bonjour 說自己在，見 tcg_grader/bonjour.py）
struct FoundMac: Equatable, Identifiable {
    let id: String                                    // Mac 自己的編號，改名、換位址、換埠都不變
    let name: String
    let address: String
}

/// 找到的 Mac 怎麼變成位址、用哪一台（純邏輯，ios/Tests 測）
enum MacRule {
    /// http://<名字>.local:<埠>。用名字不用 IP：路由器換了位址，這個字串也不變（寄件匣靠它認是哪一台）。
    /// 不是 .local 的不收：網路上別的東西不能把 app 帶到外面去。WebKit 會把名字變成小寫，所以這裡先變
    static func address(host: String?, port: String?) -> String? {
        guard let host = host?.lowercased(), host.hasSuffix(".local"), host.count > 6,
              host.allSatisfy({ $0.isASCII && ($0.isLetter || $0.isNumber || $0 == "-" || $0 == ".") }),
              let port = port.flatMap({ UInt16($0) }), port > 0 else { return nil }
        return "http://\(host):\(port)"
    }

    /// TXT 紀錄 → 編號和位址。沒有編號的不是我們的（nil）；沒有能用的名字時位址是 nil（改查 IPv4）
    static func read(_ txt: NWTXTRecord) -> (id: String, address: String?)? {
        guard let id = txt["id"], !id.isEmpty else { return nil }
        return (id, address(host: txt["host"], port: txt["port"]))
    }

    /// 用哪一台：只有他點過頭的那一台（known）才自己用
    static func pick(_ macs: [FoundMac], known: String?) -> FoundMac? { macs.first { $0.id == known } }

    /// 還沒有用過哪一台、只看到一台（他說不是的不算）：先問是不是它。看到好幾台讓人到設定選（nil）
    static func ask(_ macs: [FoundMac], known: String?, no: Set<String>) -> FoundMac? {
        let left = macs.filter { !no.contains($0.id) }
        return known == nil && left.count == 1 ? left[0] : nil
    }
}

/// 自己找 Mac：app 在前面的時候看著家裡的網路。第一次先問是不是這一台（別人家的網路上可能是別人的），他說是才把位址換成它的、記住它；
/// 之後那一台換了位址就自己跟，不再問。設定裡關掉的話什麼都不做，用填的位址。
@MainActor
final class MacFinder: ObservableObject {
    static let shared = MacFinder()
    nonisolated static let autoKey = "findMac"
    nonisolated static let idKey = "macID"                        // 用過的那一台的編號
    static let usedKey = "macUsed"                    // 「編號 位址」：現在存的位址是不是找到的、是哪一台的
    nonisolated static var on: Bool { UserDefaults.standard.object(forKey: autoKey) as? Bool ?? true }

    enum State: Equatable { case looking, asking(FoundMac), found(FoundMac), several, refused, other, missing, denied }

    /// 現在看到的（同一台只算一次）
    @Published private(set) var macs: [FoundMac] = []
    /// 第一次：要問他是不是這一台（首頁上面那一塊）。他說是以前，位址不存、什麼都不傳給它
    @Published private(set) var question: FoundMac?
    private var no: Set<String> = []                  // 他說不是的：app 開著的這段時間不再問同一台
    /// 沒有「區域網路」權限
    @Published private(set) var denied = false
    /// 找了十秒
    @Published private(set) var waited = false
    /// 每次換了位址、或用過的那一台又出現，就加一：首頁看這個重新載入
    @Published private(set) var arrivals = 0
    /// 換了位址、或用過的那一台在同一個位址又出現（old 和 new 一樣）以後（寄件匣）。same：是同一台 Mac
    var moved: (_ old: String, _ new: String, _ same: Bool) -> Void = { _, _, _ in }

    private let settle: TimeInterval
    private var browser: NWBrowser?
    private var looks = 0                             // 第幾次看到的清單：晚到的查詢結果不要
    private var changed = Date.distantPast
    private var work: Task<Void, Never>?
    private var clock: Task<Void, Never>?

    init(settle: TimeInterval = 1) { self.settle = settle }

    private var known: String? { UserDefaults.standard.string(forKey: MacFinder.idKey) }

    var state: State {
        if let mac = MacRule.pick(macs, known: known) { return .found(mac) }
        if denied { return .denied }
        if let question { return .asking(question) }
        if !macs.isEmpty {
            if known != nil { return .other }
            let left = macs.filter { !no.contains($0.id) }.count
            return left > 1 ? .several : left == 0 ? .refused : .looking      // 剛看到一台：等一下才問
        }
        return waited ? .missing : .looking
    }

    /// 給人看的一行
    var text: String {
        switch state {
        case .looking: return "正在找 Mac…"
        case .asking(let mac): return "看到「\(mac.name)」，要用這一台嗎？"
        case .found(let mac): return "找到了：" + mac.name
        case .several: return "看到好幾台 Mac，到設定選一台"
        case .refused: return "看到的 Mac 你說不是。其實是的話，到設定選它"
        case .other: return "看到另一台 Mac，不是之前用的那一台。換了 Mac 的話，到設定按「忘記這台 Mac」"
        case .missing: return "還沒找到 Mac，會一直找"
        case .denied: return "沒有「區域網路」的權限，找不到 Mac"
        }
    }

    // MARK: 看網路

    /// 開始找（已經在找就不動）
    func start() {
        guard MacFinder.on, clock == nil else { return }
        waited = false
        clock = Task {
            try? await Task.sleep(nanoseconds: 10_000_000_000)
            if !Task.isCancelled { waited = true }
        }
        #if DEBUG
        // 測試用：-debugMacs "<編號>|<名字>|<位址>,…" 假裝看到這幾台，不看真的網路（空的 = 一台都沒有）
        if let fake = UserDefaults.standard.string(forKey: "debugMacs") {
            return see(fake.split(separator: ",").map { $0.components(separatedBy: "|") }.map { FoundMac(id: $0[0], name: $0[1], address: $0[2]) })
        }
        #endif
        browse()
    }

    private func browse() {
        let b = NWBrowser(for: .bonjourWithTXTRecord(type: "_tcggrader._tcp", domain: nil), using: NWParameters())
        b.stateUpdateHandler = { [weak self, weak b] state in
            MainActor.assumeIsolated {
                guard let self, self.browser === b else { return }
                switch state {
                case .ready: self.denied = false
                case .waiting(.dns(let e)): self.denied = e == -65570          // kDNSServiceErr_PolicyDenied：沒有「區域網路」權限
                case .failed:                                                  // 系統的 Bonjour 重開過：等一下再找
                    self.browser = nil
                    Task { @MainActor in
                        try? await Task.sleep(nanoseconds: 2_000_000_000)
                        if self.clock != nil, self.browser == nil { self.browse() }
                    }
                default: break
                }
            }
        }
        b.browseResultsChangedHandler = { [weak self, weak b] results, _ in
            MainActor.assumeIsolated {
                guard let self, self.browser === b else { return }
                Task { await self.read(results) }
            }
        }
        browser = b
        b.start(queue: .main)
    }

    /// 不找了（到背景、設定裡關掉）。看到的也忘掉：回來時可能已經不一樣了
    func stop() {
        clock?.cancel()
        clock = nil
        browser?.cancel()
        browser = nil
        looks += 1
        macs = []
        question = nil
        denied = false
        waited = false
    }

    private func read(_ results: Set<NWBrowser.Result>) async {
        looks += 1
        let look = looks
        var found: [FoundMac] = []
        for r in results {
            guard case .service(let name, _, _, _) = r.endpoint, case .bonjour(let txt) = r.metadata, let mac = MacRule.read(txt) else { continue }
            var address = mac.address
            if address == nil { address = await MacFinder.ipv4(r.endpoint) }        // Mac 不知道自己的名字：查它的 IPv4
            if let address { found.append(FoundMac(id: mac.id, name: name, address: address)) }
        }
        if look == looks { see(found.sorted { $0.name < $1.name }) }
    }

    /// 連一下這個服務，看連到哪個 IPv4 位址和埠（3 秒沒有就算了）
    private static func ipv4(_ endpoint: NWEndpoint) async -> String? {
        let how = NWParameters.tcp
        (how.defaultProtocolStack.internetProtocol as? NWProtocolIP.Options)?.version = .v4
        let c = NWConnection(to: endpoint, using: how)
        c.start(queue: .main)
        defer { c.cancel() }
        for _ in 0..<30 {
            try? await Task.sleep(nanoseconds: 100_000_000)
            if c.state == .ready, case .hostPort(.ipv4(let ip), let port)? = c.currentPath?.remoteEndpoint {
                return "http://" + ip.rawValue.map(String.init).joined(separator: ".") + ":\(port.rawValue)"
            }
        }
        return nil
    }

    /// 現在看到這幾台
    func see(_ now: [FoundMac]) {
        let before = MacRule.pick(macs, known: known)
        macs = now.reduce(into: []) { list, mac in if !list.contains(where: { $0.id == mac.id }) { list.append(mac) } }
        changed = Date()
        if MacRule.ask(macs, known: known, no: no)?.id != question?.id { question = nil }       // 又出現一台、或它不見了：先收起來，等一下再看要不要問
        if before == nil, known != nil, MacRule.pick(macs, known: known)?.address == Outbox.address {      // 位址不一樣的話，換好位址才說
            moved(Outbox.address, Outbox.address, true)
            arrivals += 1
        }
        TimingLog.write("macs", ["seen": macs.count, "arrivals": arrivals])      // 第 27 輪：首頁卡住的時候是不是一直在變
        Task { await apply() }
    }

    // MARK: 用哪一台

    /// 看到的那一台現在就用。連不上的時候也先叫這個，再試一次
    func apply() async {
        if let work { return await work.value }
        let now = Task {
            var seen: [FoundMac], id: String?
            repeat {
                // 第一次：Mac 是一台一台出現的，等一下，確定只有一台
                while known == nil, !macs.isEmpty, case let left = settle - Date().timeIntervalSince(changed), left > 0 {
                    try? await Task.sleep(nanoseconds: UInt64(left * 1e9))
                }
                (seen, id) = (macs, known)
                question = MacRule.ask(seen, known: id, no: no)
                if let mac = MacRule.pick(seen, known: id) { await use(mac) }
            } while seen != macs || id != known
            work = nil
        }
        work = now
        await now.value
    }

    private func use(_ mac: FoundMac) async {
        guard MacFinder.on else { return }
        let typed = Outbox.address, old = ServerAPI(address: typed)?.base
        let used = UserDefaults.standard.string(forKey: MacFinder.usedKey)?.split(separator: " ").map(String.init) ?? []
        var same = false
        if old != mac.address {
            if used.count == 2, used[1] == old {
                same = used[0] == mac.id
            } else if let old, let api = ServerAPI(address: old) {
                same = !(await api.answers())         // 填的位址還連得到：可能是另一台，照「換了一台 Mac」走；連不到了就是同一台換了位址
            }
            guard MacFinder.on, Outbox.address == typed, MacRule.pick(macs, known: known) == mac else { return }      // 問的時候又變了
            UserDefaults.standard.set(mac.address, forKey: ServerAPI.addressKey)
        }
        UserDefaults.standard.set(mac.id + " " + mac.address, forKey: MacFinder.usedKey)
        guard old != mac.address else { return }
        moved(old ?? "", mac.address, same)
        arrivals += 1
    }

    /// 他說是這一台（問的時候、或在設定裡選的）：記住它，以後不再問
    func choose(_ mac: FoundMac) {
        UserDefaults.standard.set(mac.id, forKey: MacFinder.idKey)
        question = nil
        objectWillChange.send()
        Task { await apply() }
    }

    /// 他說不是這一台：繼續找，這次打開 app 不再問它
    func refuse(_ mac: FoundMac) {
        no.insert(mac.id)
        question = nil
        Task { await apply() }
    }

    /// 忘記用過的那一台（換了 Mac）：再看到的又要先問。位址是哪一台的還記得：之後用了別台，舊的卡不會算到它頭上
    func forget() {
        UserDefaults.standard.removeObject(forKey: MacFinder.idKey)
        see(macs)
    }

    /// 問 Mac；連不上的話，先用現在看到的那一台，再試一次
    func ask<T>(_ question: (ServerAPI) async throws -> T) async throws -> T {
        guard let api = ServerAPI(address: Outbox.address) else { throw ServerAPI.noAddress }
        do {
            return try await question(api)
        } catch let e as APIError where e.status == 0 && MacFinder.on {
            await apply()
            return try await question(ServerAPI(address: Outbox.address) ?? api)
        }
    }
}
