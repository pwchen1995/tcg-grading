import notify
import SwiftUI
import WebKit

/// 首頁 = Mac 伺服器的根網頁（WKWebView）。和網頁約好的事：
/// - User-Agent 後面多 " TCGGraderApp/<版本>"；文件一開始就有 window.TCGNative = {version: "<版本>"}
/// - 網頁導到 tcggrader://capture（可以帶 ?card=<編號>）→ 打開原生的掃描；tcggrader://settings → 打開設定
/// - 拍好的在背景傳（Outbox）；從背景上傳的清單點一張 → 首頁載入 <伺服器>/#/scan/<編號>
/// - 網頁載入後 2 秒內沒有呼叫 window.webkit.messageHandlers.tcg.postMessage({ready:true})（= 舊網頁，自己沒有掃描的連結）
///   → app 在下面中間放一顆「掃描」
/// - 位址自己找（MacFinder）。連不上 Mac → 原生畫面：說連不上、正在找、重試／設定／掃描；Mac 一出現就自己載入
@MainActor
final class ShellModel: NSObject, ObservableObject, WKNavigationDelegate, WKUIDelegate, WKScriptMessageHandler {
    enum Status: Equatable {
        case idle, loading, loaded
        case unreachable(message: String, advice: String)
    }
    enum Request: Equatable {
        case capture(card: String?)
        case settings
    }

    static let readyWait: UInt64 = 2_000_000_000
    /// 下拉以後 Mac 一直沒有回答：轉圈最多轉幾秒
    static let pullWait = 5.0

    @Published private(set) var status: Status = .idle
    @Published private(set) var started = false
    @Published private(set) var showScanButton = false
    @Published var request: Request?
    private var webView: WKWebView?
    private var pageReady = false
    private var readyTimer: Task<Void, Never>?
    private var serverOrigin: ShellPolicy.Origin?
    /// 拍攝畫面蓋在上面：看不見的首頁先不載入（會和相機、條紋搶），蓋的拿掉再說
    var covered = false {
        didSet {
            tellCovered()
            if !covered && reloadLater { reload("crashed") }
        }
    }
    /// 網頁每 20 秒問一次 Mac：蓋著的時候不問
    private func tellCovered() { webView?.evaluateJavaScript("window.TCGCover && window.TCGCover(\(covered))") }
    private var reloadLater = false
    /// 蓋著的時候有卡算好了：蓋的拿掉以後要更新一次（那張可能已經從寄件匣收掉，看寄件匣看不出來）
    private(set) var refreshLater = false
    /// 計時紀錄：這一次載入什麼時候開始、為什麼
    private var loading: (since: TimeInterval, why: String)?
    private var readyAt: TimeInterval?
    private var firstShown = false
    /// 正在開的那一頁（伺服器後面的部分），和它是不是已經連不上、再試過一次了
    private var page = "/"
    private var again = false

    func makeWebView() -> WKWebView {
        if let webView { return webView }
        let config = WKWebViewConfiguration()
        config.applicationNameForUserAgent = "Mobile/15E148 TCGGraderApp/\(BuildStamp.id)"   // 前半是 iOS 預設的那一段
        config.userContentController.addUserScript(WKUserScript(
            source: "window.TCGNative = {version: \"\(BuildStamp.id)\"};",
            injectionTime: .atDocumentStart, forMainFrameOnly: true))
        config.userContentController.add(self, name: "tcg")     // 這個物件跟 app 一樣長命，互相抓住也沒關係
        let view = WKWebView(frame: .zero, configuration: config)
        view.navigationDelegate = self
        view.uiDelegate = self
        webView = view
        let pull = UIRefreshControl()
        pull.addAction(UIAction { [weak self, weak pull] _ in if let pull { self?.pulled(pull) } }, for: .valueChanged)
        view.scrollView.refreshControl = pull
        #if DEBUG
        // 假裝 iOS 說網頁的程序沒了（記憶體不夠時會這樣）：notifyutil -p tcg.debug.webdied
        var token: Int32 = 0
        notify_register_dispatch("tcg.debug.webdied", &token, .main) { [weak self, weak view] _ in
            MainActor.assumeIsolated { if let view { self?.webViewWebContentProcessDidTerminate(view) } }
        }
        #endif
        return view
    }

    /// 開 app 時載入根網頁。網頁的 HTTP 快取留著（每一個檔案用之前都跟 Mac 確認過）；
    /// 只有換了一版 app 的第一次先清掉（只清磁碟和記憶體快取）：以前的 Mac 叫手機放一天不用問的圖可能還在裡面。
    func launch(address: String) {
        guard !started else { return }
        started = true
        status = .loading
        guard UserDefaults.standard.string(forKey: "webCacheBuild") != BuildStamp.id else { return load(address: address, why: "launch") }
        UserDefaults.standard.set(BuildStamp.id, forKey: "webCacheBuild")
        let cache: Set<String> = [WKWebsiteDataTypeDiskCache, WKWebsiteDataTypeMemoryCache]
        WKWebsiteDataStore.default().removeData(ofTypes: cache, modifiedSince: .distantPast) { [weak self] in
            self?.load(address: address, why: "launch")
        }
    }

    /// 載入根網頁（重試、改了位址）。還沒有位址、正在找 Mac：先等著，找到了或找了十秒 HomeShell 會再叫一次
    func load(address: String, why: String = "retry") {
        guard let api = ServerAPI(address: address), let url = URL(string: api.base + "/") else {
            if MacFinder.on, !MacFinder.shared.waited { return status = .loading }
            status = .unreachable(message: ServerAPI.noAddress.message, advice: ServerAPI.noAddress.advice)
            return
        }
        open(url, why: why)
    }

    /// 載入一頁（例如結果頁 <伺服器>/#/scan/<編號>）。每次都跟伺服器確認有沒有新版，不用舊的快取。
    /// 只有這裡（app 自己）決定網頁能連哪一台：之後網頁只能在這台伺服器裡面走。
    func open(_ url: URL, why: String = "open") {
        again = false
        page = (url.path.isEmpty ? "/" : url.path) + (url.fragment.map { "#" + $0 } ?? "")
        go(url, why: why)
    }

    /// Mac 出現了、或換了位址：已經開著（或正在開）那一台的就不動
    func arrived() {
        if let url = URL(string: Outbox.address), ShellPolicy.Origin(url) == serverOrigin, status == .loading || status == .loaded { return }
        load(address: Outbox.address, why: "found")
    }

    private func go(_ url: URL, why: String) {
        let view = makeWebView()
        serverOrigin = ShellPolicy.Origin(url)
        // 照伺服器說的（no-cache = 每次先問，沒有變就回 304）。.reloadRevalidatingCacheData 在 WebKit 裡是整個重新下載，不會問
        let request = URLRequest(url: url, cachePolicy: .useProtocolCachePolicy, timeoutInterval: 10)
        TimingLog.write("home_go", ["why": why])             // 第 27 輪：每一次開始載入都記（home_load 只記載完、兩秒內沒有再被換掉的）
        if status == .loaded, ShellPolicy.sameDocument(view.url, url) {
            // 只差 # 後面（例如 <伺服器>/ → <伺服器>/#/scan/<編號>）：WebKit 在同一頁裡換，不會再呼叫 didCommit／didFinish，
            // 所以不要把狀態改成「載入中」（不然「掃描」鈕永遠回不來）。網頁沒有重新載入，有沒有 ready 照舊。
            view.load(request)
            return
        }
        status = .loading
        refreshLater = false
        showScanButton = false
        loading = (ProcessInfo.processInfo.systemUptime, why)
        view.load(request)
    }

    /// 網頁停在收藏時更新：背景算好的卡才看得到。別的頁不動（可能正在打字）。拍攝畫面蓋著時不做，關掉的時候會做一次。
    /// 網頁有 window.TCGRefresh 就請它自己更新（回答 true = 做了），捲到哪、畫好的都留著；沒有、或沒有做，才整頁重新載入
    func refresh() {
        refreshLater = covered
        guard !covered, status == .loaded, let webView, ServerAPI.isCollection(webView.url) else { return }
        webView.evaluateJavaScript("!!(window.TCGRefresh && window.TCGRefresh())") { [weak self] done, _ in
            if done as? Bool != true { self?.reload("refresh") }
        }
    }

    /// 下拉：請網頁再問一次 Mac（window.TCGSync，不整頁重來），轉圈轉到它好了；至少轉半秒，看得出有做
    private func pulled(_ pull: UIRefreshControl) {
        let limit = Task {
            try? await Task.sleep(nanoseconds: UInt64(ShellModel.pullWait * 1e9))
            if !Task.isCancelled { pull.endRefreshing() }
        }
        Task {
            async let least: ()? = try? Task.sleep(nanoseconds: 500_000_000)
            _ = try? await webView?.callAsyncJavaScript("const f = window.TCGSync || window.TCGRefresh; if (f) await f()", contentWorld: .page)
            await least
            limit.cancel()
            pull.endRefreshing()
        }
    }

    private func reload(_ why: String) {
        reloadLater = false
        loading = (ProcessInfo.processInfo.systemUptime, why)
        TimingLog.write("home_go", ["why": why])
        webView?.reload()
    }

    /// 請網頁回一句（WebWatch）：網頁卡住的時候不會回來
    func ping() async {
        await withCheckedContinuation { done in
            guard let webView else { return done.resume() }
            webView.evaluateJavaScript("1") { _, _ in done.resume() }
        }
    }

    // MARK: WKNavigationDelegate

    func webView(_ webView: WKWebView, decidePolicyFor navigationAction: WKNavigationAction) async -> WKNavigationActionPolicy {
        guard let url = navigationAction.request.url else { return .cancel }
        // sourceFrame 在 Swift 標成一定有，實際上 app 自己 load() 時可能是 nil（直接取會當掉）：用 KVC 安全地拿
        let source = navigationAction.value(forKey: "sourceFrame") as? WKFrameInfo
        let sourceOrigin = source.map { ShellPolicy.Origin(scheme: $0.securityOrigin.protocol, host: $0.securityOrigin.host,
                                                           port: $0.securityOrigin.port) }
        switch ShellPolicy.decide(url: url, server: serverOrigin,
                                  targetIsMainFrame: navigationAction.targetFrame?.isMainFrame,
                                  sourceIsMainFrame: source?.isMainFrame ?? false, sourceOrigin: sourceOrigin,
                                  linkActivated: navigationAction.navigationType == .linkActivated) {
        case .allow:
            guard navigationAction.shouldPerformDownload else { return .allow }
            UIApplication.shared.open(url, options: [:], completionHandler: nil)   // 下載（匯出 CSV）：交給 Safari 存，不然整頁變成那個檔案、回不來
            return .cancel
        case .cancel: return .cancel
        case .openOutside:
            UIApplication.shared.open(url, options: [:], completionHandler: nil)   // 伺服器以外的連結：交給 Safari，不在 app 裡開、也不注入 TCGNative
            return .cancel
        case .native: break
        }
        switch url.host?.lowercased() {
        case "capture":
            let card = URLComponents(url: url, resolvingAgainstBaseURL: false)?.queryItems?.first { $0.name == "card" }?.value
            request = .capture(card: card)
        case "settings":
            request = .settings
        default:
            break
        }
        return .cancel
    }

    func webView(_ webView: WKWebView, didCommit navigation: WKNavigation!) {
        pageReady = false
        readyAt = nil
        readyTimer?.cancel()
    }

    func webView(_ webView: WKWebView, didFinish navigation: WKNavigation!) {
        status = .loaded
        if covered { tellCovered() }                       // 還沒載入好就開了拍攝畫面：那時候網頁聽不到
        readyTimer?.cancel()
        let finished = ProcessInfo.processInfo.systemUptime
        readyTimer = Task { [weak self] in
            try? await Task.sleep(nanoseconds: ShellModel.readyWait)
            guard let self, !Task.isCancelled else { return }
            self.showScanButton = !self.pageReady
            await self.logLoad(finished)
        }
    }

    /// 計時紀錄：這一次載入花多久、下載了多少。網頁自己說畫好了（ready）的時間比載入完晚：清單的資料是另外拿的
    private func logLoad(_ finished: TimeInterval) async {
        func ms(_ from: TimeInterval, _ to: TimeInterval) -> Int { Int((to - from) * 1000) }
        if !firstShown {
            firstShown = true
            TimingLog.write("app_start", ["ms": ms(HomeShell.appStart, readyAt ?? finished), "build": BuildStamp.id])
        }
        let start = loading ?? (finished, "page")            // 網頁自己重新載入的不知道什麼時候開始
        loading = nil
        var line: [String: Any] = ["why": start.why]
        if start.why != "page" {
            line["ms"] = ms(start.since, finished)
            if let readyAt { line["ready_ms"] = ms(start.since, readyAt) }
        }
        let sizes = """
        (() => { const e = [...performance.getEntriesByType('navigation'), ...performance.getEntriesByType('resource')];
        return [e.length, e.reduce((n, x) => n + (x.transferSize || 0), 0)]; })()
        """
        if let got = try? await webView?.evaluateJavaScript(sizes) as? [Int], got.count == 2 { (line["requests"], line["bytes"]) = (got[0], got[1]) }
        TimingLog.write("home_load", line)
    }

    func webView(_ webView: WKWebView, didFailProvisionalNavigation navigation: WKNavigation!, withError error: Error) {
        report(error)
    }

    func webView(_ webView: WKWebView, didFail navigation: WKNavigation!, withError error: Error) {
        report(error)
    }

    func webViewWebContentProcessDidTerminate(_ webView: WKWebView) {
        TimingLog.write("web_gone", ["covered": covered])    // iOS 把網頁的程序關掉了（記憶體不夠，或它自己當掉）
        if covered { reloadLater = true } else { reload("crashed") }
    }

    private func report(_ error: Error) {
        let e = error as NSError
        // 被下一次載入取代（例如按了重試）會丟「已取消」；導到 tcggrader:// 被我們擋下來會丟「被政策中斷」（WebKit 102）
        if (e.domain == NSURLErrorDomain && e.code == NSURLErrorCancelled) || (e.domain == "WebKitErrorDomain" && e.code == 102) { return }
        if e.domain == NSURLErrorDomain, MacFinder.on, !again {      // 先看 Mac 是不是換了位址，再試一次才說連不上
            again = true
            status = .loading
            let was = serverOrigin
            Task {
                await MacFinder.shared.apply()
                guard again, serverOrigin == was, let base = ServerAPI(address: Outbox.address)?.base, let url = URL(string: base + page) else { return }
                go(url, why: "again")
            }
            return
        }
        let api = (error as? URLError).map(APIError.network) ?? APIError(message: "網頁打不開", advice: error.localizedDescription)
        status = .unreachable(message: api.message, advice: api.advice)
        if let loading { TimingLog.write("home_load", ["why": loading.why, "ms": TimingLog.ms(since: loading.since), "failed": e.code]) }
        loading = nil
    }

    // MARK: WKUIDelegate

    /// 網頁的 confirm()（刪除、送出以前先問）：沒有這個的話不會跳出來、直接當成「取消」，按了沒反應。
    /// 別的畫面正在滑上來或收掉時 iOS 可能不給跳：不試，當成「取消」，再按一次就好
    func webView(_ webView: WKWebView, runJavaScriptConfirmPanelWithMessage message: String, initiatedByFrame frame: WKFrameInfo,
                 completionHandler: @escaping @MainActor (Bool) -> Void) {
        guard var top = webView.window?.rootViewController else { return completionHandler(false) }
        while let next = top.presentedViewController { top = next }
        guard !top.isBeingPresented, !top.isBeingDismissed, top.transitionCoordinator == nil else { return completionHandler(false) }
        let answer = ConfirmAnswer(completionHandler)
        let ask = UIAlertController(title: nil, message: message, preferredStyle: .alert)
        ask.addAction(UIAlertAction(title: "取消", style: .cancel) { _ in answer.give(false) })
        ask.addAction(UIAlertAction(title: "確定", style: .default) { _ in answer.give(true) })
        #if DEBUG
        if UserDefaults.standard.bool(forKey: "debugNoAlert") { return }     // -debugNoAlert YES：假裝 iOS 不給跳
        #endif
        top.present(ask, animated: true)
    }

    // MARK: WKScriptMessageHandler

    func userContentController(_ userContentController: WKUserContentController, didReceive message: WKScriptMessage) {
        guard let body = message.body as? [String: Any], body["ready"] as? Bool == true else { return }
        pageReady = true
        readyAt = ProcessInfo.processInfo.systemUptime
        showScanButton = false
    }
}

/// confirm() 的回答：剛好一次。沒跳出來、或沒有人按就被收掉時當成「取消」（一次都沒回答的話 WebKit 會讓 app 當掉）
@MainActor
private final class ConfirmAnswer {
    private var reply: (@MainActor (Bool) -> Void)?
    init(_ reply: @escaping @MainActor (Bool) -> Void) { self.reply = reply }

    func give(_ yes: Bool) {
        let reply = reply
        self.reply = nil
        reply?(yes)
    }

    deinit {
        guard let reply else { return }
        DispatchQueue.main.async { reply(false) }
    }
}

/// 網頁能走到哪裡（純邏輯，不碰 WebKit，方便測）。
enum ShellPolicy {
    struct Origin: Equatable {
        let scheme: String
        let host: String
        let port: Int
        init(scheme: String, host: String, port: Int) {
            self.scheme = scheme.lowercased()
            self.host = host.lowercased()
            self.port = port != 0 ? port : (self.scheme == "https" ? 443 : self.scheme == "http" ? 80 : 0)   // WKSecurityOrigin 預設埠回報 0
        }
        init?(_ url: URL) {
            guard let scheme = url.scheme, let host = url.host else { return nil }
            self.init(scheme: scheme, host: host, port: url.port ?? 0)
        }
    }
    enum Decision: Equatable { case allow, cancel, openOutside, native }

    /// 兩個網址只差 # 後面 → WebKit 會在同一頁裡換（不重新載入）
    static func sameDocument(_ a: URL?, _ b: URL) -> Bool {
        guard let a else { return false }
        func strip(_ u: URL) -> String? {
            guard var c = URLComponents(url: u, resolvingAgainstBaseURL: false) else { return nil }
            c.fragment = nil
            return c.string
        }
        return strip(a) != nil && strip(a) == strip(b)
    }

    /// - tcggrader://：只收主框架、而且是伺服器自己的網頁發出的（別的網站、iframe 都不行）。
    ///   點連結或網頁自己的 JS（location.href = …）都算，因為伺服器是使用者自己的 Mac。
    /// - http(s)：主框架和 iframe 都只能是同一台伺服器（同 scheme、host、埠）；about:blank／about:srcdoc 只給 iframe。
    ///   別的網址：使用者點的連結交給 Safari，其他（轉址、自動跳轉、開新視窗）直接擋掉。
    static func decide(url: URL, server: Origin?, targetIsMainFrame: Bool?, sourceIsMainFrame: Bool,
                       sourceOrigin: Origin?, linkActivated: Bool) -> Decision {
        let scheme = url.scheme?.lowercased() ?? ""
        if scheme == "tcggrader" {
            return sourceIsMainFrame && server != nil && sourceOrigin == server ? .native : .cancel
        }
        if scheme == "about" {
            return targetIsMainFrame == false ? .allow : .cancel
        }
        if scheme == "http" || scheme == "https", let server, Origin(url) == server, targetIsMainFrame != nil {
            return .allow
        }
        if (scheme == "http" || scheme == "https") && linkActivated { return .openOutside }
        return .cancel
    }
}

struct ShellWebView: UIViewRepresentable {
    let model: ShellModel
    func makeUIView(context: Context) -> WKWebView { model.makeWebView() }
    func updateUIView(_ view: WKWebView, context: Context) {}
}

/// 打開原生掃描的那一次（tcggrader://capture 可以帶卡片編號）
struct CaptureRequest: Identifiable {
    let id = UUID()
    let card: String?
}

struct HomeShell: View {
    /// app 開始跑的時間（計時紀錄用）
    static var appStart = ProcessInfo.processInfo.systemUptime
    @EnvironmentObject private var draft: Draft
    @EnvironmentObject private var outbox: Outbox
    @ObservedObject private var finder = MacFinder.shared
    @Environment(\.scenePhase) private var phase
    @AppStorage(ServerAPI.addressKey) private var address = ""
    @StateObject private var shell = ShellModel()
    @State private var capture: CaptureRequest?
    /// 草稿是別張卡拍到一半的：先問（這一次要掃的是哪一張）
    @State private var conflict: CaptureRequest?
    @State private var showSettings = false
    /// 連了兩秒還沒連上
    @State private var slow = false
    @State private var addressBeforeSettings = ""
    @State private var outboxBefore: [OutboxRecord] = []

    var body: some View {
        ZStack {
            Color(.systemBackground).ignoresSafeArea()
            if shell.started {
                ShellWebView(model: shell).ignoresSafeArea(edges: .bottom)
            }
            switch shell.status {
            case .unreachable(let message, let advice) where !asking:
                UnreachableView(message: message, advice: advice, address: address, finding: MacFinder.on ? finder.text : nil,
                                retry: { shell.load(address: Outbox.address) }, settings: openSettings, scan: { openCapture(nil) })
                    .task {
                        // 找得到、伺服器卻剛好沒開的（Mac 剛睡醒、程式重開）：Bonjour 不一定會再說一次，自己每 5 秒問
                        while !Task.isCancelled {
                            try? await Task.sleep(nanoseconds: 5_000_000_000)
                            guard MacFinder.on, capture == nil, !showSettings, !Task.isCancelled,
                                  await ServerAPI(address: Outbox.address)?.answers() == true else { continue }
                            outbox.kick()                      // 等著傳的也不用等下一輪
                            return shell.load(address: Outbox.address, why: "found")
                        }
                    }
            case .idle, .loading, .unreachable:
                VStack(spacing: 16) {
                    if asking {
                        Text("找到一台 Mac 了。是你的就按上面的「用這台」。").multilineTextAlignment(.center)
                    } else {
                        ProgressView(address.isEmpty ? "正在找 Mac…" : "連線到 Mac…")
                    }
                    if slow {                                 // Mac 沒開的時候要等 10 秒才知道：先給他拍
                        HStack(spacing: 12) {
                            Button("設定", action: openSettings).buttonStyle(.bordered)
                            Button("掃描") { openCapture(nil) }.buttonStyle(.bordered)
                        }
                    }
                }
                .padding(24)
                .background(Color(.systemBackground))         // 重試時舊的那一頁還在後面
                .task {
                    slow = false
                    try? await Task.sleep(nanoseconds: 2_000_000_000)
                    if !Task.isCancelled { slow = true }
                }
            case .loaded:
                EmptyView()
            }
            if shell.showScanButton && shell.status == .loaded {
                VStack {
                    Spacer()
                    Button { openCapture(nil) } label: {
                        Label("掃描", systemImage: "camera.viewfinder")
                            .font(.title3.bold())
                            .padding(.horizontal, 28)
                            .padding(.vertical, 14)
                    }
                    .buttonStyle(.borderedProminent)
                    .buttonBorderShape(.capsule)
                    .shadow(radius: 8)
                    .padding(.bottom, 84)                  // 留出網頁自己下面那一條（舊網頁有分頁列），不要蓋住
                }
            }
        }
        .safeAreaInset(edge: .top, spacing: 0) {             // 把網頁往下推，不蓋住它
            VStack(spacing: 0) {
                OutboxChip { shell.open($0) }
                if let mac = finder.question { MacQuestion(mac: mac, yes: { finder.choose(mac) }, no: { finder.refuse(mac) }) }
            }
        }
        .task {
            StallWatch.screen = "home"
            shell.launch(address: address)                 // 第一個畫面出來以後才建網頁、連 Mac
            finder.start()
            #if DEBUG
            // 模擬器截圖用：xcrun simctl launch … -debugCapture front|done / -debugCaptureCard <編號> / -debugSettings
            let args = UserDefaults.standard
            if args.string(forKey: "debugCapture") != nil { openCapture(nil) }
            if let card = args.string(forKey: "debugCaptureCard") { openCapture(card) }   // 「再掃一次這張卡」
            if args.bool(forKey: "debugSettings") { openSettings() }
            #endif
        }
        .task(id: phase == .active && capture == nil && shell.status == .loaded) {
            if phase == .active, capture == nil, shell.status == .loaded { await WebWatch.run { await shell.ping() } }
        }
        .onChange(of: phase) { _, phase in
            if phase == .background || (phase == .active && finder.denied) { finder.stop() }     // 剛按了允許：重新找
            if phase != .background && shell.started { finder.start() }
        }
        // 蓋著拍攝畫面或設定時不載入，關掉的時候會看
        .onChange(of: finder.arrivals) { if capture == nil && !showSettings { shell.arrived() } }
        .onChange(of: finder.waited) { _, waited in if waited && ServerAPI(address: Outbox.address) == nil { shell.load(address: Outbox.address) } }
        .onChange(of: shell.request) { _, request in
            guard let request else { return }
            shell.request = nil
            switch request {
            case .capture(let card): openCapture(card)
            case .settings: openSettings()
            }
        }
        .onChange(of: OutboxRecord.settled(outbox.cards)) { _, done in if done { shell.refresh() } }
        .onChange(of: capture != nil) { _, shown in
            shell.covered = shown
            StallWatch.screen = shown ? "scan" : "home"
            guard shown else { return }
            outboxBefore = outbox.cards
            addressBeforeSettings = Outbox.address
        }
        .fullScreenCover(item: $capture, onDismiss: {
            let now = Outbox.address                       // 在拍攝畫面的設定裡改的：這裡的 address 還是打開時的那一個（模擬器看到的）
            if now != addressBeforeSettings { shell.load(address: now) }
            else if MacFinder.on, case .unreachable = shell.status { shell.load(address: now) }        // 拍的時候 Mac 可能回來了
            else if shell.refreshLater || outbox.cards != outboxBefore { shell.refresh() }
        }) { _ in
            ScanRun(finished: { page in
                capture = nil
                addressBeforeSettings = Outbox.address         // 下面就用新的位址打開那一頁，不要再載入首頁蓋掉它
                shell.open(page)
            })
            .environmentObject(draft)
            .environmentObject(outbox)
        }
        .confirmationDialog("還有一張沒傳完的（\(ScanFlow.draftName(draft.card))）", isPresented: Binding(
            get: { conflict != nil }, set: { if !$0 { conflict = nil } }), titleVisibility: .visible, presenting: conflict) { want in
            Button("先傳那張") { capture = CaptureRequest(card: draft.card) }
            Button("清掉重來", role: .destructive) {
                draft.clear()
                draft.start(for: want.card)
                capture = want
            }
            Button("取消", role: .cancel) {}
        } message: { want in
            Text("手機裡還留著" + ScanFlow.draftName(draft.card) + "拍到一半的照片。這次要掃的是" + (want.card == nil ? "新的一張" : "收藏裡的這張卡")
                 + "。「先傳那張」會打開那一張的照片，放到背景上傳以後再回來掃；「清掉重來」會刪掉那些照片。")
        }
        .sheet(isPresented: $showSettings, onDismiss: {
            let now = Outbox.address
            if now != addressBeforeSettings { outbox.kick() }
            if now != addressBeforeSettings || shell.status != .loaded { shell.load(address: now) }
        }) {
            SettingsView()
        }
    }

    /// 草稿空的、或就是這張卡的：直接打開。草稿是別張卡的（按了快門還沒拍好的也算）：先問，不把那些照片改算成這張卡的。
    private func openCapture(_ card: String?) {
        switch ScanFlow.resume(draftCard: draft.card, hasFiles: !draft.files.isEmpty || draft.taking != nil, requested: card) {
        case .open(let c):
            draft.start(for: c)
            capture = CaptureRequest(card: c)
        case .ask:
            conflict = CaptureRequest(card: card)
        }
    }

    /// 正在問是不是這台 Mac、也還沒有別的位址：中間不能還說在找、沒找到
    private var asking: Bool { finder.question != nil && address.isEmpty }

    private func openSettings() {
        addressBeforeSettings = Outbox.address
        showSettings = true
    }
}

/// 第一次看到一台 Mac：問一次是不是它。不擋住別的：還沒回答也可以先拍。
/// 每一台的名字可能都一樣（都叫 TCG Grader），所以也寫它在網路上的名字
struct MacQuestion: View {
    let mac: FoundMac
    let yes: () -> Void
    let no: () -> Void

    var body: some View {
        VStack(spacing: 8) {
            Text("用這台 Mac？").font(.headline)
            Text(mac.name).font(.title3.bold()).lineLimit(2)
            Text(mac.address.replacingOccurrences(of: "http://", with: "")).font(.footnote.monospaced()).lineLimit(2)
            Text("你拍的照片會傳到這一台。是你自己的才按「用這台」。").font(.footnote).foregroundStyle(.secondary)
            ViewThatFits(in: .horizontal) {                // 字級很大時並排放不下：上下排
                HStack(spacing: 12) { buttons }
                VStack(spacing: 12) { buttons }
            }
        }
        .multilineTextAlignment(.center)
        .padding(16)
        .frame(maxWidth: .infinity)
        .background(Color(.secondarySystemBackground))
    }

    @ViewBuilder private var buttons: some View {
        Button("用這台", action: yes).buttonStyle(.borderedProminent)
        Button("不是這台", action: no).buttonStyle(.bordered)
    }
}

/// 連不上 Mac 時的畫面。拍照不用 Mac，分析要。
struct UnreachableView: View {
    let message: String
    let advice: String
    let address: String
    /// 自己找 Mac：現在找得怎樣（關掉的話是 nil）
    let finding: String?
    let retry: () -> Void
    let settings: () -> Void
    let scan: () -> Void

    var body: some View {
        ScrollView {
            VStack(spacing: 16) {
                Image(systemName: "wifi.exclamationmark").font(.system(size: 44)).foregroundStyle(.orange)
                Text("連不上 Mac").font(.title2.bold())
                if message != "連不上 Mac" { Text(message).multilineTextAlignment(.center) }
                if let finding { Text(finding).font(.headline).multilineTextAlignment(.center) }
                if !address.isEmpty { Text("Mac 的位址：\(address)").font(.callout.monospaced()).multilineTextAlignment(.center) }
                if !advice.isEmpty {
                    Text(advice).font(.footnote).foregroundStyle(.secondary).multilineTextAlignment(.center)
                }
                HStack(spacing: 12) {
                    Button("重試", action: retry).buttonStyle(.borderedProminent)
                    Button("設定", action: settings).buttonStyle(.bordered)
                    Button("掃描", action: scan).buttonStyle(.bordered)
                }
                .padding(.top, 4)
                Text("可以先拍：照片和影片會留在手機裡，連上 Mac 以後會自己傳。分數要 Mac 才算得出來。")
                    .font(.footnote).foregroundStyle(.secondary).multilineTextAlignment(.center)
                Text(BuildStamp.text).font(.caption2).foregroundStyle(.tertiary)
            }
            .padding(24)
            .padding(.top, 60)
        }
        .frame(maxWidth: .infinity, maxHeight: .infinity)
        .background(Color(.systemBackground).ignoresSafeArea())
    }
}
