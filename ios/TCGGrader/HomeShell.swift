import SwiftUI
import WebKit

/// 首頁 = Mac 伺服器的根網頁（WKWebView）。和網頁約好的事：
/// - User-Agent 後面多 " TCGGraderApp/<版本>"；文件一開始就有 window.TCGNative = {version: "<版本>"}
/// - 網頁導到 tcggrader://capture（可以帶 ?card=<編號>）→ 打開原生的掃描；tcggrader://settings → 打開設定
/// - 拍好的在背景傳（Outbox）；從背景上傳的清單點一張 → 首頁載入 <伺服器>/#/scan/<編號>
/// - 網頁載入後 2 秒內沒有呼叫 window.webkit.messageHandlers.tcg.postMessage({ready:true})（= 舊網頁，自己沒有掃描的連結）
///   → app 在下面中間放一顆「掃描」
/// - 連不上 Mac → 原生畫面：說連不上、寫出位址、重試／設定／掃描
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

    @Published private(set) var status: Status = .idle
    @Published private(set) var started = false
    @Published private(set) var showScanButton = false
    @Published var request: Request?
    private var webView: WKWebView?
    private var pageReady = false
    private var readyTimer: Task<Void, Never>?
    private var serverOrigin: ShellPolicy.Origin?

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
        return view
    }

    /// 開 app 時：先清掉網頁的 HTTP 快取（只清磁碟和記憶體快取，local storage 留著），再載入根網頁。
    func launch(address: String) {
        guard !started else { return }
        started = true
        status = .loading
        let cache: Set<String> = [WKWebsiteDataTypeDiskCache, WKWebsiteDataTypeMemoryCache]
        WKWebsiteDataStore.default().removeData(ofTypes: cache, modifiedSince: .distantPast) { [weak self] in
            self?.load(address: address)
        }
    }

    /// 載入根網頁（重試、改了位址）。
    func load(address: String) {
        guard let api = ServerAPI(address: address), let url = URL(string: api.base + "/") else {
            status = .unreachable(message: "Mac 的位址格式不對", advice: "到設定改成像 \(ServerAPI.defaultAddress) 這樣")
            return
        }
        open(url)
    }

    /// 載入一頁（例如結果頁 <伺服器>/#/scan/<編號>）。每次都跟伺服器確認有沒有新版，不用舊的快取。
    /// 只有這裡（app 自己）決定網頁能連哪一台：之後網頁只能在這台伺服器裡面走。
    func open(_ url: URL) {
        let view = makeWebView()
        serverOrigin = ShellPolicy.Origin(url)
        let request = URLRequest(url: url, cachePolicy: .reloadRevalidatingCacheData, timeoutInterval: 10)
        if status == .loaded, ShellPolicy.sameDocument(view.url, url) {
            // 只差 # 後面（例如 <伺服器>/ → <伺服器>/#/scan/<編號>）：WebKit 在同一頁裡換，不會再呼叫 didCommit／didFinish，
            // 所以不要把狀態改成「載入中」（不然「掃描」鈕永遠回不來）。網頁沒有重新載入，有沒有 ready 照舊。
            view.load(request)
            return
        }
        status = .loading
        showScanButton = false
        view.load(request)
    }

    /// 網頁停在收藏時重新載入：背景算好的卡才看得到。別的頁不動（可能正在打字）
    func refresh() {
        guard status == .loaded, let webView, ServerAPI.isCollection(webView.url) else { return }
        webView.reload()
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
        readyTimer?.cancel()
    }

    func webView(_ webView: WKWebView, didFinish navigation: WKNavigation!) {
        status = .loaded
        readyTimer?.cancel()
        readyTimer = Task { [weak self] in
            try? await Task.sleep(nanoseconds: ShellModel.readyWait)
            guard let self, !Task.isCancelled else { return }
            self.showScanButton = !self.pageReady
        }
    }

    func webView(_ webView: WKWebView, didFailProvisionalNavigation navigation: WKNavigation!, withError error: Error) {
        report(error)
    }

    func webView(_ webView: WKWebView, didFail navigation: WKNavigation!, withError error: Error) {
        report(error)
    }

    func webViewWebContentProcessDidTerminate(_ webView: WKWebView) {
        webView.reload()
    }

    private func report(_ error: Error) {
        let e = error as NSError
        // 被下一次載入取代（例如按了重試）會丟「已取消」；導到 tcggrader:// 被我們擋下來會丟「被政策中斷」（WebKit 102）
        if (e.domain == NSURLErrorDomain && e.code == NSURLErrorCancelled) || (e.domain == "WebKitErrorDomain" && e.code == 102) { return }
        let api = (error as? URLError).map(APIError.network) ?? APIError(message: "網頁打不開", advice: error.localizedDescription)
        status = .unreachable(message: api.message, advice: api.advice)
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
    @EnvironmentObject private var draft: Draft
    @EnvironmentObject private var outbox: Outbox
    @AppStorage(ServerAPI.addressKey) private var address = ServerAPI.defaultAddress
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
            case .unreachable(let message, let advice):
                UnreachableView(message: message, advice: advice, address: address,
                                retry: { shell.load(address: address) }, settings: openSettings, scan: { openCapture(nil) })
            case .idle, .loading:
                VStack(spacing: 16) {
                    ProgressView("連線到 Mac…")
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
        .safeAreaInset(edge: .top, spacing: 0) { OutboxChip { shell.open($0) } }     // 把網頁往下推，不蓋住它
        .task {
            shell.launch(address: address)                 // 第一個畫面出來以後才建網頁、連 Mac
            #if DEBUG
            // 模擬器截圖用：xcrun simctl launch … -debugCapture front|done / -debugCaptureCard <編號> / -debugSettings
            let args = UserDefaults.standard
            if args.string(forKey: "debugCapture") != nil { openCapture(nil) }
            if let card = args.string(forKey: "debugCaptureCard") { openCapture(card) }   // 「再掃一次這張卡」
            if args.bool(forKey: "debugSettings") { openSettings() }
            #endif
        }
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
            guard shown else { return }
            outboxBefore = outbox.cards
            addressBeforeSettings = address
        }
        .fullScreenCover(item: $capture, onDismiss: {
            let now = Outbox.address                       // 在拍攝畫面的設定裡改的：這裡的 address 還是打開時的那一個（模擬器看到的）
            if now != addressBeforeSettings { shell.load(address: now) }
            else if outbox.cards != outboxBefore { shell.refresh() }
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
            if address != addressBeforeSettings { outbox.kick() }
            if address != addressBeforeSettings || shell.status != .loaded { shell.load(address: address) }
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

    private func openSettings() {
        addressBeforeSettings = address
        showSettings = true
    }
}

/// 連不上 Mac 時的畫面。拍照不用 Mac，分析要。
struct UnreachableView: View {
    let message: String
    let advice: String
    let address: String
    let retry: () -> Void
    let settings: () -> Void
    let scan: () -> Void

    var body: some View {
        ScrollView {
            VStack(spacing: 16) {
                Image(systemName: "wifi.exclamationmark").font(.system(size: 44)).foregroundStyle(.orange)
                Text("連不上 Mac").font(.title2.bold())
                if message != "連不上 Mac" { Text(message).multilineTextAlignment(.center) }
                Text("Mac 的位址：\(address)").font(.callout.monospaced())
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
