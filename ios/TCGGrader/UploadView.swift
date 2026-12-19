import SwiftUI
import WebKit

/// 上傳（每個檔案一條進度）→ 成功後在同一頁用網頁版的結果頁顯示結果。
struct UploadView: View {
    let address: String
    @EnvironmentObject private var draft: Draft
    @StateObject private var model = UploadModel()

    var body: some View {
        Group {
            if case .done(let page) = model.phase {
                ResultView(page: page)
            } else {
                progressList
            }
        }
        .navigationTitle(model.phase == .running || model.phase == .idle ? "上傳中" : (isDone ? "結果" : "上傳沒成功"))
        .navigationBarTitleDisplayMode(.inline)
        .task { await model.run(draft: draft, address: address) }
    }

    private var isDone: Bool {
        if case .done = model.phase { return true }
        return false
    }

    private var progressList: some View {
        List {
            Section {
                ForEach(Slot.allCases.filter { draft.files[$0] != nil }) { slot in
                    let failed = isFailed(slot)
                    VStack(alignment: .leading, spacing: 6) {
                        HStack {
                            Text(slot.title)
                            Spacer()
                            Text(status(slot)).foregroundStyle(failed ? Color.red : Color.secondary)
                        }
                        ProgressView(value: value(slot)).tint(failed ? .red : nil)
                        if failed && model.rejected {
                            Button("刪掉這個檔案", role: .destructive) { draft.remove(slot) }
                                .buttonStyle(.borderless)
                        }
                    }
                }
            } header: {
                Text("傳到 \(address)")
            } footer: {
                if model.phase == .running {
                    Text(model.step + "…\n上傳時請不要離開 app 或鎖螢幕。")
                }
            }
            if case .failed(let error) = model.phase {
                Section {
                    Text(error.message).font(.headline).foregroundStyle(.red)
                    if !error.advice.isEmpty { Text(error.advice) }
                    if let problem = draft.problem {
                        Text(problem).foregroundStyle(.orange)
                    }
                    Button("再試一次") { Task { await model.run(draft: draft, address: address) } }
                        .disabled(draft.problem != nil)
                } footer: {
                    Text(model.rejected
                         ? "Mac 不收這個檔案，再試一次也一樣：刪掉它，或回首頁換一個。其他檔案都還在手機裡。"
                         : "檔案都還在手機裡，沒有不見。已經傳到 Mac 的不會重傳。")
                }
            }
        }
    }

    private func isSent(_ slot: Slot) -> Bool {
        draft.memo.current?.sent.contains(slot.rawValue) == true
    }

    private func isFailed(_ slot: Slot) -> Bool {
        if case .failed = model.phase { return model.failedSlot == slot }
        return false
    }

    private func value(_ slot: Slot) -> Double {
        isSent(slot) ? 1 : (model.progress[slot] ?? 0)
    }

    private func status(_ slot: Slot) -> String {
        if isSent(slot) { return "已在 Mac 上" }
        if isFailed(slot) { return model.rejected ? "被 Mac 拒收" : "沒傳成" }
        guard let p = model.progress[slot] else { return "等待中" }
        return "\(Int(p * 100))%"
    }
}

/// 結果頁 = Mac 的網頁版 <伺服器>/#/scan/<編號>，原封不動放進來；它自己會每秒問一次算完沒。
struct ResultView: View {
    let page: URL
    @State private var failure: String?
    @State private var loading = true
    @State private var attempt = 0

    /// 網頁版的底色（app.css 的 --bg），載入中和頁面下面的空白才不會是一片白
    static let pageColor = Color(red: 0x11 / 255, green: 0x11 / 255, blue: 0x11 / 255)

    var body: some View {
        ZStack {
            ResultView.pageColor.ignoresSafeArea()
            WebPage(url: page, attempt: attempt, loading: $loading, failure: $failure)
                .ignoresSafeArea(edges: .bottom)
            if loading && failure == nil {
                ProgressView("讀取結果頁…").tint(.white).foregroundStyle(.white)
            }
            if let failure {
                VStack(spacing: 12) {
                    Text("結果頁打不開").font(.headline)
                    Text(failure).multilineTextAlignment(.center)
                    Text("檔案已經傳到 Mac 了，結果會留在 Mac 的「紀錄」裡。").font(.footnote).foregroundStyle(.secondary).multilineTextAlignment(.center)
                    Button("再試一次") {
                        self.failure = nil
                        loading = true
                        attempt += 1
                    }
                    .buttonStyle(.borderedProminent)
                }
                .padding(24)
                .frame(maxWidth: .infinity, maxHeight: .infinity)
                .background(Color(.systemBackground))
            }
        }
        .toolbarBackground(ResultView.pageColor, for: .navigationBar)   // 上面那一條也跟網頁一樣是深色，標題才看得到
        .toolbarBackground(.visible, for: .navigationBar)
        .toolbarColorScheme(.dark, for: .navigationBar)
    }
}

struct WebPage: UIViewRepresentable {
    let url: URL
    let attempt: Int
    @Binding var loading: Bool
    @Binding var failure: String?

    func makeCoordinator() -> Coordinator { Coordinator(self) }

    func makeUIView(context: Context) -> WKWebView {
        let view = WKWebView(frame: .zero, configuration: WKWebViewConfiguration())
        view.isOpaque = false
        view.backgroundColor = UIColor(ResultView.pageColor)
        view.scrollView.backgroundColor = UIColor(ResultView.pageColor)
        view.navigationDelegate = context.coordinator
        view.load(URLRequest(url: url))
        return view
    }

    func updateUIView(_ view: WKWebView, context: Context) {
        context.coordinator.parent = self
        if context.coordinator.attempt != attempt {      // 按了「再試一次」
            context.coordinator.attempt = attempt
            view.load(URLRequest(url: url))
        }
    }

    final class Coordinator: NSObject, WKNavigationDelegate {
        var parent: WebPage
        var attempt = 0
        init(_ parent: WebPage) { self.parent = parent }

        func webView(_ webView: WKWebView, didFinish navigation: WKNavigation!) {
            parent.loading = false
        }

        func webView(_ webView: WKWebView, didFailProvisionalNavigation navigation: WKNavigation!, withError error: Error) {
            report(error)
        }

        func webView(_ webView: WKWebView, didFail navigation: WKNavigation!, withError error: Error) {
            report(error)
        }

        private func report(_ error: Error) {
            // 一次載入被下一次載入取代（例如按了再試一次）時會丟「已取消」，頁面本身沒事
            if (error as NSError).code == NSURLErrorCancelled { return }
            let e = (error as? URLError).map(APIError.network) ?? APIError(message: error.localizedDescription, advice: "")
            parent.loading = false
            parent.failure = e.message + "。" + e.advice
        }
    }
}
