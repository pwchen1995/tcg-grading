import SwiftUI

@main
struct TCGGraderApp: App {
    @StateObject private var draft = Draft()

    var body: some Scene {
        WindowGroup {
            HomeShell().environmentObject(draft)
        }
    }
}

/// 掃描（原生）：這張卡的四個檔案各自的狀態，和「照順序拍」「上傳並分析」兩顆按鈕。
/// 從首頁的網頁（或首頁的「掃描」按鈕）打開；傳好了交給 finished，首頁的網頁會打開結果頁。
struct HomeView: View {
    let finished: (URL) -> Void
    @EnvironmentObject private var draft: Draft
    @Environment(\.dismiss) private var dismiss
    @AppStorage(ServerAPI.addressKey) private var address = ServerAPI.defaultAddress
    @State private var capture: CaptureStart?
    @State private var fringe: Slot?                  // 條紋掃描（實驗）要拍哪一面
    @State private var showSettings = false
    @State private var uploading = false
    @State private var confirmClear = false

    var body: some View {
        NavigationStack {
            List {
                Section {
                    ForEach(Slot.steps) { slot in row(slot) }
                } header: {
                    Text("這張卡")
                } footer: {
                    Text("至少要有一張照片，只拍一面也可以分析。掃光影片可以不拍，但建議拍：壓痕是光影，單張照片常常看不到。")
                }
                Section {
                    ForEach([Slot.frontFringe, .backFringe]) { slot in row(slot) }
                } header: {
                    Text("條紋掃描（實驗）")
                } footer: {
                    Text("新的拍法，可以不拍：手機螢幕朝下拿在卡片上方，螢幕放會動的條紋，前鏡頭錄卡片上的倒影，用來找凹痕、刮痕、指紋。一面錄一次 8 秒。Mac 這一版可能還不收，上傳時會略過，不影響其他檔案。")
                }
                Section {
                    Button("照順序拍（正面 → 背面）") { capture = CaptureStart(slot: .front, single: false) }
                    Button("上傳並分析") { uploading = true }
                        .disabled(draft.problem != nil)
                    if let problem = draft.problem, !draft.files.isEmpty {
                        Text(problem).font(.footnote).foregroundStyle(.orange)
                    }
                    if !draft.files.isEmpty {
                        Button("全部清掉", role: .destructive) { confirmClear = true }
                    }
                } footer: {
                    Text("會傳到 Mac：\(address)（右上角齒輪可以改）")
                }
            }
            .navigationTitle("掃描")
            #if DEBUG
            .task {
                if let raw = UserDefaults.standard.string(forKey: "debugCapture"), let slot = Slot(rawValue: raw) {
                    if slot.isFringe { fringe = slot } else { capture = CaptureStart(slot: slot, single: false) }
                }
            }
            #endif
            .toolbar {
                ToolbarItem(placement: .topBarLeading) {
                    Button("關閉") { dismiss() }
                }
                ToolbarItem(placement: .topBarTrailing) {
                    Button { showSettings = true } label: { Image(systemName: "gearshape") }
                        .accessibilityLabel("設定")
                }
            }
            .navigationDestination(isPresented: $uploading) { UploadView(address: address, finished: finished) }
            .fullScreenCover(item: $capture) { CaptureView(start: $0) }
            .background {
                // 另一個 fullScreenCover 掛在別的 view 上，和上面那個不互相干擾
                Color.clear.fullScreenCover(item: $fringe) { FringeScanView(slot: $0) }
            }
            .sheet(isPresented: $showSettings) { SettingsView() }
            .confirmationDialog("還沒上傳的照片和影片都會刪掉", isPresented: $confirmClear, titleVisibility: .visible) {
                Button("全部清掉", role: .destructive) {
                    draft.clear()
                    Task { await UploadModel.purge(draft) }   // Mac 上那一筆沒算過的也刪掉
                }
                Button("先不要", role: .cancel) {}
            }
        }
    }

    private func row(_ slot: Slot) -> some View {
        HStack(spacing: 12) {
            Button {
                if slot.isFringe { fringe = slot } else { capture = CaptureStart(slot: slot, single: true) }
            } label: {
                HStack(spacing: 12) {
                    Image(systemName: draft.files[slot] != nil ? "checkmark.circle.fill" : (slot.isFringe ? "rectangle.split.3x1" : (slot.isVideo ? "video" : "camera")))
                        .foregroundStyle(draft.files[slot] != nil ? Color.green : Color.accentColor)
                        .frame(width: 28)
                    VStack(alignment: .leading, spacing: 2) {
                        Text(slot.title).foregroundStyle(Color.primary)
                        Text(draft.notes[slot] ?? "還沒有").font(.footnote).foregroundStyle(.secondary)
                        if let warning = draft.warnings[slot] {
                            Text(warning).font(.footnote).foregroundStyle(.orange)
                        }
                    }
                    Spacer(minLength: 0)
                }
                .contentShape(Rectangle())
            }
            if draft.files[slot] != nil {
                Button(role: .destructive) {
                    draft.remove(slot)
                    Task { await UploadModel.purge(draft) }
                } label: { Image(systemName: "trash") }
                    .accessibilityLabel("刪掉" + slot.title)
            }
        }
        .buttonStyle(.borderless)
    }
}
