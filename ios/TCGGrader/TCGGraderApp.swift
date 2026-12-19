import SwiftUI

@main
struct TCGGraderApp: App {
    @StateObject private var draft = Draft()

    var body: some Scene {
        WindowGroup {
            HomeView().environmentObject(draft)
        }
    }
}

/// 首頁：這張卡的四個檔案各自的狀態，和「照順序拍」「上傳並分析」兩顆按鈕。
struct HomeView: View {
    @EnvironmentObject private var draft: Draft
    @AppStorage(ServerAPI.addressKey) private var address = ServerAPI.defaultAddress
    @State private var capture: CaptureStart?
    @State private var showSettings = false
    @State private var uploading = false
    @State private var confirmClear = false

    var body: some View {
        NavigationStack {
            List {
                Section {
                    ForEach(Slot.allCases) { slot in row(slot) }
                } header: {
                    Text("這張卡")
                } footer: {
                    Text("至少要有一張照片，只拍一面也可以分析。掃光影片可以不拍，但建議拍：壓痕是光影，單張照片常常看不到。")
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
            .navigationTitle("TCG 預評")
            .toolbar {
                ToolbarItem(placement: .topBarTrailing) {
                    Button { showSettings = true } label: { Image(systemName: "gearshape") }
                        .accessibilityLabel("設定")
                }
            }
            .navigationDestination(isPresented: $uploading) { UploadView(address: address) }
            .fullScreenCover(item: $capture) { CaptureView(start: $0) }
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
            Button { capture = CaptureStart(slot: slot, single: true) } label: {
                HStack(spacing: 12) {
                    Image(systemName: draft.files[slot] != nil ? "checkmark.circle.fill" : (slot.isVideo ? "video" : "camera"))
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
