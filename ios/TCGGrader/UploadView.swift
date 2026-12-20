import SwiftUI

/// 上傳（每個檔案一條進度）→ 成功後交給 finished（首頁的網頁打開 <伺服器>/#/scan/<編號>）。
struct UploadView: View {
    let address: String
    let finished: (URL) -> Void
    @EnvironmentObject private var draft: Draft
    @StateObject private var model = UploadModel()

    var body: some View {
        progressList
            .navigationTitle(model.phase == .running || model.phase == .idle ? "上傳中" : (isDone ? "傳好了" : "上傳沒成功"))
            .navigationBarTitleDisplayMode(.inline)
            .task { await model.run(draft: draft, address: address) }
            .onChange(of: model.phase) { _, phase in
                // 有略過條紋影片時先停在這一頁，讓人看到那一行，再自己按「看結果」
                if case .done(let page) = phase, model.skipped.isEmpty { finished(page) }
            }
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
            if case .done(let page) = model.phase, !model.skipped.isEmpty {
                Section {
                    Text("條紋掃描（實驗）的影片 Mac 這一版還不收，沒有傳；其他檔案照常分析。")
                        .foregroundStyle(.orange)
                    if model.kept.isEmpty {
                        Text("這段影片沒有留下來（搬檔案失敗）。").font(.footnote).foregroundStyle(.secondary)
                    } else {
                        Text("影片留在手機裡：「檔案」app →「我的 iPhone」→「TCG 預評」→「\(Draft.labFolderName)」，可以用 AirDrop 傳到 Mac（影片和同名的 .json 一起傳）。")
                            .font(.footnote)
                    }
                    Button("看結果") { finished(page) }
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
        if model.skipped.contains(slot) { return "Mac 還不收，略過" }
        if isFailed(slot) { return model.rejected ? "被 Mac 拒收" : "沒傳成" }
        guard let p = model.progress[slot] else { return "等待中" }
        return "\(Int(p * 100))%"
    }
}
