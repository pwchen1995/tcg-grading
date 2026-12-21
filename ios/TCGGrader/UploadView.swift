import SwiftUI

/// 上傳（每個檔案一條進度），放在完成頁裡。一出現就開始傳；傳好了 UploadModel.phase 變成 .done(頁面)，由完成頁交給首頁的網頁打開。
struct UploadPanel: View {
    @ObservedObject var model: UploadModel
    let address: String
    let finished: (URL) -> Void
    @EnvironmentObject private var draft: Draft
    @State private var shown: [Slot] = []

    var body: some View {
        VStack(alignment: .leading, spacing: 10) {
            HStack(alignment: .firstTextBaseline) {
                Text(title).font(.system(size: 17, weight: .heavy))
                Spacer()
                Text(address).font(.system(size: 11)).foregroundStyle(Theme.ink2)
            }
            ForEach(shown) { slot in
                let failed = isFailed(slot)
                VStack(alignment: .leading, spacing: 4) {
                    HStack {
                        Text(slot.title).font(.system(size: 14, weight: .semibold))
                        Spacer()
                        Text(status(slot)).font(Theme.num(15)).foregroundStyle(failed ? Theme.dmg : Theme.ink2)
                    }
                    ProgressView(value: value(slot)).tint(failed ? Theme.dmg : Theme.cyan)
                    if failed && model.rejected {
                        Button("刪掉這個檔案", role: .destructive) { draft.remove(slot) }
                            .font(.system(size: 13)).foregroundStyle(Theme.dmg)
                    }
                }
            }
            if model.phase == .running {
                Text(model.step + "…　上傳時請不要離開 app 或鎖螢幕。").font(.system(size: 12)).foregroundStyle(Theme.ink2)
            }
            if case .done(let page) = model.phase, !model.skipped.isEmpty {
                // 條紋影片沒傳成（Mac 拒收或斷線）：不擋其他檔案，影片留在手機裡
                Text("條紋掃描的影片沒有傳成；其他檔案照常分析。").font(.system(size: 14, weight: .semibold)).foregroundStyle(Theme.amb)
                if model.kept.isEmpty {
                    Text("這段影片沒有留下來（搬檔案失敗）。").font(.system(size: 12)).foregroundStyle(Theme.ink2)
                } else {
                    Text("影片留在手機裡：「檔案」app →「我的 iPhone」→「TCG 預評」→「\(Draft.labFolderName)」，可以用 AirDrop 傳到 Mac（影片和同名的 .json 一起傳）。")
                        .font(.system(size: 12))
                }
                Button { finished(page) } label: { Text("看結果").frame(maxWidth: .infinity) }.buttonStyle(SquareButton())
            }
            if case .failed(let error) = model.phase {
                Text(error.message).font(.system(size: 15, weight: .bold)).foregroundStyle(Theme.dmg)
                if !error.advice.isEmpty { Text(error.advice).font(.system(size: 13)) }
                if let problem = draft.problem { Text(problem).font(.system(size: 13)).foregroundStyle(Theme.amb) }
                Button { Task { await model.run(draft: draft, address: address) } } label: { Text("再試一次").frame(maxWidth: .infinity) }
                    .buttonStyle(SquareButton())
                    .disabled(draft.problem != nil)
                Text(model.rejected
                     ? "Mac 不收這個檔案，再試一次也一樣：刪掉它，或點上面那一格換一個。其他檔案都還在手機裡。"
                     : "檔案都還在手機裡，沒有不見。已經傳到 Mac 的不會重傳。")
                    .font(.system(size: 12)).foregroundStyle(Theme.ink2)
            }
        }
        .padding(12)
        .overlay(Rectangle().stroke(Theme.ink, lineWidth: 1.5))
        .task {
            let labOn = Lab.fringeOn(.standard)                        // 開關關著的條紋影片不傳，也不列
            shown = Slot.allCases.filter { draft.files[$0] != nil && ScanFlow.uploads($0, labOn: labOn) }   // 傳好以後手機的檔案會刪掉，清單要留著
            await model.run(draft: draft, address: address)
        }
    }

    private var title: String {
        switch model.phase {
        case .idle, .running: return "上傳中"
        case .done: return "傳好了"
        case .failed: return "上傳沒成功"
        }
    }

    private func isSent(_ slot: Slot) -> Bool {
        if case .done = model.phase { return !model.skipped.contains(slot) }   // 傳好以後手機上的紀錄清掉了
        return draft.memo.current?.sent.contains(slot.rawValue) == true
    }

    private func isFailed(_ slot: Slot) -> Bool {
        if case .failed = model.phase { return model.failedSlot == slot }
        return false
    }

    private func value(_ slot: Slot) -> Double {
        isSent(slot) ? 1 : (model.progress[slot] ?? 0)
    }

    private func status(_ slot: Slot) -> String {
        if model.skipped.contains(slot) { return "沒傳成，略過" }
        if isSent(slot) { return "已在 Mac 上" }
        if isFailed(slot) { return model.rejected ? "被 Mac 拒收" : "沒傳成" }
        guard let p = model.progress[slot] else { return "等待中" }
        return "\(Int(p * 100))%"
    }
}
