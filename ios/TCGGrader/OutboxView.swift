import SwiftUI

/// 上面那一條：還有幾張在等、在傳、在算。點了打開清單。寄件匣空的就不顯示。
struct OutboxChip: View {
    @EnvironmentObject private var outbox: Outbox
    /// 拍攝畫面上面那一列用的：矮一點、靠左
    var small = false
    /// 打開 Mac 上那一頁（和傳好以後打開的一樣）
    let open: (URL) -> Void
    @State private var listing = false

    var body: some View {
        if let text = OutboxRecord.chip(outbox.cards, uploading: outbox.uploading?.id, offline: outbox.offline) {
            Button { listing = true } label: {
                HStack(spacing: 6) {
                    Text(text).font(.system(size: 13, weight: .bold)).lineLimit(1).minimumScaleFactor(0.7)
                    Image(systemName: "chevron.right").font(.system(size: 11, weight: .bold))
                }
                .foregroundStyle(Theme.paper)
                .padding(.horizontal, small ? 8 : 12)
                .frame(minHeight: small ? 20 : 32)
                .background(OutboxRecord.allDone(outbox.cards) ? Theme.ok : Theme.ink)
                .frame(maxWidth: small ? nil : .infinity, minHeight: small ? 20 : 44)
                .contentShape(Rectangle().scale(x: 1, y: small ? 2.2 : 1))      // 看起來矮，手指點得到的範圍還是 44 高；左右不加，不然會蓋到返回鍵
            }
            .buttonStyle(.plain)
            .accessibilityHint("打開清單")
            .sheet(isPresented: $listing) {
                OutboxList { page in
                    listing = false
                    open(page)
                }
                .environmentObject(outbox)
            }
            #if DEBUG
            .task { if UserDefaults.standard.bool(forKey: "debugOutboxList") { listing = true } }   // 模擬器截圖用：打開清單
            #endif
        }
    }
}

/// 清單：新的在上面。每張一個小圖、現在的狀態；沒成功的可以再試；Mac 收下的點了看那一頁。
struct OutboxList: View {
    @EnvironmentObject private var outbox: Outbox
    @Environment(\.dismiss) private var dismiss
    @AppStorage(ServerAPI.addressKey) private var address = ServerAPI.defaultAddress
    let open: (URL) -> Void
    @State private var deleting: OutboxRecord?

    var body: some View {
        VStack(spacing: 0) {
            HStack {
                Text("背景上傳").font(.system(size: 19, weight: .heavy))
                Spacer()
                Button("關閉") { dismiss() }.buttonStyle(SquareButton(filled: false))
            }
            .padding(16)
            ScrollView {
                LazyVStack(spacing: 0) {
                    ForEach(outbox.cards.reversed()) { card in
                        row(card)
                        Rectangle().fill(Theme.rule).frame(height: 1)
                    }
                }
                .padding(.horizontal, 16)
            }
        }
        .background(Theme.paper.ignoresSafeArea())
        .foregroundStyle(Theme.ink)
        .onAppear { outbox.listing = true }
        .onDisappear { outbox.listing = false }
        .confirmationDialog("刪掉這張卡的照片和影片？", isPresented: Binding(
            get: { deleting != nil }, set: { if !$0 { deleting = nil } }), titleVisibility: .visible, presenting: deleting) { card in
            Button("刪掉", role: .destructive) { outbox.remove(card.id) }
            Button("先不要", role: .cancel) {}
        } message: { _ in
            Text("手機裡的這幾個檔案會刪掉，救不回來。")
        }
    }

    private func row(_ card: OutboxRecord) -> some View {
        let sending = outbox.uploading.flatMap { $0.id == card.id ? $0.fraction : nil }
        let bad = sending == nil && (card.problem != nil || card.failed)
        return HStack(spacing: 12) {
            Button {
                if let id = card.scan?.id, let page = ServerAPI(address: address)?.resultURL(scan: id) { open(page) }
            } label: {
                HStack(spacing: 12) {
                    OutboxPicture(url: outbox.picture(card))
                    VStack(alignment: .leading, spacing: 4) {
                        Text(card.created.formatted(date: .omitted, time: .shortened) + (card.card == nil ? " 拍的卡" : " 再掃一次的卡"))
                            .font(.system(size: 14, weight: .heavy))
                        Text(card.stateText(uploading: sending)).font(.system(size: 13))
                            .foregroundStyle(bad ? Theme.dmg : card.mac == .done ? Theme.ok : Theme.ink2)
                            .multilineTextAlignment(.leading)
                    }
                    Spacer(minLength: 0)
                    if card.opens { Image(systemName: "chevron.right").foregroundStyle(Theme.ink2) }
                }
                .contentShape(Rectangle())
            }
            .buttonStyle(.plain)
            .allowsHitTesting(card.opens)                    // 不用 disabled：整列會變淡，字看不清楚
            if bad || card.mac == .elsewhere || (sending == nil && card.retriesItself) {
                VStack(spacing: 6) {
                    if !bad && !card.onMac {                 // 還在等：沒有可以再試的
                    } else if card.droppable != nil {
                        Button("不傳這段影片") { outbox.drop(card.id) }.buttonStyle(SquareButton(filled: false, color: Theme.cyan))
                    } else if card.mac == nil || card.mac == .failed {
                        Button("再試一次") { outbox.retry(card.id) }.buttonStyle(SquareButton(filled: false, color: Theme.cyan))
                    }
                    if card.onMac {
                        Button("拿掉") { outbox.remove(card.id) }.font(.system(size: 13)).frame(minHeight: 32)       // 手機上已經沒有檔案，只是不列了
                    } else {
                        Button("刪掉") { deleting = card }.font(.system(size: 13)).foregroundStyle(Theme.dmg).frame(minHeight: 32)
                    }
                }
            }
        }
        .padding(.vertical, 10)
    }
}

/// 那張卡正面的小圖
private struct OutboxPicture: View {
    let url: URL?
    @State private var image: UIImage?

    var body: some View {
        ZStack {
            Theme.slab
            if let image { Image(uiImage: image).resizable().scaledToFit() }
        }
        .frame(width: 44, height: 60)
        .task {
            guard let url, image == nil else { return }
            image = await Task.detached { DonePage.thumb(url) }.value
        }
        .accessibilityHidden(true)
    }
}
