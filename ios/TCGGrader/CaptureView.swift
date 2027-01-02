import AVFoundation
import CoreMotion
import ImageIO
import SwiftUI

/// 和網頁同一套顏色和字（tcg_grader/web/app.css）：打樣紙的頁面、深色看板放卡片、一個製版青當可以按的顏色。
enum Theme {
    static func hex(_ v: UInt32) -> Color {
        Color(red: Double((v >> 16) & 0xff) / 255, green: Double((v >> 8) & 0xff) / 255, blue: Double(v & 0xff) / 255)
    }
    static let paper = hex(0xebebe6)
    static let ink = hex(0x141619)
    static let slab = hex(0x1d2025)
    static let cyan = hex(0x0a6f92)
    static let rule = hex(0xc4c5bf)
    static let ink2 = hex(0x4b4f56)
    static let dmg = hex(0xb8321a)
    static let ambHi = hex(0xf2b233)
    static let amb = hex(0x8a5d00)
    static let ok = hex(0x1f6e45)
    static let okHi = hex(0x5fc792)
    /// 數字（DIN Condensed）、標籤（Avenir Next Condensed）；中文用系統的蘋方
    static func num(_ size: CGFloat) -> Font { .custom("DINCondensed-Bold", size: size) }
    static func label(_ size: CGFloat) -> Font { .custom("AvenirNextCondensed-DemiBold", size: size) }
}

/// 方角的按鈕：ink = 實心（主要的那一顆），line = 框線
struct SquareButton: ButtonStyle {
    var filled = true
    var color = Theme.ink
    var foreground = Theme.paper
    /// 只有圖示的 44 × 44 方鈕：不加左右的留白
    var icon = false
    func makeBody(configuration: Configuration) -> some View {
        configuration.label
            .font(.system(size: 15, weight: .semibold))
            .frame(minHeight: 44)
            .padding(.horizontal, icon ? 0 : 16)
            .foregroundStyle(filled ? foreground : color)
            .background(filled ? color : Color.clear)
            .overlay(Rectangle().stroke(color, lineWidth: 1.5))
            .opacity(configuration.isPressed ? 0.7 : 1)
            .offset(y: configuration.isPressed ? 1 : 0)
    }
}

/// 一次掃描：一個畫面走完。上面是步驟列（正面照 → 正面掃光 → 背面照 → 背面掃光 → 完成），中間是深色看板上的取景，
/// 拍好一步就自己走到下一步；拍得不好就留在這一步、寫出原因重拍。每一步都可以略過，點步驟列可以回去重拍。
/// 最後一步拍好就放進寄件匣（Outbox，在背景傳），馬上回到正面照拍下一張。
/// 完成頁只有拍到一半再打開、點步驟列的「完成」、還缺照片，或設定 →「實驗室」打開條紋掃描時才會到：四格拍了什麼、上傳並分析；條紋影片只在這裡問一次。
/// finished：從背景上傳的清單點了一張（網頁打開那一頁）。
/// 返回（左上角）一律回上一層（我的收藏），拍好的都留在手機裡，下次打開接著用。
struct ScanRun: View {
    let finished: (URL) -> Void
    @EnvironmentObject private var draft: Draft
    @Environment(\.dismiss) private var dismiss
    @AppStorage(LensChoice.key) private var lensChoice = LensChoice.auto.rawValue
    @EnvironmentObject private var outbox: Outbox
    @EnvironmentObject private var camera: CameraController
    /// 這一次打開（相機是整個 app 共用的）。關掉以後才拍好的那一張照樣存，但是不再動相機
    @State private var visit = UUID()
    private var closed: Bool { camera.user != visit }
    private var level: LevelMonitor { camera.level }
    /// 現在在哪一步；nil = 完成頁
    @State private var step: Slot?
    @State private var opened = false
    @State private var skipped: Set<Slot> = []
    /// 剛拍好的那一個（看板上停一下，或拍得不好時等人決定）
    @State private var shot: Captured?
    @State private var shotImage: UIImage?
    @State private var problems: [String] = []
    @State private var override = false               // 「還是要拍」：太遠／太近也讓他拍
    @State private var picking = false
    /// 相簿選的那一個還在讀（取消它就不等了）
    @State private var loading: Progress?
    /// 最後一個檔案正在檢查、放進寄件匣（一瞬間）
    @State private var closing = false
    @State private var failure: String?
    @State private var fringe: Slot?
    @State private var fringeOffer = true
    /// 「已放到背景」那一行，幾秒後自己消失
    @State private var notice: String?
    @State private var lowDisk: String?
    @State private var confirmClear = false
    @State private var showSettings = false
    @State private var advance: Task<Void, Never>?

    init(finished: @escaping (URL) -> Void) {
        self.finished = finished
    }

    var body: some View {
        VStack(spacing: 0) {
            topBar
            StepRail(current: step, have: Set(draft.files.keys), skipped: skipped) { jump($0) }
                .allowsHitTesting(loading == nil && !closing && !camera.busy)          // 檔案還在路上、還在拍：換一步的話會放錯格
            if let step {
                board(step)
            } else {
                DonePage(skipped: skipped, fringeOffer: $fringeOffer, failure: failure, taking: camera.busy,
                         jump: jump, fringe: { fringe = $0 }, clear: { confirmClear = true }, upload: putAway)
                    .disabled(camera.busy)                                             // 返回以前按的那一張還沒放進來：先傳、先清掉的話它會變成下一張卡的
            }
        }
        .background(Theme.paper.ignoresSafeArea())
        .foregroundStyle(Theme.ink)
        .dynamicTypeSize(...DynamicTypeSize.xxxLarge)     // 全螢幕拍攝畫面：輔助大字會把按鈕和取景區擠壞，字級最大到 XXXL
        .task {
            guard !opened else { return }
            opened = true
            camera.open(visit)                                      // 這裡會比 onAppear 早跑
            _ = try? await outbox.finish()                          // 上次最後一個檔案拍好就被關掉的：先放進寄件匣
            var start = ScanFlow.opening(have: Set(draft.files.keys))
            #if DEBUG
            // 模擬器截圖用：-debugCapture front|back|front_sweep|back_sweep|done
            if let raw = UserDefaults.standard.string(forKey: "debugCapture") {
                start = raw == "done" ? nil : Slot(rawValue: raw) ?? start
            }
            #endif
            go(start)
            if camera.busy { await settle() }
        }
        .onAppear {
            camera.open(visit)
            if step != nil { level.start() }
            ScreenAwake.capture = true
        }
        .onDisappear {
            ScreenAwake.capture = false
            advance?.cancel()
            stopLoading()                                           // 晚到的檔案不能放進下一次打開時的那一格
            camera.close(visit)
        }
        .task(id: outbox.cards) {                                   // 打開時、放進一張或傳好一張時看一次；要問系統，不在主執行緒等
            let free = await Task.detached { ScanRun.freeBytes() }.value
            guard !Task.isCancelled else { return }
            lowDisk = OutboxRecord.lowDisk(freeBytes: free, waiting: outbox.cards.contains(where: \.retriesItself))
        }
        .task(id: notice) {
            guard notice != nil else { return }
            try? await Task.sleep(nanoseconds: 2_500_000_000)
            if !Task.isCancelled { withAnimation { notice = nil } }
        }
        .sheet(isPresented: $picking) {
            LibraryPicker(video: step?.isVideo ?? false, started: {
                picking = false
                loading = $0
            }) { result in
                picking = false
                loading = nil
                switch result {
                case .some(.success(let url)): keep(Captured(url: url, note: "從相簿選的"))
                case .some(.failure(let error as PlainError)): failure = error.text
                case .some(.failure(let error)): failure = "這個檔案拿不出來：" + error.localizedDescription
                case .none: break
                }
            }
            .ignoresSafeArea()
        }
        .fullScreenCover(item: $fringe, onDismiss: { StallWatch.screen = "scan:done" }) { FringeScanView(slot: $0).environmentObject(draft) }
        .sheet(isPresented: $showSettings, onDismiss: {
            outbox.kick()                                           // 可能改了位址：等著的不用再等下一次重試
            if let step { camera.start(step.isVideo ? .video : .photo, lens: lens) }
        }) {
            SettingsView()
        }
        .confirmationDialog("還沒上傳的照片和影片都會刪掉", isPresented: $confirmClear, titleVisibility: .visible) {
            Button("全部清掉", role: .destructive) {
                draft.clear()
                camera.resetSlab()
                skipped = []
                fringeOffer = true
                Task { await Outbox.purge(draft) }   // Mac 上那一筆沒算過的也刪掉
                go(.front)
            }
            Button("先不要", role: .cancel) {}
        }
    }

    private var lens: LensChoice { LensChoice(rawValue: lensChoice) ?? .auto }

    // MARK: 上面那一列

    private var topBar: some View {
        HStack(spacing: 12) {
            Button {
                camera.close(visit)                                // 不等畫面收完：這中間拍好的那一張不能再把相機打開
                dismiss()
            } label: {
                Image(systemName: "chevron.left").font(.system(size: 17, weight: .semibold)).frame(width: 44, height: 44)
            }
            .buttonStyle(SquareButton(filled: false, icon: true))
            .accessibilityLabel("回我的收藏（拍好的會留著）")
            VStack(alignment: .leading, spacing: 0) {
                if outbox.cards.isEmpty {
                    Text("SCAN").font(Theme.label(12)).tracking(1.7).foregroundStyle(Theme.ink2)
                } else {
                    OutboxChip(small: true, open: finished)      // 放在這裡：出現、消失時下面的框不會動
                }
                Text(draft.card == nil ? "掃描一張卡" : "再掃一次這張卡").font(.system(size: 19, weight: .heavy))
            }
            .frame(height: 44)
            Spacer(minLength: 0)
            Button { showSettings = true } label: {
                Image(systemName: "gearshape").font(.system(size: 17)).frame(width: 44, height: 44)
            }
            .buttonStyle(SquareButton(filled: false, icon: true))
            .accessibilityLabel("設定")
            .disabled(camera.busy)                                  // 關掉設定時相機會重開，正在錄的那一段會斷
        }
        .padding(.horizontal, 16)
        .padding(.top, 6)
        .padding(.bottom, 8)
    }

    // MARK: 看板（取景）

    private func board(_ step: Slot) -> some View {
        VStack(spacing: 0) {
            GeometryReader { geo in
                ZStack(alignment: .top) {
                    viewfinder(step, geo.size)
                    guidance(step).padding(.top, 10).padding(.horizontal, 12)
                    if let shot { ShotCard(step: step, shot: shot, image: shotImage, problems: problems).frame(maxHeight: .infinity) }
                    if let notice {
                        Chip(text: notice, color: Theme.okHi).frame(maxHeight: .infinity, alignment: .bottom).padding(.bottom, 72)   // 在框裡，不蓋住框下面那行字
                            .allowsHitTesting(false).transition(.opacity)
                    }
                }
            }
            controls(step)
        }
        .background(Theme.slab.ignoresSafeArea(edges: .bottom))
        .foregroundStyle(Theme.paper)
    }

    /// 預覽放大，讓「卡片放滿框」時框約佔看板寬度 78%。只放大預覽，不用數位變焦：照片還是感光元件的原像素，
    /// 拍完在手機上裁成框 + 四周留邊（LensPlan.cropMargin）。影片本來就用 videoZoomFactor 放大過，這裡只差一點。
    private func viewfinder(_ step: Slot, _ size: CGSize) -> some View {
        let aspect = step.isVideo ? 9.0 / 16.0 : 3.0 / 4.0
        let frameWidth = min(size.width * ScanRun.frameWidthShare, size.height * 0.80 * 63 / 88)
        let card = CGRect(x: (size.width - frameWidth) / 2, y: (size.height - frameWidth * 88 / 63) / 2 + 14,
                          width: frameWidth, height: frameWidth * 88 / 63)
        let imageWidth = camera.cardWidth.map { frameWidth / $0 } ?? size.width
        return ZStack {
            CameraPreview(view: camera.preview)              // 不管相機怎樣都在，還沒好就蓋住：框照樣畫，版面和真的一樣
                .frame(width: imageWidth, height: imageWidth / aspect)
                .position(x: size.width / 2, y: card.midY)
                .allowsHitTesting(false)                     // 預覽比看板大：clipped 只裁畫面、不裁觸控，不關掉會蓋住上面的返回、設定、步驟列
            if camera.state != .ready { Theme.slab }
            GuideFrame(card: card, video: step.isVideo, level: level, ready: canTake(step))
            if camera.state == .ready { LevelBubble(level: level).position(x: size.width / 2, y: card.midY) }   // 相機沒在跑時這裡有字
            switch camera.state {
            case .ready:
                EmptyView()
            case .starting:
                ProgressView("相機啟動中…").tint(Theme.paper).position(x: size.width / 2, y: card.midY)
            case .denied:
                VStack(spacing: 12) {
                    Text("沒有相機權限。到「設定 > TCG 預評」把相機打開，或用「相簿」。").multilineTextAlignment(.center)
                    Button("打開設定") {
                        if let url = URL(string: UIApplication.openSettingsURLString) { UIApplication.shared.open(url) }
                    }
                    .buttonStyle(SquareButton(color: Theme.paper, foreground: Theme.ink))
                }
                .frame(width: card.width - 24)
                .position(x: size.width / 2, y: card.midY)
            case .unavailable(let why):
                Text(why).multilineTextAlignment(.center).frame(width: card.width - 24).position(x: size.width / 2, y: card.midY)
            }
        }
        .frame(width: size.width, height: size.height)
        .clipped()
    }

    /// 卡片框比看板寬度
    static let frameWidthShare = 0.78

    /// 相機好了、而且（照片）現在的距離可以拍：手機平的時候框就變綠
    private func canTake(_ step: Slot) -> Bool {
        camera.state == .ready && (step.isVideo || (camera.live?.verdict ?? .ok) == .ok)
    }

    /// 看板最上面的一行：這一步要做什麼、手機現在離卡片多遠、照片會有幾 px/mm
    @ViewBuilder private func guidance(_ step: Slot) -> some View {
        VStack(spacing: 4) {
            // 空間不夠時換成那一句：放在同一個位置，框不會動
            Text(lowDisk ?? (step.isVideo
                 ? "卡片留在框裡，按紅鈕後慢慢轉動卡片，讓反光掃過整張卡。5 秒自己停。"
                 : "手機平放在卡片正上方，上下移動讓卡片（不是評級盒）四個邊貼齊框。"))
                .font(.system(size: 13, weight: lowDisk == nil ? .regular : .bold)).foregroundStyle(lowDisk == nil ? Theme.paper : Theme.ambHi)
                .multilineTextAlignment(.center)
            if !step.isVideo, camera.state == .ready {
                distanceChip
                Button { camera.setSlab(!camera.slab) } label: {
                    Label("卡片在評級盒裡", systemImage: camera.slab ? "checkmark.square.fill" : "square").font(.system(size: 13, weight: .semibold))
                        .padding(.vertical, 15).contentShape(Rectangle())       // 字高 16，手指點得到的有 46；外面減回來，版面不動
                }
                .padding(.vertical, -15)
                .foregroundStyle(Theme.paper)
                .accessibilityValue(camera.slab ? "是" : "不是")
            } else if !camera.distance.isEmpty {
                Chip(text: camera.distance, color: Theme.paper)
            }
            if camera.tooClose {                                    // 疊在看板上：出現、消失時框和快門不會動
                Chip(text: "鏡頭推到最近還在找焦點：手機拿高一點，讓卡片貼齊框。", color: Theme.ambHi).allowsHitTesting(false)
            }
        }
        .frame(maxWidth: .infinity)
        .shadow(color: .black.opacity(0.6), radius: 3)
    }

    @ViewBuilder private var distanceChip: some View {
        if let live = camera.live {
            switch live.verdict {
            case .ok:
                Chip(text: String(format: "離卡片約 %.1f 公分 · 照片約 %.0f px/mm", live.distanceMM / 10, live.pxPerMM), color: Theme.okHi)
            case .tooFar:
                Chip(text: String(format: "太遠：約 %.1f 公分、%.0f px/mm（要 %.0f）。再靠近，貼齊框", live.distanceMM / 10, live.pxPerMM,
                                  LensPlan.targetPhotoPxPerMM), color: Theme.ambHi)
            case .tooClose:
                Chip(text: String(format: live.slab ? "太近：約 %.1f 公分，評級盒的標籤會切掉。拿高一點" : "太近：約 %.1f 公分，卡片四周會切掉。拿高一點",
                                  live.distanceMM / 10), color: Theme.ambHi)
            }
        } else {
            Chip(text: camera.distance.isEmpty ? "把卡片放進框裡" : camera.distance + "：卡片貼齊框就是這個距離", color: Theme.paper)
        }
        if let planned = camera.plannedPxPerMM, planned < LensPlan.targetPhotoPxPerMM {
            Text(String(format: "這支手機最多 %.0f px/mm（目標 %.0f）", planned, LensPlan.targetPhotoPxPerMM)).font(.system(size: 12)).foregroundStyle(Theme.ambHi)
        }
    }

    /// 現在不給拍的原因（照片：太遠或太近，而且沒按「還是要拍」）
    private func blocked(_ step: Slot) -> Bool {
        guard !step.isVideo, !override, let live = camera.live else { return false }
        return live.verdict != .ok
    }

    private func controls(_ step: Slot) -> some View {
        VStack(spacing: 6) {
            if let failure {
                Text(failure).font(.system(size: 13)).foregroundStyle(Theme.ambHi)
            }
            if shot != nil && !problems.isEmpty {
                HStack(spacing: 10) {
                    Button("重拍") { retake() }
                        .buttonStyle(SquareButton(color: Theme.paper, foreground: Theme.ink)).frame(maxWidth: .infinity)
                    if draft.files[step].flatMap(Draft.tooBig) == nil {
                        Button("還是用這張") { moveOn() }
                            .buttonStyle(SquareButton(filled: false, color: Theme.paper)).frame(maxWidth: .infinity)
                    } else if step.isVideo {                     // 太大的 Mac 一定不收：不給用，影片可以不要
                        Button("略過") {
                            draft.remove(step)
                            skip(step)
                        }
                        .buttonStyle(SquareButton(filled: false, color: Theme.paper)).frame(maxWidth: .infinity)
                    }
                }
                .frame(height: 76)
            } else {
                HStack {
                    Button { if loading == nil { picking = true } else { stopLoading() } } label: { Text(loading == nil ? "相簿" : "取消讀取").frame(minWidth: 44, minHeight: 44, alignment: .leading).contentShape(Rectangle()) }
                        .font(.system(size: 15, weight: .semibold))
                        .frame(maxWidth: .infinity, alignment: .leading)
                        .disabled(camera.busy || shot != nil)
                    shutter(step)
                    Button { skip(step) } label: { Text(draft.files[step] == nil ? "略過" : "不換").frame(minWidth: 44, minHeight: 44, alignment: .trailing).contentShape(Rectangle()) }
                        .font(.system(size: 15, weight: .semibold))
                        .frame(maxWidth: .infinity, alignment: .trailing)
                        .disabled(loading != nil || camera.busy || shot != nil)
                }
                .frame(height: 76)
                if !step.isVideo {                                  // 這一行一直佔著位置：距離在邊界上跳來跳去時，框和快門不會跟著跳
                    let off = blocked(step) && !camera.busy
                    // 手指點得到的往上 7（再上去是快門）、往下 22（下面只有小字）；外面減回來，版面不動
                    Button { override = true } label: { Text("還是要拍").padding(.top, 7).padding(.bottom, 22).contentShape(Rectangle()) }
                        .padding(.top, -7).padding(.bottom, -22)
                        .font(.system(size: 13)).foregroundStyle(Theme.paper.opacity(0.75))
                        .opacity(off ? 1 : 0).allowsHitTesting(off).accessibilityHidden(!off)
                        .overlay { if camera.busy { Text(camera.progress).font(.system(size: 13, weight: .bold)).fixedSize() } }
                }
            }
            Text(camera.lockInfo.isEmpty ? camera.info : camera.lockInfo + "。" + camera.info)
                .font(.system(size: 10)).opacity(0.6).lineLimit(2).multilineTextAlignment(.center)
            Text(BuildStamp.text).font(.system(size: 9)).opacity(0.4)
        }
        .padding(.horizontal, 16)
        .padding(.bottom, 4)
        .padding(.top, 6)
    }

    @ViewBuilder private func shutter(_ step: Slot) -> some View {
        if camera.state != .ready || shot != nil {
            Color.clear.frame(width: 72, height: 72)
        } else if let since = camera.recordingSince {
            Button { camera.stopRecording() } label: {
                ZStack {
                    Circle().stroke(Theme.paper, lineWidth: 4)
                    RoundedRectangle(cornerRadius: 4).fill(Theme.dmg).frame(width: 28, height: 28)
                    TimelineView(.periodic(from: since, by: 0.1)) { t in
                        Text(String(format: "%.0f", max(0, ceil(CameraController.sweepSeconds - t.date.timeIntervalSince(since)))))
                            .font(Theme.num(17))
                    }
                }
                .frame(width: 72, height: 72)
            }
            .accessibilityLabel("停止錄影")
        } else {
            let off = blocked(step)
            Button {
                failure = nil
                let id = draft.take()
                let done: (Result<Captured, Error>) -> Void = { result in
                    guard draft.took(id) else {                  // 返回以後清掉重來了：這一張不是現在這張卡的
                        if case .success(let file) = result { try? FileManager.default.removeItem(at: file.url) }
                        return
                    }
                    switch result {
                    case .success(let file): keep(file)
                    case .failure(let error): failure = "沒拍成功：" + error.localizedDescription
                    }
                }
                if step.isVideo { camera.startRecording(done) } else { camera.capturePhoto(done) }
            } label: {
                ZStack {
                    Circle().stroke(Theme.paper, lineWidth: 4)
                    Circle().fill(step.isVideo ? Theme.dmg : Theme.paper).padding(7)
                    if camera.busy || loading != nil { ProgressView().tint(Theme.ink2) }
                }
                .frame(width: 72, height: 72)
                .opacity(off ? 0.35 : 1)
            }
            .disabled(loading != nil || camera.busy || off)
            .accessibilityLabel(off ? "先調整距離才能拍" : (step.isVideo ? "開始錄影" : "拍照"))
        }
    }

    // MARK: 動作

    /// 上一次打開時按了快門就返回、現在才拍好：等它放好再決定從哪一步開始（最後一張的話已經放進寄件匣了）
    private func settle() async {
        while camera.busy && !Task.isCancelled { try? await Task.sleep(nanoseconds: 100_000_000) }
        _ = try? await outbox.finish()
        guard !Task.isCancelled else { return }
        go(ScanFlow.opening(have: Set(draft.files.keys)))
    }

    /// 到某一步（nil = 完成頁）。相機跟著換模式；完成頁把相機關掉。畫面已經關了就不動。
    private func go(_ next: Slot?) {
        guard !closed else { return }
        advance?.cancel()
        shot = nil
        shotImage = nil
        problems = []
        override = false
        failure = nil
        step = next
        StallWatch.screen = "scan:" + (next?.rawValue ?? "done")
        if let next {
            level.start()
            camera.start(next.isVideo ? .video : .photo, lens: lens)
            #if DEBUG
            debugShot(next)
            #endif
        } else {
            level.stop()                                    // 完成頁沒有框和水平儀
            camera.stop()
        }
    }

    /// 不等相簿那一個了（只在 iCloud 的可能很久）。原檔還在相簿裡
    private func stopLoading() {
        loading?.cancel()
        loading = nil
    }

    private func jump(_ to: Slot?) {
        if let to { skipped.remove(to) }
        go(to)
    }

    private func skip(_ s: Slot) {
        if draft.files[s] == nil { skipped.insert(s) }
        advanceFrom(s)
    }

    private func retake() {
        guard let step else { return }
        go(step)
    }

    private func moveOn() {
        if let hint = ScanFlow.unseenHint(shot?.meta ?? [:]) { notice = hint }      // 看板上只停一秒多：到下一步再留一下
        if let step { advanceFrom(step) }
    }

    /// 下一步；四步都走完了就放進寄件匣，直接拍下一張
    private func advanceFrom(_ s: Slot) {
        let have = Set(draft.files.keys)
        if ScanFlow.putsAway(have: have, skipped: skipped, ready: draft.problem == nil, labOn: Lab.fringeOn(.standard)) {
            putAway()
        } else {
            go(ScanFlow.next(after: s, have: have, skipped: skipped))
        }
    }

    /// 這一張放進寄件匣（紀錄寫好才回來），相機馬上可以拍下一張
    private func putAway() {
        do {
            try outbox.put()
        } catch {
            putFailed(error)
            return
        }
        nextCard()
    }

    private func putFailed(_ error: Error) {
        go(nil)
        failure = "放不進背景上傳：" + error.localizedDescription + "。檔案都還在，再按一次。"
    }

    private func nextCard() {
        camera.resetSlab()
        skipped = []
        fringeOffer = true
        // 最後拍的是照片：那一句還沒看到就換了，接在一起說
        notice = [ScanFlow.unseenHint(shot?.meta ?? [:]), "這張已放到背景上傳，可以拍下一張"].compactMap { $0 }.joined(separator: "\n")
        go(.front)
    }

    /// 手機還剩多少空間（算上系統可以自己清掉的）
    nonisolated private static func freeBytes() -> Int64? {
        #if DEBUG
        // 模擬器截圖用：-debugFreeBytes 500000000（假裝只剩這麼多）
        if let fake = UserDefaults.standard.string(forKey: "debugFreeBytes") { return Int64(fake) }
        #endif
        return try? URL.applicationSupportDirectory.resourceValues(forKeys: [.volumeAvailableCapacityForImportantUsageKey]).volumeAvailableCapacityForImportantUsage
    }

    #if DEBUG
    /// 模擬器沒有相機：-debugShots YES 時，每走到一步就拿 Documents/debugShots/ 裡下一個 <幾號>-<欄位>.<副檔名> 當成從相簿選的（拿走一個少一個）
    private func debugShot(_ slot: Slot) {
        guard UserDefaults.standard.bool(forKey: "debugShots") else { return }
        let dir = URL.documentsDirectory.appendingPathComponent("debugShots")
        let all = ((try? FileManager.default.contentsOfDirectory(at: dir, includingPropertiesForKeys: nil)) ?? []).sorted { $0.path < $1.path }
        guard let file = all.first(where: { $0.deletingPathExtension().lastPathComponent.hasSuffix("-" + slot.rawValue) }) else { return }
        let copy = CameraController.temp(file.pathExtension)
        try? FileManager.default.moveItem(at: file, to: copy)
        keep(Captured(url: copy, note: "從相簿選的"))
    }
    #endif

    /// 拍好（或從相簿選好）一個：放進草稿（不會丟），看板上停一下。好的 1 秒後自己走到下一步；不好的留在這一步、寫出原因。
    /// 最後一個不停：檢查過馬上放進寄件匣（這時候離開畫面也照樣放）。
    private func keep(_ file: Captured) {
        guard let step else { return }
        var file = file
        if !file.meta.isEmpty, let tilt = level.tilt {      // 拍下去那一刻手機平不平（從相簿選的沒有）
            file.meta["tilt_deg"] = tilt
            file.meta["level"] = tilt <= 3
        }
        if !file.meta.isEmpty { file.meta["distance_override"] = override }   // 按了「還是要拍」（量可以拍的距離夠不夠寬用）
        do {
            try draft.put(step, from: file.url, note: file.note, meta: file.meta)
        } catch {
            failure = "存不下來：" + error.localizedDescription
            return
        }
        skipped.remove(step)
        shot = file
        problems = step.isVideo ? [] : ScanFlow.photoProblems(sharpness: file.sharpness, sharpThreshold: Sharpness.provisionalThreshold,
                                                               pxPerMM: file.pxPerMM, plannedPxPerMM: file.plannedPxPerMM)
        let last = ScanFlow.putsAway(have: Set(draft.files.keys), skipped: skipped, ready: draft.problem == nil, labOn: Lab.fringeOn(.standard))
        // 停在看板上的這一秒就先開下一步的相機。要重拍的：同一種設定，接著跑，不用停
        if !closed, problems.isEmpty {
            if let next = last ? .front : ScanFlow.next(after: step, have: Set(draft.files.keys), skipped: skipped) {
                camera.start(next.isVideo ? .video : .photo, lens: lens)
            } else {
                camera.stop()
            }
        }
        if !step.isVideo, let saved = draft.files[step] {
            Task { shotImage = await Task.detached { ScanRun.thumbnail(saved) }.value }
        }
        if problems.isEmpty {
            if last { draft.finishing = step }
            closing = last
            advance = Task {
                let why: [String]
                do {
                    why = last ? try await outbox.finish() : await draft.stops(step)
                } catch {
                    closing = false
                    putFailed(error)
                    return
                }
                closing = false
                guard !Task.isCancelled, !closed else { return }
                problems = why
                guard problems.isEmpty else { return }
                if last { return nextCard() }
                try? await Task.sleep(nanoseconds: 1_200_000_000)
                guard !Task.isCancelled else { return }
                moveOn()
            }
        }
    }

    /// 縮到長邊 1600 px 再顯示，不把 48MP 整張解開。
    nonisolated static func thumbnail(_ url: URL) -> UIImage? {
        let options: [CFString: Any] = [
            kCGImageSourceCreateThumbnailFromImageAlways: true,
            kCGImageSourceCreateThumbnailWithTransform: true,
            kCGImageSourceThumbnailMaxPixelSize: 1600,
        ]
        guard let src = CGImageSourceCreateWithURL(url as CFURL, nil),
              let image = CGImageSourceCreateThumbnailAtIndex(src, 0, options as CFDictionary) else { return nil }
        return UIImage(cgImage: image)
    }
}

/// 看板上一行字，底色淡淡的
struct Chip: View {
    let text: String
    let color: Color
    var body: some View {
        Text(text)
            .font(.system(size: 13, weight: .bold))
            .foregroundStyle(color)
            .multilineTextAlignment(.center)
            .padding(.horizontal, 10)
            .padding(.vertical, 4)
            .background(Color.black.opacity(0.55))
    }
}

/// 步驟列：01 正面照 → 02 正面掃光 → 03 背面照 → 04 背面掃光 → 完成。點哪一格就到哪一步（拍過的會換掉，原本的檔案拍好新的才換）。
struct StepRail: View {
    let current: Slot?
    let have: Set<Slot>
    let skipped: Set<Slot>
    let tap: (Slot?) -> Void

    var body: some View {
        HStack(spacing: 0) {
            ForEach(Array(Slot.steps.enumerated()), id: \.element) { i, s in
                item(number: String(format: "%02d", i + 1), title: s.short, slot: s)
            }
            item(number: "✓", title: "完成", slot: nil)
        }
        .padding(.horizontal, 10)
        .padding(.bottom, 6)
        .overlay(alignment: .bottom) { Rectangle().fill(Theme.rule).frame(height: 1) }
    }

    private func item(number: String, title: String, slot: Slot?) -> some View {
        let here = current == slot
        let done = slot.map { have.contains($0) } ?? false
        let skip = slot.map { skipped.contains($0) } ?? false
        let color: Color = here ? Theme.cyan : (done ? Theme.ok : Theme.ink2)
        return Button { tap(slot) } label: {
            VStack(spacing: 2) {
                HStack(spacing: 2) {
                    if done { Image(systemName: "checkmark").font(.system(size: 10, weight: .heavy)) }
                    Text(skip ? "略過" : number).font(skip ? .system(size: 11, weight: .semibold) : Theme.num(17))
                }
                Text(title).font(.system(size: 11, weight: here ? .heavy : .semibold)).lineLimit(1).minimumScaleFactor(0.8)
                Rectangle().fill(here ? Theme.cyan : Color.clear).frame(height: 3)
            }
            .foregroundStyle(color)
            .frame(maxWidth: .infinity, minHeight: 44)
            .contentShape(Rectangle())
        }
        .buttonStyle(.plain)
        .accessibilityLabel(title + (done ? "，已經有了" : skip ? "，略過了" : "") + (here ? "，現在這一步" : ""))
    }
}

/// 剛拍好的那一張：停在看板上。好的寫「好」和量到的數字，不好的寫原因。
struct ShotCard: View {
    let step: Slot
    let shot: Captured
    let image: UIImage?
    let problems: [String]

    var body: some View {
        VStack(spacing: 10) {
            Spacer(minLength: 0)
            if let image {
                Image(uiImage: image).resizable().scaledToFit().frame(maxHeight: 360)
            } else {
                Image(systemName: step.isVideo ? "video.fill" : "photo").font(.system(size: 56)).opacity(0.6)
            }
            if problems.isEmpty {
                Label("好了" + facts, systemImage: "checkmark").font(.system(size: 17, weight: .heavy)).foregroundStyle(Theme.okHi)
                if let hint = ScanFlow.unseenHint(shot.meta) { Text(hint).font(.system(size: 15, weight: .bold)).foregroundStyle(Theme.ambHi) }
            } else {
                ForEach(problems, id: \.self) { Text($0).font(.system(size: 15, weight: .bold)).foregroundStyle(Theme.ambHi) }
            }
            if let warning = shot.warning {
                Text(warning).font(.system(size: 13)).foregroundStyle(Theme.ambHi)
            }
            Spacer(minLength: 0)
        }
        .multilineTextAlignment(.center)
        .padding(16)
        .frame(maxWidth: .infinity, maxHeight: .infinity)
        .background(Theme.slab.opacity(0.94))
    }

    private var facts: String {
        var parts: [String] = []
        if let px = shot.pxPerMM { parts.append(String(format: "卡片 %.0f px/mm", px)) }
        else if !step.isVideo && !shot.meta.isEmpty { parts.append("沒找到卡片的邊，量不到 px/mm") }
        if let s = shot.sharpness { parts.append(String(format: "清晰度 %.0f", s)) }
        return parts.isEmpty ? "" : " · " + parts.joined(separator: " · ")
    }
}

/// 完成頁：四格拍了什麼（點了回去那一步）、上傳並分析（放進寄件匣，在背景傳）、條紋影片（實驗室開著才問）、全部清掉。
struct DonePage: View {
    let skipped: Set<Slot>
    @Binding var fringeOffer: Bool
    @AppStorage(Lab.fringeKey) private var labFringe = Lab.fringeDefault
    /// 放不進寄件匣的原因
    let failure: String?
    /// 上一次打開時按的那一張還在拍
    let taking: Bool
    let jump: (Slot?) -> Void
    let fringe: (Slot) -> Void
    let clear: () -> Void
    let upload: () -> Void
    @EnvironmentObject private var draft: Draft
    @State private var thumbs: [Slot: UIImage] = [:]

    var body: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: 16) {
                HStack(alignment: .firstTextBaseline) {
                    Text(missing.isEmpty ? "四步都拍好了" : "還缺 \(missing.count) 步").font(.system(size: 22, weight: .heavy))
                    Spacer()
                    Text("\(have.count)/4").font(Theme.num(28))
                }
                LazyVGrid(columns: [GridItem(.flexible(), spacing: 10), GridItem(.flexible(), spacing: 10)], spacing: 10) {
                    ForEach(Slot.steps) { tile($0) }
                }
                if let problem = draft.problem {
                    Text(problem).font(.system(size: 14, weight: .semibold)).foregroundStyle(Theme.amb)
                }
                if let sweep = draft.loneSweep {
                    Button("刪掉" + sweep.title) { draft.remove(sweep) }.buttonStyle(SquareButton(filled: false, color: Theme.dmg))
                }
                if let failure {
                    Text(failure).font(.system(size: 14, weight: .semibold)).foregroundStyle(Theme.dmg)
                }
                if taking {
                    Text("剛才按的那一張還在存，等一下就能按。").font(.system(size: 14, weight: .semibold)).foregroundStyle(Theme.amb)
                }
                Button(action: upload) { Text("上傳並分析").frame(maxWidth: .infinity) }
                    .buttonStyle(SquareButton())
                    .disabled(draft.problem != nil)
                    .opacity(draft.problem != nil || taking ? 0.42 : 1)
                Text("在背景傳，馬上可以拍下一張。").font(.system(size: 12)).foregroundStyle(Theme.ink2)
                if ScanFlow.offersFringe(labOn: labFringe, dismissed: !fringeOffer) { fringeCard }
                let stray = ScanFlow.strayFringe(have: Set(draft.files.keys), labOn: labFringe)
                if !stray.isEmpty {
                    HStack(alignment: .firstTextBaseline, spacing: 8) {
                        Text(ScanFlow.strayFringeText(stray.count)).font(.system(size: 12)).foregroundStyle(Theme.ink2)
                        Spacer(minLength: 0)
                        Button(role: .destructive) { stray.forEach(draft.remove) } label: { Text("刪掉").padding(.vertical, 15).contentShape(Rectangle()) }
                            .padding(.vertical, -15)                 // 和上下隔 16：點得到的有 46 高，碰不到「全部清掉」
                            .font(.system(size: 13)).foregroundStyle(Theme.dmg)
                    }
                }
                if !draft.files.isEmpty {
                    Button("全部清掉", role: .destructive, action: clear)
                        .buttonStyle(SquareButton(filled: false, color: Theme.dmg))
                }
            }
            .padding(16)
        }
        .task(id: draft.files) {
            let files = draft.files
            thumbs = await Task.detached {
                var out: [Slot: UIImage] = [:]
                for (s, url) in files where !s.isVideo { out[s] = DonePage.thumb(url) }
                return out
            }.value
        }
    }

    private var have: [Slot] { Slot.steps.filter { draft.files[$0] != nil } }
    private var missing: [Slot] { Slot.steps.filter { draft.files[$0] == nil } }

    private func tile(_ s: Slot) -> some View {
        Button { jump(s) } label: {
            VStack(alignment: .leading, spacing: 6) {
                ZStack {
                    Theme.slab
                    if draft.files[s] != nil, let img = thumbs[s] {
                        Image(uiImage: img).resizable().scaledToFit().padding(6)
                    } else {
                        Image(systemName: draft.files[s] == nil ? "plus" : "video.fill").font(.system(size: 26)).foregroundStyle(Theme.paper.opacity(0.7))
                    }
                }
                .frame(height: 150)
                Text(s.title).font(.system(size: 14, weight: .heavy))
                Text(status(s)).font(.system(size: 12)).foregroundStyle(draft.warnings[s] != nil ? Theme.amb : Theme.ink2).lineLimit(2)
            }
            .contentShape(Rectangle())
        }
        .buttonStyle(.plain)
        .accessibilityLabel(s.title + "，" + status(s) + "，點了重拍")
    }

    private func status(_ s: Slot) -> String {
        if let w = draft.warnings[s] { return w }
        if draft.files[s] != nil { return draft.notes[s].map { $0.components(separatedBy: " · ").prefix(2).joined(separator: " · ") } ?? "有了" }
        return skipped.contains(s) ? "略過了（點了補拍）" : "還沒有（點了拍）"
    }

    private var fringeCard: some View {
        VStack(alignment: .leading, spacing: 8) {
            Text("實驗室").font(.system(size: 12, weight: .semibold)).foregroundStyle(Theme.ink2)
            Text(Lab.fringeOfferTitle).font(.system(size: 17, weight: .heavy))
            Text(Lab.fringeOfferBody)
                .font(.system(size: 13)).foregroundStyle(Theme.ink2)
            HStack(spacing: 8) {
                ForEach([Slot.frontFringe, .backFringe]) { s in
                    Button { fringe(s) } label: {
                        Label(s == .frontFringe ? "正面" : "背面", systemImage: draft.files[s] != nil ? "checkmark" : "rectangle.split.3x1")
                    }
                    .buttonStyle(SquareButton(filled: false, color: Theme.cyan))
                }
                Spacer(minLength: 0)
                Button { fringeOffer = false } label: { Text("不用了").frame(minHeight: 44).contentShape(Rectangle()) }.font(.system(size: 14)).foregroundStyle(Theme.ink2)
            }
        }
        .padding(12)
        .overlay(Rectangle().stroke(Theme.rule, style: StrokeStyle(lineWidth: 1.5, dash: [5, 4])))
    }

    nonisolated static func thumb(_ url: URL) -> UIImage? {
        let options: [CFString: Any] = [
            kCGImageSourceCreateThumbnailFromImageAlways: true,
            kCGImageSourceCreateThumbnailWithTransform: true,
            kCGImageSourceThumbnailMaxPixelSize: 400,
        ]
        guard let src = CGImageSourceCreateWithURL(url as CFURL, nil),
              let image = CGImageSourceCreateThumbnailAtIndex(src, 0, options as CFDictionary) else { return nil }
        return UIImage(cgImage: image)
    }
}

// MARK: - 預覽畫面、卡片框、水平儀

/// 把相機的那一個預覽放進畫面。這裡（畫面更新的時候）都不碰 session，為什麼見 CameraController
struct CameraPreview: UIViewRepresentable {
    let view: PreviewView

    final class PreviewView: UIView {
        override class var layerClass: AnyClass { AVCaptureVideoPreviewLayer.self }
        var previewLayer: AVCaptureVideoPreviewLayer { layer as! AVCaptureVideoPreviewLayer }

        override init(frame: CGRect) {
            super.init(frame: frame)
            accessibilityIdentifier = "cameraPreview"        // ios/UITests 量它有多大、看相機有沒有在跑
            previewLayer.videoGravity = .resizeAspect        // 整個畫面都看得到，框的比例才對得上
            #if DEBUG
            if UserDefaults.standard.double(forKey: "debugPreview") > 0 { backgroundColor = .black }   // 替身沒有畫面會是透明的，看不出有沒有蓋住
            #endif
        }
        required init?(coder: NSCoder) { nil }

        #if DEBUG
        override var accessibilityValue: String? {
            get { previewLayer.session?.isRunning == true ? "running" : "stopped" }
            set {}
        }
        #endif
    }

    func makeUIView(context: Context) -> PreviewView { view }
    func updateUIView(_ view: PreviewView, context: Context) {}
}

/// 卡片比例 63:88 的框，位置和大小由拍攝畫面算好（card）。框外壓暗、四角加粗，框上方寫要做什麼；手機水平（照片還要距離對）時框變綠。
struct GuideFrame: View {
    let card: CGRect
    let video: Bool
    @ObservedObject var level: LevelMonitor
    /// 相機好了、距離也對（拍照時）：手機平的時候 → 綠
    var ready = false

    var body: some View {
        let good = ready && level.tilt.map { $0 <= 3 } ?? false
        GeometryReader { geo in
            let radius = card.width * 0.045
            let color = good ? Theme.okHi : Theme.ambHi
            let labelBelow = card.maxY + 34 <= geo.size.height                // 框下面放得下字就放下面（上面是距離那一行），不然放框裡
            ZStack {
                Path { p in                                                    // 框外壓暗，框內保持清楚
                    p.addRect(CGRect(origin: .zero, size: geo.size))
                    p.addRoundedRect(in: card, cornerSize: CGSize(width: radius, height: radius))
                }
                .fill(Color.black.opacity(0.5), style: FillStyle(eoFill: true))
                RoundedRectangle(cornerRadius: radius)
                    .stroke(color, lineWidth: 1.5)
                    .frame(width: card.width, height: card.height)
                    .position(x: card.midX, y: card.midY)
                corners(card, radius: radius, length: card.width * 0.18)
                    .stroke(color, style: StrokeStyle(lineWidth: 5, lineCap: .round, lineJoin: .round))
                Text(video ? "卡片留在框裡，讓反光掃過整張卡" : "卡片（不是盒子）四個邊貼齊這個框")
                    .font(.footnote.bold())
                    .foregroundStyle(Theme.ink)
                    .lineLimit(1)
                    .minimumScaleFactor(0.7)
                    .padding(.horizontal, 8)
                    .padding(.vertical, 3)
                    .background(color, in: Capsule())
                    .frame(maxWidth: geo.size.width - 16)
                    .position(x: card.midX, y: labelBelow ? card.maxY + 16 : card.maxY - 18)
            }
        }
        .allowsHitTesting(false)
    }

    /// 四個角的 L 形粗線，轉角跟著框的圓角。
    private func corners(_ r: CGRect, radius: CGFloat, length: CGFloat) -> Path {
        Path { p in
            let pts: [(CGPoint, CGPoint, CGPoint)] = [
                (CGPoint(x: r.minX, y: r.minY + length), CGPoint(x: r.minX, y: r.minY), CGPoint(x: r.minX + length, y: r.minY)),
                (CGPoint(x: r.maxX - length, y: r.minY), CGPoint(x: r.maxX, y: r.minY), CGPoint(x: r.maxX, y: r.minY + length)),
                (CGPoint(x: r.maxX, y: r.maxY - length), CGPoint(x: r.maxX, y: r.maxY), CGPoint(x: r.maxX - length, y: r.maxY)),
                (CGPoint(x: r.minX + length, y: r.maxY), CGPoint(x: r.minX, y: r.maxY), CGPoint(x: r.minX, y: r.maxY - length)),
            ]
            for (start, corner, end) in pts {
                p.move(to: start)
                p.addArc(tangent1End: corner, tangent2End: end, radius: radius)
                p.addLine(to: end)
            }
        }
    }
}

/// 手機的傾斜（重力方向）。卡片平放在桌上時，手機水平 = 和卡片平行。
final class LevelMonitor: ObservableObject {
    @Published private(set) var gravity: CMAcceleration?
    private let manager = CMMotionManager()

    /// 手機傾斜幾度；0° = 完全水平。沒有感測器（模擬器）時是 nil。
    var tilt: Double? { gravity.map { acos(min(1, abs($0.z))) * 180 / .pi } }

    #if DEBUG
    private var fake: Timer?
    #endif

    func start() {
        #if DEBUG
        // 模擬器沒有感測器：-debugLevel YES 當成手機平放，和真的一樣一秒更新 20 次
        if UserDefaults.standard.bool(forKey: "debugLevel") {
            fake?.invalidate()
            fake = .scheduledTimer(withTimeInterval: 1.0 / 20, repeats: true) { [weak self] _ in self?.gravity = CMAcceleration(x: 0, y: 0, z: -1) }
        }
        #endif
        guard manager.isDeviceMotionAvailable, !manager.isDeviceMotionActive else { return }
        manager.deviceMotionUpdateInterval = 1.0 / 20
        manager.startDeviceMotionUpdates(to: .main) { [weak self] motion, _ in
            if let g = motion?.gravity { self?.gravity = g }
        }
    }

    func stop() {
        manager.stopDeviceMotionUpdates()
        #if DEBUG
        fake?.invalidate()
        #endif
    }
}

struct LevelBubble: View {
    @ObservedObject var level: LevelMonitor

    var body: some View {
        if let g = level.gravity, let tilt = level.tilt {
            let flat = tilt <= 3
            let reach = 40.0                                                    // 傾斜 20° 泡泡就到圈外
            let scale = reach / sin(20 * .pi / 180)
            let x = max(-reach, min(reach, -g.x * scale))                       // 泡泡往高的那一邊跑
            let y = max(-reach, min(reach, g.y * scale))
            ZStack {
                Circle().stroke(Color.white.opacity(0.8), lineWidth: 1).frame(width: 30, height: 30)
                Circle().fill(flat ? Theme.okHi : Theme.ambHi).frame(width: 22, height: 22).offset(x: x, y: y)
                Text(flat ? String(format: "水平（%.0f°）", tilt) : String(format: "傾斜 %.0f°", tilt))
                    .font(.caption.bold())
                    .padding(.horizontal, 6)
                    .padding(.vertical, 2)
                    .background(Color.black.opacity(0.5), in: Capsule())
                    .offset(y: 64)
            }
            .allowsHitTesting(false)
        }
    }
}
