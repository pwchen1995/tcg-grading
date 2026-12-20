import AVFoundation
import CoreMotion
import ImageIO
import SwiftUI

/// 從哪一步開始拍。single = 只重拍這一步，拍完就回清單。
struct CaptureStart: Identifiable {
    let slot: Slot
    let single: Bool
    var id: String { slot.rawValue + (single ? "-1" : "-all") }
}

/// 拍攝流程：正面照片 → 正面掃光影片 → 背面照片 → 背面掃光影片。每一步都可以略過、重拍、或從相簿選。
struct CaptureView: View {
    let single: Bool
    @State private var slot: Slot
    @State private var reviewing = false
    @State private var picking = false
    @State private var loading = false
    @State private var failure: String?
    @State private var thumbnail: UIImage?
    @State private var shot: Captured?                   // 剛拍的那張的清晰度和提醒（確認畫面用）
    @StateObject private var camera = CameraController()
    @StateObject private var level = LevelMonitor()
    @EnvironmentObject private var draft: Draft
    @AppStorage(LensChoice.key) private var lensChoice = LensChoice.auto.rawValue
    @Environment(\.dismiss) private var dismiss

    init(start: CaptureStart) {
        single = start.single
        _slot = State(initialValue: start.slot)
    }

    var body: some View {
        ZStack {
            Color.black.ignoresSafeArea()
            if reviewing, let file = draft.files[slot] {
                VStack(spacing: 10) {
                    header
                    review(file)
                }
                .padding(.horizontal, 16)
                .padding(.bottom, 12)
            } else {
                shooting
            }
        }
        .foregroundStyle(.white)
        .dynamicTypeSize(...DynamicTypeSize.xxxLarge)     // 全螢幕拍攝畫面：輔助大字會把按鈕和取景區擠壞，字級最大到 XXXL
        .task(id: slot) {
            failure = nil
            camera.start(slot.isVideo ? .video : .photo, lens: lens)
        }
        .onAppear { level.start() }
        .onDisappear {
            camera.stop()
            level.stop()
        }
        .sheet(isPresented: $picking) {
            LibraryPicker(video: slot.isVideo, started: {
                picking = false
                loading = true
            }) { result in
                picking = false
                loading = false
                switch result {
                case .some(.success(let url)): keep(Captured(url: url, note: "從相簿選的"))
                case .some(.failure(let error as PlainError)): failure = error.text
                case .some(.failure(let error)): failure = "這個檔案拿不出來：" + error.localizedDescription
                case .none: break
                }
            }
            .ignoresSafeArea()
        }
    }

    private var lens: LensChoice { LensChoice(rawValue: lensChoice) ?? .auto }

    // MARK: 上面那一列

    private var header: some View {
        HStack(alignment: .firstTextBaseline) {
            VStack(alignment: .leading, spacing: 2) {
                if !single {
                    Text("第 \(Slot.steps.firstIndex(of: slot)! + 1) 步，共 \(Slot.steps.count) 步").font(.footnote).opacity(0.7)
                }
                Text(slot.title).font(.title2.bold())
            }
            Spacer()
            Button("關閉") { dismiss() }
        }
        .padding(.top, 8)
    }

    // MARK: 拍

    /// 全螢幕取景：上面說明、中間預覽（放大到卡片框約佔螢幕寬度 78%）、下面按鈕。
    private var shooting: some View {
        VStack(spacing: 0) {
            VStack(alignment: .leading, spacing: 6) {
                header
                Text(slot.isVideo
                     ? "卡片留在框裡。按紅色按鈕後，慢慢轉動卡片（或移動燈），讓反光掃過整張卡。5 秒後自己停。"
                     : "手機拿到卡片正上方、保持水平（框變綠就是平了），上下移動手機，讓卡片四個邊貼齊框。")
                Text("卡片裝在評級盒裡也沒關係：框要對準裡面的卡片，不是外面的盒子。")
                if !camera.distance.isEmpty {
                    Text(camera.distance).font(.subheadline.bold())
                }
            }
            .font(.footnote)
            .fixedSize(horizontal: false, vertical: true)
            .padding(.horizontal, 16)
            .padding(.bottom, 8)
            .background(Color.black.opacity(0.6).ignoresSafeArea(edges: .top))
            .zIndex(1)

            GeometryReader { geo in viewfinder(geo.size) }

            controls
                .padding(.horizontal, 16)
                .padding(.bottom, 4)
                .background(Color.black.opacity(0.6).ignoresSafeArea(edges: .bottom))
                .zIndex(1)
        }
    }

    /// 預覽放大，讓「卡片放滿黃框」時框約佔螢幕寬度 78%。只放大預覽，不用數位變焦：照片還是感光元件的原像素，
    /// 拍完在手機上裁成黃框 + 四周留邊（CameraController.cropMargin）。影片本來就用 videoZoomFactor 放大過，這裡只差一點。
    private func viewfinder(_ size: CGSize) -> some View {
        let aspect = slot.isVideo ? 9.0 / 16.0 : 3.0 / 4.0
        let frameWidth = min(size.width * CaptureView.frameWidthShare, size.height * 0.94 * 63 / 88)
        let card = CGRect(x: (size.width - frameWidth) / 2, y: (size.height - frameWidth * 88 / 63) / 2,
                          width: frameWidth, height: frameWidth * 88 / 63)
        let imageWidth = camera.cardWidth.map { frameWidth / $0 } ?? size.width
        return ZStack {
            switch camera.state {
            case .ready:
                CameraPreview(session: camera.session)
                    .frame(width: imageWidth, height: imageWidth / aspect)
                    .position(x: size.width / 2, y: size.height / 2)
            default:
                Color(white: 0.13)                       // 沒有預覽（啟動中、沒權限、模擬器）也照樣畫框，版面和真的一樣
            }
            GuideFrame(card: card, video: slot.isVideo, level: level)
            LevelBubble(level: level).position(x: size.width / 2, y: size.height / 2)
            switch camera.state {
            case .ready:
                EmptyView()
            case .starting:
                ProgressView("相機啟動中…").tint(.white)
            case .denied:
                VStack(spacing: 12) {
                    Text("沒有相機權限。到「設定 > TCG 預評」把相機打開，或用「從相簿選」。").multilineTextAlignment(.center)
                    Button("打開設定") {
                        if let url = URL(string: UIApplication.openSettingsURLString) { UIApplication.shared.open(url) }
                    }
                    .buttonStyle(.borderedProminent)
                }
                .frame(width: card.width - 24)
            case .unavailable(let why):
                Text(why).multilineTextAlignment(.center).frame(width: card.width - 24)
            }
        }
        .frame(width: size.width, height: size.height)
    }

    /// 卡片框佔螢幕寬度的比例
    static let frameWidthShare = 0.78

    private var controls: some View {
        VStack(alignment: .leading, spacing: 4) {
            if camera.busy && !camera.progress.isEmpty {
                Text(camera.progress).font(.footnote.bold())
            }
            if camera.tooClose {
                Text("可能太近了：鏡頭推到最近還在找焦點。把手機拿遠一點，讓卡片四個邊貼齊框就好。").font(.footnote).foregroundStyle(.yellow).bold()
            }
            if let failure {
                Text(failure).font(.footnote).foregroundStyle(.yellow)
            }
            Text(camera.lockInfo.isEmpty ? camera.info : camera.lockInfo + "。" + camera.info)
                .font(.caption2).opacity(0.8).lineLimit(4)
            if loading {
                ProgressView("讀取中…（大檔要幾秒）").tint(.white).font(.footnote)
            } else if draft.files[slot] != nil {
                Text("這一步已經有檔案了；再拍或再選會換掉它。").font(.caption2).opacity(0.7)
            }
            HStack {
                Button(loading ? "讀取中…" : "從相簿選") { picking = true }
                    .frame(maxWidth: .infinity, alignment: .leading)
                    .disabled(loading || camera.busy)
                shutter
                Button(draft.files[slot] == nil ? "略過" : "不換，下一步") { next() }
                    .frame(maxWidth: .infinity, alignment: .trailing)
                    .disabled(camera.busy)
            }
            .frame(height: 76)
            Text(BuildStamp.text).font(.system(size: 9)).opacity(0.45).frame(maxWidth: .infinity)
        }
        .frame(maxWidth: .infinity, alignment: .leading)
        .padding(.top, 6)
    }

    @ViewBuilder private var shutter: some View {
        if camera.state != .ready {
            Color.clear.frame(width: 72, height: 72)
        } else if let since = camera.recordingSince {
            Button { camera.stopRecording() } label: {
                ZStack {
                    Circle().stroke(.white, lineWidth: 4)
                    RoundedRectangle(cornerRadius: 6).fill(.red).frame(width: 28, height: 28)
                    TimelineView(.periodic(from: since, by: 0.1)) { t in
                        Text(String(format: "%.0f", max(0, ceil(CameraController.sweepSeconds - t.date.timeIntervalSince(since)))))
                            .font(.caption.bold())
                    }
                }
                .frame(width: 72, height: 72)
            }
            .accessibilityLabel("停止錄影")
        } else {
            Button {
                failure = nil
                let done: (Result<Captured, Error>) -> Void = { result in
                    switch result {
                    case .success(let file): keep(file)
                    case .failure(let error): failure = "沒拍成功：" + error.localizedDescription
                    }
                }
                if slot.isVideo { camera.startRecording(done) } else { camera.capturePhoto(done) }
            } label: {
                ZStack {
                    Circle().stroke(.white, lineWidth: 4)
                    Circle().fill(slot.isVideo ? Color.red : Color.white).padding(7)
                    if camera.busy { ProgressView().tint(.gray) }
                }
                .frame(width: 72, height: 72)
            }
            .disabled(camera.busy)
            .accessibilityLabel(slot.isVideo ? "開始錄影" : "拍照")
        }
    }

    // MARK: 拍完確認

    @ViewBuilder private func review(_ file: URL) -> some View {
        Spacer(minLength: 0)
        if let thumbnail {
            Image(uiImage: thumbnail).resizable().scaledToFit().clipShape(RoundedRectangle(cornerRadius: 8))
        } else {
            Image(systemName: slot.isVideo ? "video.fill" : "photo").font(.system(size: 56)).opacity(0.6)
        }
        if let sharp = shot?.sharpness {
            let clear = sharp >= Sharpness.provisionalThreshold
            Text(clear ? "清楚" : "這張糊了，建議重拍").font(.headline).foregroundStyle(clear ? .green : .yellow)
            Text(String(format: "清晰度 %.1f（暫定 %.0f 以上算清楚）", sharp, Sharpness.provisionalThreshold)).font(.caption2).opacity(0.7)
        }
        if let warning = shot?.warning {
            Text(warning).font(.footnote).foregroundStyle(.yellow).multilineTextAlignment(.center)
        }
        Text(draft.notes[slot] ?? "").font(.footnote).multilineTextAlignment(.center)
        if let warning = draft.warnings[slot] {
            Text(warning).font(.footnote).foregroundStyle(.yellow).multilineTextAlignment(.center)
        }
        Spacer(minLength: 0)
        HStack(spacing: 12) {
            Button("重拍／重選") {
                reviewing = false
                thumbnail = nil
                shot = nil
                camera.start(slot.isVideo ? .video : .photo, lens: lens)
            }
            .buttonStyle(.bordered)
            .frame(maxWidth: .infinity)
            Button(isLast ? "完成" : "用這個，下一步") { next() }
                .buttonStyle(.borderedProminent)
                .frame(maxWidth: .infinity)
        }
        .frame(height: 76)
    }

    // MARK: 動作

    private var isLast: Bool { single || slot == Slot.steps.last }

    private func keep(_ file: Captured) {
        var file = file
        if !file.meta.isEmpty, let tilt = level.tilt {      // 拍下去那一刻手機平不平（從相簿選的沒有）
            file.meta["tilt_deg"] = tilt
            file.meta["level"] = tilt <= 3
        }
        do {
            try draft.put(slot, from: file.url, note: file.note, meta: file.meta)
            thumbnail = nil
            shot = file
            reviewing = true
            camera.stop()                                   // 確認畫面看不到預覽，相機先關（省電、綠點會熄）
            if !slot.isVideo, let saved = draft.files[slot] {
                Task {
                    thumbnail = await Task.detached { CaptureView.thumbnail(saved) }.value
                }
            }
        } catch {
            failure = "存不下來：" + error.localizedDescription
        }
    }

    private func next() {
        reviewing = false
        thumbnail = nil
        shot = nil
        if !isLast, let i = Slot.steps.firstIndex(of: slot) {
            slot = Slot.steps[i + 1]
        } else {
            dismiss()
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

// MARK: - 預覽畫面、卡片框、水平儀

struct CameraPreview: UIViewRepresentable {
    let session: AVCaptureSession

    final class PreviewView: UIView {
        override class var layerClass: AnyClass { AVCaptureVideoPreviewLayer.self }
        var previewLayer: AVCaptureVideoPreviewLayer { layer as! AVCaptureVideoPreviewLayer }
    }

    func makeUIView(context: Context) -> PreviewView {
        let view = PreviewView()
        view.previewLayer.session = session
        view.previewLayer.videoGravity = .resizeAspect   // 整個畫面都看得到，框的比例才對得上
        return view
    }

    func updateUIView(_ view: PreviewView, context: Context) {
        if let c = view.previewLayer.connection, c.isVideoRotationAngleSupported(90) { c.videoRotationAngle = 90 }
    }
}

/// 卡片比例 63:88 的框，位置和大小由拍攝畫面算好（card）。框外壓暗、四角加粗，框上方寫要做什麼；手機水平時框變綠。
struct GuideFrame: View {
    let card: CGRect
    let video: Bool
    @ObservedObject var level: LevelMonitor

    var body: some View {
        GeometryReader { geo in
            let radius = card.width * 0.045
            let color = (level.tilt.map { $0 <= 3 } ?? false) ? Color.green : Color.yellow
            let labelAbove = card.minY >= 34                                   // 框上面放得下字就放上面，不然放框裡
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
                    .foregroundStyle(.black)
                    .lineLimit(1)
                    .minimumScaleFactor(0.7)
                    .padding(.horizontal, 8)
                    .padding(.vertical, 3)
                    .background(color, in: Capsule())
                    .frame(maxWidth: geo.size.width - 16)
                    .position(x: card.midX, y: labelAbove ? card.minY - 16 : card.minY + 18)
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

    func start() {
        guard manager.isDeviceMotionAvailable, !manager.isDeviceMotionActive else { return }
        manager.deviceMotionUpdateInterval = 1.0 / 20
        manager.startDeviceMotionUpdates(to: .main) { [weak self] motion, _ in
            if let g = motion?.gravity { self?.gravity = g }
        }
    }

    func stop() {
        manager.stopDeviceMotionUpdates()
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
                Circle().fill(flat ? Color.green : Color.orange).frame(width: 22, height: 22).offset(x: x, y: y)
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
