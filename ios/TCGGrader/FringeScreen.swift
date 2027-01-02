import Metal
import os
import QuartzCore
import SwiftUI
import UIKit

/// 條紋掃描的拍攝約定（app 和 Mac 的實驗室兩邊照同一份）。時間都是從影片第一格算起的秒數。
enum FringeSpec {
    static let recordSeconds = 8.0
    static let periodMM = 12.0          // 玻璃上一個週期 12 mm
    static let temporalHz = 3.0         // 每秒捲 3 個週期
    /// A 段：亮暗沿手機長邊變化、沿長邊捲動；B 段：沿短邊。
    /// B 段 sign = −1（反方向捲）：照 `guidance` 拿法，B 段手機往卡片上緣滑，倒影在螢幕上沿短邊 +u 移動（約 2v），
    /// 捲動反過來，兩個加在一起（看到的頻率約 3 + 2v/12 Hz），不會互相抵消到接近 0。
    static let segments: [(t0: Double, t1: Double, axis: String, sign: Double)] = [
        (0.5, 4.0, "long", 1),
        (4.5, 8.0, "short", -1),
    ]
    /// 拿法（寫進拍攝紀錄給 Mac）。卡片直放：長邊在左右。
    static let guidance = "card portrait on the desk (long edges left/right). Phone screen-down, parallel, 10-15 cm up, held CROSSWISE "
        + "(phone long axis across the card's 63 mm width), the phone's top end (front-camera end) about 1 cm past the card's LEFT long edge. "
        + "Start with the phone's centre line over the card's top edge; during segment A slide toward the card's bottom edge "
        + "(phone short-axis direction, perpendicular to the A fringes, so no Doppler in A); at 4.0 s a 'come back' cue; "
        + "during segment B slide back to the top edge (along the B fringes: seen frequency about temporal_hz + 2v/period_mm). "
        + "Expected speed about 25 mm/s; not measured by the phone (gravity only): register frames to the card to get the track."
    /// 整片白（平場參考）
    static let flats: [(t0: Double, t1: Double)] = [(0.0, 0.5), (4.0, 4.5)]
    /// 開始錄之前，在整片白上讓曝光和白平衡穩定多久
    static let settleSeconds = 0.4
    /// 自動曝光的補償（EV）：負的，讓白螢幕的反光不要過曝
    static let exposureBiasEV: Float = -1.0

    /// 8 秒裡最少要有幾格（每秒 30）。螢幕真的顯示的、真的存進影片的，各自都要這麼多（QA Q-051：以前只數試著畫了幾次）。
    static let minimumFrames = Int(recordSeconds * 30)
    /// 螢幕真的顯示了幾格：手機會回報每一格（reported），一格都沒有回報就是一格都沒顯示。模擬器拿不到顯示時間：沒有回報就用送出去的格數（sent）
    static func shown(reported: Int, sent: Int, onPhone: Bool) -> Int { onPhone || reported > 0 ? reported : sent }
    #if targetEnvironment(simulator)
    static let onPhone = false
    #else
    static let onPhone = true
    #endif
    /// 這一段沒有用的原因（畫面上寫的, 用講的）；nil = 可以用
    static func tooFew(shown: Int, recorded: Int) -> (text: String, say: String)? {
        if shown < minimumFrames {
            return ("錄影時條紋沒有畫出來（8 秒只顯示了 \(shown) 格，至少要 \(minimumFrames) 格），這一次沒有用。請重拍。", "條紋沒有畫出來，請重拍")
        }
        if recorded < minimumFrames {
            return ("影片掉格太多（8 秒只存到 \(recorded) 格，至少要 \(minimumFrames) 格），這一次沒有用。請重拍。", "影片掉格太多，請重拍")
        }
        return nil
    }

    /// 這一刻螢幕要畫什麼：0 = 整片白，1 = 長邊條紋，2 = 短邊條紋；sign 是捲動方向。
    static func mode(at rel: Double) -> (mode: Int32, sign: Double) {
        for s in segments where rel >= s.t0 && rel < s.t1 {
            return (s.axis == "long" ? 1 : 2, s.sign)
        }
        return (0, 1)
    }
}

/// 螢幕的實際尺寸（公釐）。iPhone 不會回報 ppi，所以用型號查表；不在表裡的機型用 460 ppi 猜，並且標明是猜的。
/// ppi 是 Apple 規格頁的數字（四捨五入到整數），所以尺寸本身就有約 0.2% 的誤差。
struct ScreenSpec {
    let name: String
    let ppi: Double
    let pixels: CGSize              // 直拿時的像素（寬 = 短邊）
    let millimetres: CGSize
    let source: String              // "table" 或 "guess"
    let note: String

    /// 型號代碼 → (名稱, ppi, 直拿的寬, 高 像素)
    static let table: [String: (String, Double, Int, Int)] = [
        "iPhone15,4": ("iPhone 15", 460, 1179, 2556),
        "iPhone15,5": ("iPhone 15 Plus", 460, 1290, 2796),
        "iPhone16,1": ("iPhone 15 Pro", 460, 1179, 2556),
        "iPhone16,2": ("iPhone 15 Pro Max", 460, 1290, 2796),
        "iPhone17,1": ("iPhone 16 Pro", 460, 1206, 2622),
        "iPhone17,2": ("iPhone 16 Pro Max", 460, 1320, 2868),
        "iPhone17,3": ("iPhone 16", 460, 1179, 2556),
        "iPhone17,4": ("iPhone 16 Plus", 460, 1290, 2796),
        "iPhone17,5": ("iPhone 16e", 460, 1170, 2532),
        "iPhone18,1": ("iPhone 17 Pro", 460, 1206, 2622),
        "iPhone18,2": ("iPhone 17 Pro Max", 460, 1320, 2868),
        "iPhone18,3": ("iPhone 17", 460, 1206, 2622),
        "iPhone18,4": ("iPhone Air", 460, 1260, 2736),
    ]
    static let guessPPI = 460.0

    static func current(_ screen: UIScreen?) -> ScreenSpec {
        let nb = screen?.nativeBounds.size ?? CGSize(width: 1206, height: 2622)
        let px = CGSize(width: min(nb.width, nb.height), height: max(nb.width, nb.height))
        var model = BuildStamp.deviceModel
        if let sim = ProcessInfo.processInfo.environment["SIMULATOR_MODEL_IDENTIFIER"] { model = sim }
        if let (name, ppi, w, h) = table[model] {
            let match = Int(px.width) == w && Int(px.height) == h
            return ScreenSpec(name: name, ppi: ppi, pixels: px,
                              millimetres: CGSize(width: px.width / ppi * 25.4, height: px.height / ppi * 25.4),
                              source: match ? "table" : "table_pixels_mismatch",
                              note: match ? "\(name)，\(Int(ppi)) ppi（查表）"
                                          : "\(name)，查表的像素 \(w) × \(h) 和手機回報的 \(Int(px.width)) × \(Int(px.height)) 不一樣；照手機回報的像素和 \(Int(ppi)) ppi 算")
        }
        let ppi = guessPPI
        return ScreenSpec(name: model, ppi: ppi, pixels: px,
                          millimetres: CGSize(width: px.width / ppi * 25.4, height: px.height / ppi * 25.4),
                          source: "guess",
                          note: "這個型號（\(model)）不在表裡：螢幕尺寸是用 \(Int(ppi)) ppi 猜的")
    }

    var pxPerMM: Double { ppi / 25.4 }
}

/// 全螢幕條紋：CAMetalLayer + CADisplayLink，每一格用「這一格會被顯示的時間」（targetTimestamp，主機時鐘）算相位。
/// 亮度 = 0.5 + 0.5·cos(2π(u/週期 − sign·f·t))，u 是離螢幕中心的距離（公釐）。
/// 先在線性亮度算，再在 shader 裡用 sRGB 轉換函數（IEC 61966-2-1 分段公式）編成 8-bit 送出，
/// 假設螢幕照 sRGB 曲線顯示（iPhone 對沒有標色彩空間的內容就是這樣），所以螢幕上的實際亮度接近上面的式子。
///
/// 在自己的執行緒上畫，不在主執行緒：主執行緒忙（語音、震動、換畫面、背景上傳的進度）或等不到空的 drawable 時，條紋照樣每一格都畫。
/// 主執行緒和那個執行緒都會碰的放在 shared，一律拿著鎖。
final class FringeRenderer: NSObject, @unchecked Sendable {
    private struct Shared {
        weak var layer: CAMetalLayer?
        var link: CADisplayLink?
        var t0: CFTimeInterval?
        var attempt: Int?
        var frames = 0
        var missed = 0
        var firstFrame: CFTimeInterval?
        var lastFrame: CFTimeInterval?
        var timeline: [(target: Double, presented: Double)] = []
        var timelineStart: CFTimeInterval?           // timeline 是哪一次的（t0 錄完會清掉，這個不清）
    }
    private let shared = OSAllocatedUnfairLock(uncheckedState: Shared())
    let screen: ScreenSpec

    private static let device = MTLCreateSystemDefaultDevice()
    /// 整個 app 只編一次。第一次在畫條紋的執行緒上編，不卡畫面；編好以前是白底
    private static let metal: (queue: MTLCommandQueue, pipeline: MTLRenderPipelineState)? = {
        guard let device, let queue = device.makeCommandQueue(),
              let lib = try? device.makeLibrary(source: FringeRenderer.shader, options: nil) else { return nil }
        let d = MTLRenderPipelineDescriptor()
        d.vertexFunction = lib.makeFunction(name: "fringe_vertex")
        d.fragmentFunction = lib.makeFunction(name: "fringe_fragment")
        d.colorAttachments[0].pixelFormat = .bgra8Unorm
        return (try? device.makeRenderPipelineState(descriptor: d)).map { (queue, $0) }
    }()

    /// 整片白，等第幾次的第一格；nil = 這一次結束或中止了，沒有在等
    func wait(for attempt: Int?) {
        shared.withLockUnchecked { ($0.attempt, $0.t0) = (attempt, nil) }
    }
    /// 影片第一格到了（t0 = 它的主機時間）：開始畫條紋，計數和顯示時間紀錄從頭算。不是正在等的那一次（中止以後才到的）不算
    func begin(_ attempt: Int, at t0: CFTimeInterval) {
        shared.withLockUnchecked { s in
            guard s.attempt == attempt else { return }
            (s.t0, s.timelineStart) = (t0, t0)
            (s.frames, s.missed) = (0, 0)
            (s.firstFrame, s.lastFrame) = (nil, nil)
            s.timeline = []
        }
    }
    /// 影片第一格的主機時間；nil = 還沒開始錄（整片白）
    var t0: CFTimeInterval? { shared.withLockUnchecked { $0.t0 } }
    var frames: Int { shared.withLockUnchecked { $0.frames } }
    /// 螢幕真的顯示了幾格
    var shown: Int {
        shared.withLockUnchecked { s in
            FringeSpec.shown(reported: s.timeline.filter { $0.presented > 0 }.count, sent: s.frames - s.missed, onPhone: FringeSpec.onPhone)
        }
    }
    /// frames 裡面拿不到 drawable、沒有真的送出去的格數（計時紀錄用）
    var missed: Int { shared.withLockUnchecked { $0.missed } }
    /// 錄影 8 秒內每一格：要它顯示的時間（targetTimestamp）和螢幕回報真的顯示的時間（presentedTime；0 = 沒顯示、被跳過）。主機時鐘。
    var timeline: [(target: Double, presented: Double)] { shared.withLockUnchecked { $0.timeline } }

    init(screen: ScreenSpec) {
        self.screen = screen
        super.init()
    }

    /// 換成畫在這一層上（最後接上的那一層才算數）
    func attach(_ layer: CAMetalLayer, scale: CGFloat) {
        layer.device = FringeRenderer.device
        layer.pixelFormat = .bgra8Unorm
        layer.framebufferOnly = true
        layer.contentsScale = scale
        layer.isOpaque = true
        shared.withLockUnchecked { $0.layer = layer }
    }

    /// fps = 螢幕最快每秒幾格（ProMotion 是 120；Info.plist 要有 CADisableMinimumFrameDurationOnPhone 才拿得到 120）
    func start(fps: Int) {
        guard shared.withLockUnchecked({ $0.link == nil }) else { return }
        let link = CADisplayLink(target: self, selector: #selector(step))
        let top = Float(fps)
        link.preferredFrameRateRange = CAFrameRateRange(minimum: top, maximum: top, preferred: top)
        shared.withLockUnchecked { $0.link = link }
        let thread = Thread { [self] in
            _ = FringeRenderer.metal
            link.add(to: .current, forMode: .default)
            while shared.withLockUnchecked({ $0.link === link }) {      // 停了以後最多 0.25 秒這個執行緒就結束
                autoreleasepool { _ = RunLoop.current.run(mode: .default, before: Date(timeIntervalSinceNow: 0.25)) }
            }
            link.invalidate()
        }
        thread.name = "tcg.fringe.draw"
        thread.qualityOfService = .userInteractive
        thread.start()
    }

    /// 只有正在畫的那一層被拿掉時才停。SwiftUI 換畫面時會先做新的、再拆舊的：
    /// 舊的那一層被拆掉時不能把新的那一層用的 display link 一起停掉。
    func stop(layer old: CAMetalLayer) {
        guard shared.withLockUnchecked({ $0.layer === old }) else { return }
        stop()
    }

    func stop() {
        shared.withLockUnchecked { s in
            defer { s.link = nil }
            return s.link
        }?.invalidate()
    }

    /// 實際每秒畫幾格（從開始錄到現在）
    var measuredHz: Double? {
        let s = shared.withLockUnchecked { $0 }
        guard let a = s.firstFrame, let b = s.lastFrame, b > a, s.frames > 1 else { return nil }
        return Double(s.frames - 1) / (b - a)
    }

    @objc private func step(_ link: CADisplayLink) {
        autoreleasepool { draw(at: link.targetTimestamp) }      // 每一格都要把 drawable 放掉：這個執行緒沒有別人會放
    }

    private func draw(at t: CFTimeInterval) {
        var mode: Int32 = 0
        var sign = 1.0
        var record: (index: Int, t0: Double)?
        let layer = shared.withLockUnchecked { s in
            if let t0 = s.t0 {
                (mode, sign) = FringeSpec.mode(at: t - t0)
                if t - t0 >= 0 && t - t0 <= FringeSpec.recordSeconds {
                    s.frames += 1
                    if s.firstFrame == nil { s.firstFrame = t }
                    s.lastFrame = t
                    record = (s.timeline.count, t0)
                    s.timeline.append((t, 0))
                }
            }
            return s.layer
        }
        // 相位只取小數部分，在 CPU 上用 Double 算（主機時間的秒數很大，GPU 的 float 不夠準）
        let ft = sign * FringeSpec.temporalHz * t
        let phase = Float(ft - floor(ft))
        if !render(layer, mode: mode, phase: phase, at: t, record: record), record != nil { shared.withLockUnchecked { $0.missed += 1 } }
    }

    func presented(_ index: Int, at time: CFTimeInterval, for start: CFTimeInterval) {
        shared.withLockUnchecked { s in
            guard start == s.timelineStart, index < s.timeline.count else { return }     // 上一次的晚到回報不算
            s.timeline[index].presented = time
        }
    }

    private struct Params {
        var centre: SIMD2<Float>
        var pxPerMM: Float
        var period: Float
        var phase: Float
        var mode: Int32
    }

    /// 畫好的這一格指定在 target（主機時鐘）顯示，相位就是照這個時間算的；真的顯示時間由 presented handler 記下來。回傳有沒有送出去。
    private func render(_ layer: CAMetalLayer?, mode: Int32, phase: Float, at target: CFTimeInterval, record: (index: Int, t0: Double)?) -> Bool {
        guard let layer, let (queue, pipeline) = FringeRenderer.metal, layer.drawableSize.width > 1,      // 大小還沒排好（Surface.layoutSubviews）
              let drawable = layer.nextDrawable(), let buffer = queue.makeCommandBuffer() else { return false }
        let size = CGSize(width: drawable.texture.width, height: drawable.texture.height)
        let pass = MTLRenderPassDescriptor()
        pass.colorAttachments[0].texture = drawable.texture
        pass.colorAttachments[0].loadAction = .dontCare
        pass.colorAttachments[0].storeAction = .store
        guard let enc = buffer.makeRenderCommandEncoder(descriptor: pass) else { return false }
        // 像素換公釐：用整個螢幕的實際像素（drawable 就是整個螢幕）
        var p = Params(centre: SIMD2(Float(size.width / 2), Float(size.height / 2)),
                       pxPerMM: Float(Double(size.height) / Double(screen.millimetres.height)),
                       period: Float(FringeSpec.periodMM), phase: phase, mode: mode)
        enc.setRenderPipelineState(pipeline)
        enc.setFragmentBytes(&p, length: MemoryLayout<Params>.stride, index: 0)
        enc.drawPrimitives(type: .triangle, vertexStart: 0, vertexCount: 3)
        enc.endEncoding()
        #if !targetEnvironment(simulator)      // 模擬器的 SDK 沒有 addPresentedHandler：模擬器上顯示時間一律記成「沒回報」
        if let record {
            drawable.addPresentedHandler { [weak self] d in self?.presented(record.index, at: d.presentedTime, for: record.t0) }
        }
        #endif
        buffer.present(drawable, atTime: target)
        buffer.commit()
        return true
    }

    /// 一個蓋滿螢幕的三角形；fragment 依像素位置算 u（公釐）。
    /// 長邊：u = (中心 y − 像素 y) / px_per_mm，正的往手機上緣（前鏡頭那一端）；短邊：u = (像素 x − 中心 x) / px_per_mm，
    /// 正的往「看著螢幕時的右邊」。
    static let shader = """
    #include <metal_stdlib>
    using namespace metal;
    struct VOut { float4 pos [[position]]; };
    vertex VOut fringe_vertex(uint vid [[vertex_id]]) {
        float2 p = float2((vid << 1) & 2, vid & 2);
        VOut o;
        o.pos = float4(p * 2.0 - 1.0, 0.0, 1.0);
        return o;
    }
    struct Params { float2 centre; float pxPerMM; float period; float phase; int mode; };
    static float encode_srgb(float l) {
        return l <= 0.0031308 ? 12.92 * l : 1.055 * pow(l, 1.0 / 2.4) - 0.055;
    }
    fragment half4 fringe_fragment(VOut in [[stage_in]], constant Params &p [[buffer(0)]]) {
        float lum = 1.0;
        if (p.mode != 0) {
            float u = p.mode == 1 ? (p.centre.y - in.pos.y) / p.pxPerMM : (in.pos.x - p.centre.x) / p.pxPerMM;
            float x = fract(u / p.period - p.phase);
            lum = 0.5 + 0.5 * cos(2.0 * M_PI_F * x);
        }
        half v = half(encode_srgb(clamp(lum, 0.0, 1.0)));
        return half4(v, v, v, 1.0h);
    }
    """
}

/// 放條紋的那一塊 UIView（整個螢幕）。
struct FringeSurface: UIViewRepresentable {
    let renderer: FringeRenderer

    final class Surface: UIView {
        override class var layerClass: AnyClass { CAMetalLayer.self }

        override func layoutSubviews() {
            super.layoutSubviews()
            (layer as! CAMetalLayer).drawableSize = CGSize(width: bounds.width * layer.contentsScale, height: bounds.height * layer.contentsScale)
        }
    }

    func makeUIView(context: Context) -> Surface {
        let v = Surface()
        v.backgroundColor = .white
        let screen = FringeScreenControl.screen
        renderer.attach(v.layer as! CAMetalLayer, scale: screen?.nativeScale ?? 3)
        renderer.start(fps: screen?.maximumFramesPerSecond ?? 60)
        return v
    }

    func updateUIView(_ uiView: Surface, context: Context) {}

    func makeCoordinator() -> FringeRenderer { renderer }

    /// 畫面拿掉時停掉 display link（不然它會一直畫、也會一直抓著 renderer）；只停自己那一層的
    static func dismantleUIView(_ uiView: Surface, coordinator: FringeRenderer) {
        coordinator.stop(layer: uiView.layer as! CAMetalLayer)
    }
}

/// 螢幕要不要一直亮著（app 在前面時才有用）：還有卡沒傳完、正在錄條紋，或在拍攝畫面。各記各的，一個結束不會關掉另一個
@MainActor
enum ScreenAwake {
    static var sending = false { didSet { apply() } }
    static var fringe = false { didSet { apply() } }
    static var capture = false { didSet { apply() } }        // 對準卡片時手指不碰螢幕，不能鎖掉
    private static func apply() {
        UIApplication.shared.isIdleTimerDisabled = sending || fringe || capture
        #if DEBUG
        // ios/UITests 看的：-debugAwake YES 時把現在的狀態寫到 Documents/debugAwake.txt
        if UserDefaults.standard.bool(forKey: "debugAwake") {
            try? "\(UIApplication.shared.isIdleTimerDisabled)".write(to: URL.documentsDirectory.appendingPathComponent("debugAwake.txt"), atomically: true, encoding: .utf8)
        }
        #endif
    }
}

/// 螢幕亮度和自動鎖定：錄的時候開到最亮、不自動鎖定，結束（或被打斷）就改回原來的。
@MainActor
enum FringeScreenControl {
    private static var saved: CGFloat?

    static var screen: UIScreen? {
        UIApplication.shared.connectedScenes.compactMap { ($0 as? UIWindowScene)?.screen }.first
    }

    static func brighten() {
        guard let screen else { return }
        if saved == nil { saved = screen.brightness }
        screen.brightness = 1.0
        ScreenAwake.fringe = true
    }

    static func restore() {
        if let saved, let screen { screen.brightness = saved }
        saved = nil
        ScreenAwake.fringe = false
    }

    static var brightness: Double { Double(screen?.brightness ?? 0) }
}
