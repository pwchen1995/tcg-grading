import Foundation
import CoreGraphics

// LensPlan、ScanFlow：新的介面，舊版沒有（舊版上編不過 = 失敗）。

func planTests() {
    let wide = LensPlan.photo(fovDeg: 72.04411, minFocusMM: 200, longPx: 8064, shortPx: 6048, sharpShare: LensPlan.sharpShare(ultraWide: false))!
    let ultra = LensPlan.photo(fovDeg: 106, minFocusMM: 20, longPx: 8064, shortPx: 6048, sharpShare: LensPlan.sharpShare(ultraWide: true))!

    test("主鏡頭：距離由最近對焦決定（230 mm），24.1 px/mm") {
        expectNear(wide.distanceMM, 230, 0.01)
        expect(wide.limit == .focus)
        expectNear(wide.pxPerMM, 24.109, 0.01)
    }
    test("超廣角：距離由不擋光的 7 公分決定，約 43 px/mm，卡片加留邊放得下") {
        expectNear(ultra.distanceMM, 70, 0.01)
        expect(ultra.limit == .shade, "\(ultra.limit)")
        expectNear(ultra.pxPerMM, 43.4, 0.2)
        expect(ultra.cardFraction * (1 + 2 * LensPlan.cropMarginEnds) <= LensPlan.frameShare + 1e-9)
        expect(ultra.cardFraction <= LensPlan.sharpShare(ultraWide: true) + 1e-9)
    }
    test("望遠（視角窄）：距離由「放得下」決定，不會比放得下更近") {
        let tele = LensPlan.photo(fovDeg: 20, minFocusMM: 150, longPx: 8064, shortPx: 6048, sharpShare: 0.9)!
        expect(tele.limit == .frame, "\(tele.limit)")
        expect(tele.cardFraction * (1 + 2 * LensPlan.cropMarginEnds) <= LensPlan.frameShare + 1e-9)
    }
    test("手機沒回報最近對焦距離：算不出來") {
        expect(LensPlan.photo(fovDeg: 70, minFocusMM: -1, longPx: 4032, shortPx: 3024, sharpShare: 0.9) == nil)
    }

    test("拍的時候：卡片太小 = 太遠（這顆鏡頭近一點做得到 35）") {
        let far = LensPlan.live(longShare: ultra.cardFraction * 0.7, plan: ultra, photoLongPx: 8064, photoShortPx: 6048, slab: false)!
        expect(far.verdict == .tooFar, "\(far)")
        expect(far.pxPerMM < LensPlan.targetPhotoPxPerMM)
        expectNear(far.distanceMM, 100, 0.01)
    }
    test("拍的時候：卡片貼齊框 = 可以拍，距離和 px/mm 就是計畫的") {
        let ok = LensPlan.live(longShare: ultra.cardFraction, plan: ultra, photoLongPx: 8064, photoShortPx: 6048, slab: false)!
        expect(ok.verdict == .ok)
        expectNear(ok.pxPerMM, ultra.pxPerMM, 0.01)
        expectNear(ok.distanceMM, 70, 0.01)
    }
    test("拍的時候：評級盒（看到盒子）卡片加標籤的留邊放不下 = 太近") {
        let close = LensPlan.live(longShare: 0.6, plan: ultra, photoLongPx: 8064, photoShortPx: 6048, slab: true)!
        expect(close.verdict == .tooClose)
        expect(close.slab)
    }
    // 第 7 輪檢查：超廣角上只有 6.3～8.7 公分（2.4 公分）可以按快門，因為裸卡也要留評級盒標籤那 40 mm。
    // 裸卡只要四周各留 cropMargin（約 16 mm）：距離往近放到約 4.8 公分。
    func at(_ mm: Double, slab: Bool) -> LensPlan.Live {
        LensPlan.live(longShare: ultra.cardFraction * ultra.distanceMM / mm, plan: ultra, photoLongPx: 8064, photoShortPx: 6048, slab: slab)!
    }
    func window(slab: Bool) -> (Double, Double) {
        let ok = stride(from: 30.0, through: 120.0, by: 0.1).filter { at($0, slab: slab).verdict == .ok }
        return (ok.min() ?? .nan, ok.max() ?? .nan)
    }
    test("拍的時候：裸卡 5.5 公分可以拍（以前說太近）；評級盒 5.5 公分太近") {
        expect(at(55, slab: false).verdict == .ok, "\(at(55, slab: false))")
        expect(at(55, slab: true).verdict == .tooClose)
    }
    test("拍的時候：超廣角裸卡可以拍的距離約 4.8～8.7 公分，評級盒約 6.3～8.7 公分") {
        let raw = window(slab: false), boxed = window(slab: true)
        print(String(format: "   裸卡 %.1f–%.1f mm（寬 %.1f）、評級盒 %.1f–%.1f mm（寬 %.1f）", raw.0, raw.1, raw.1 - raw.0, boxed.0, boxed.1, boxed.1 - boxed.0))
        expectNear(raw.0, 47.6, 0.6)
        expectNear(raw.1, 86.8, 0.3)
        expectNear(boxed.0, 63.2, 0.6)
        expect(raw.1 - raw.0 > 35, "裸卡的窗只有 \(raw.1 - raw.0) mm")
    }
    test("拍的時候：裸卡太近時短邊先放不下（4:3 的畫面），說太近") {
        expect(LensPlan.live(longShare: 0.72, plan: ultra, photoLongPx: 8064, photoShortPx: 6048, slab: false)!.verdict == .tooClose)
        expect(LensPlan.live(longShare: 0.72, plan: ultra, photoLongPx: 8064, photoShortPx: 6048, slab: false)!.slab == false)
    }
    test("裁切：比計畫近（卡片比黃框大）時照量到的卡片裁，卡片和四周不會被裁掉") {
        // 裸卡最近可以拍的距離：卡片比黃框大約 1.47 倍
        let d = window(slab: false).0
        let actual = ultra.cardFraction * ultra.distanceMM / d
        let f = LensPlan.cropFraction(planned: ultra.cardFraction, measuredPxPerMM: actual * 8064 / LensPlan.cardLongMM, photoLongPx: 8064)
        let r = PhotoCrop.rect(width: 8064, height: 6048, cardLong: f, margin: LensPlan.cropMargin, marginEnds: LensPlan.cropMarginEnds)
        let cardLong = actual * 8064, cardShort = cardLong * LensPlan.cardShortMM / LensPlan.cardLongMM
        expect(Double(r.width) >= cardLong + 2 * 0.1 * cardLong, "長邊 \(r.width) vs 卡片 \(cardLong)")
        expect(Double(r.height) >= cardShort + 2 * 0.1 * cardLong, "短邊 \(r.height) vs 卡片 \(cardShort)")
        // 舊的做法（只用計畫的比例）在這個距離會把卡片的左右切掉
        let old = PhotoCrop.rect(width: 8064, height: 6048, cardLong: ultra.cardFraction, margin: LensPlan.cropMargin, marginEnds: LensPlan.cropMarginEnds)
        expect(Double(old.height) < cardShort + 2 * 0.1 * cardLong)
        // 量不到卡片、或量到的比計畫小：照計畫
        expectNear(LensPlan.cropFraction(planned: 0.47, measuredPxPerMM: nil, photoLongPx: 8064), 0.47, 1e-9)
        expectNear(LensPlan.cropFraction(planned: 0.47, measuredPxPerMM: 20, photoLongPx: 8064), 0.47, 1e-9)
    }
    test("這顆鏡頭本來就到不了 35：不擋，照拍（畫面會說拿到幾 px/mm）") {
        let r = LensPlan.live(longShare: wide.cardFraction, plan: wide, photoLongPx: 8064, photoShortPx: 6048, slab: false)!
        expect(r.verdict == .ok)
        expectNear(r.pxPerMM, 24.1, 0.1)
    }

    // 掃光影片：主鏡頭 1080p 的視角 74.6°、不損畫質放大 2 倍是實機紀錄的數字；4K 那一列是假設（48MP 感光元件裁 4K 也能放大約 2 倍）
    let w1080 = LensPlan.VideoFormat(width: 1920, height: 1080, fovDeg: 74.597, losslessZoom: 2, maxZoom: 100)
    let w4k = LensPlan.VideoFormat(width: 3840, height: 2160, fovDeg: 74.597, losslessZoom: 2, maxZoom: 100)
    test("影片：主鏡頭 1080p 和實機紀錄一樣（放大 2 倍、約 11 px/mm）") {
        let v = LensPlan.video([w1080], minFocusMM: 200, sharpShare: 0.9)!
        expectNear(v.zoom, 2, 1e-9)
        expectNear(v.pxPerMM, 10.96, 0.05)
    }
    test("影片：有 4K 60fps 就用 4K（卡片像素多一倍）") {
        let v = LensPlan.video([w1080, w4k], minFocusMM: 200, sharpShare: 0.9)!
        expect(v.format == w4k)
        expect(v.pxPerMM > 20, "\(v.pxPerMM)")
    }
    test("影片：卡片最多佔畫面寬 70%（放大倍率不會超過）") {
        let u4k = LensPlan.VideoFormat(width: 3840, height: 2160, fovDeg: 104, losslessZoom: 3, maxZoom: 100)
        let v = LensPlan.video([u4k], minFocusMM: 20, sharpShare: 0.6)!
        expect(v.widthFill <= LensPlan.sweepCardWidthFill + 1e-9)
        expect(v.distanceMM >= LensPlan.minWorkingMM)
    }
    test("影片：兩顆差不到 5% 挑手機比較遠的（比較不擋燈）") {
        let a = LensPlan.Video(format: w4k, distanceMM: 230, zoom: 2, widthFill: 0.67, pxPerMM: 23.0, limit: .focus)
        let b = LensPlan.Video(format: w4k, distanceMM: 70, zoom: 1.2, widthFill: 0.70, pxPerMM: 24.0, limit: .shade)
        expect(LensPlan.pickVideo([b, a]) == 1)
        let c = LensPlan.Video(format: w4k, distanceMM: 70, zoom: 1.2, widthFill: 0.70, pxPerMM: 30.0, limit: .shade)
        expect(LensPlan.pickVideo([c, a]) == 0)
    }
}

func flowTests() {
    test("步驟：拍好正面照就到正面掃光，略過的不再回去，都好了是完成") {
        expect(ScanFlow.next(after: .front, have: [.front], skipped: []) == .frontSweep)
        expect(ScanFlow.next(after: .frontSweep, have: [.front], skipped: [.frontSweep]) == .back)
        expect(ScanFlow.next(after: .backSweep, have: [.front, .back, .backSweep], skipped: [.frontSweep]) == nil)
    }
    test("步驟：從步驟列跳到後面拍完，會回頭補前面還缺的") {
        expect(ScanFlow.next(after: .backSweep, have: [.back, .backSweep], skipped: []) == .front)
    }
    test("打開掃描：什麼都沒有 → 正面照；拍到一半 → 完成頁") {
        expect(ScanFlow.opening(have: []) == .front)
        expect(ScanFlow.opening(have: [.front]) == nil)
    }
    test("打開掃描：草稿是另一張卡拍到一半的，要先問，不能直接改成這張卡") {
        expect(ScanFlow.resume(draftCard: nil, hasFiles: false, requested: "c001") == .open(card: "c001"))
        expect(ScanFlow.resume(draftCard: "c002", hasFiles: false, requested: "c001") == .open(card: "c001"))
        expect(ScanFlow.resume(draftCard: "c001", hasFiles: true, requested: "c001") == .open(card: "c001"))
        expect(ScanFlow.resume(draftCard: nil, hasFiles: true, requested: nil) == .open(card: nil))
        // 新的一張拍了正面、退出，再按「再掃一次這張卡」：不能把那張照片當成 c001 的
        expect(ScanFlow.resume(draftCard: nil, hasFiles: true, requested: "c001") == .ask(draftCard: nil))
        expect(ScanFlow.resume(draftCard: "c002", hasFiles: true, requested: "c001") == .ask(draftCard: "c002"))
        expect(ScanFlow.resume(draftCard: "c002", hasFiles: true, requested: nil) == .ask(draftCard: "c002"))
        expect(ScanFlow.draftName(nil) == "新的一張")
        expect(ScanFlow.draftName("c002").contains("c002"))
    }
    test("草稿的卡片編號存在手機上：關掉 app 再開還知道是哪一張的；舊的紀錄沒有這一欄也讀得出來") {
        var m = UploadMemo()
        m.card = "c002"
        let back = try! JSONDecoder().decode(UploadMemo.self, from: try! JSONEncoder().encode(m))
        expect(back.card == "c002")
        let old = try! JSONDecoder().decode(UploadMemo.self, from: Data("{\"discard\":[]}".utf8))
        expect(old.card == nil)
    }
    test("評級盒：卡片外面套著長邊約 1.5 倍、比例約 0.62 的矩形才算；套卡（比例 0.75）、旁邊別的矩形不算") {
        func f(_ cx: Double, _ cy: Double, long: Double, short: Double) -> CardFinder.Found {
            let (hx, hy) = (short / 2 / 1000, long / 2 / 1000)
            let c = [CGPoint(x: cx - hx, y: cy - hy), CGPoint(x: cx + hx, y: cy - hy), CGPoint(x: cx + hx, y: cy + hy), CGPoint(x: cx - hx, y: cy + hy)]
            return CardFinder.Found(corners: c, longPx: long, shortPx: short, centre: CGPoint(x: cx, y: cy), confidence: 1, longShare: long / 1000)
        }
        let card = f(0.5, 0.55, long: 400, short: 286)
        let box = f(0.5, 0.48, long: 618, short: 382)
        expect(CardFinder.slab(around: card, in: [box]) != nil)
        expect(CardFinder.slab(around: card, in: [f(0.5, 0.55, long: 470, short: 360)]) == nil, "套卡")
        expect(CardFinder.slab(around: card, in: [f(0.1, 0.1, long: 618, short: 382)]) == nil, "沒套住卡片")
        expect(CardFinder.slab(around: card, in: [f(0.5, 0.55, long: 900, short: 560)]) == nil, "大太多（桌墊）")
        expect(CardFinder.slab(around: card, in: []) == nil)
    }
    test("掃光影片：4K 不再被說「不是 1080p」，比 1080p 小才說") {
        expect(ScanFlow.sweepVideoProblems(width: 2160, height: 3840, fps: 60, seconds: 5).isEmpty)
        expect(ScanFlow.sweepVideoProblems(width: 1080, height: 1920, fps: 60, seconds: 5).isEmpty)
        expect(!ScanFlow.sweepVideoProblems(width: 720, height: 1280, fps: 60, seconds: 5).isEmpty)
    }
    test("掃光影片：錄到一半停掉的（不到 3 秒）要停下來說，不會當成好的") {
        expect(ScanFlow.sweepVideoProblems(width: 1080, height: 1920, fps: 60, seconds: 1) == ["只有 1.0 秒（要 3–5 秒）"])
        expect(ScanFlow.sweepVideoProblems(width: 1080, height: 1920, fps: 60, seconds: 3).isEmpty)
    }
    test("照片要不要重拍：糊了、或卡片太小（鏡頭做得到 35 時）才重拍；量不到卡片不算") {
        expect(ScanFlow.photoProblems(sharpness: 30, sharpThreshold: 12, pxPerMM: 41, plannedPxPerMM: 43).isEmpty)
        expect(ScanFlow.photoProblems(sharpness: 8, sharpThreshold: 12, pxPerMM: 41, plannedPxPerMM: 43).count == 1)
        expect(ScanFlow.photoProblems(sharpness: 30, sharpThreshold: 12, pxPerMM: 22, plannedPxPerMM: 43).count == 1)
        expect(ScanFlow.photoProblems(sharpness: 30, sharpThreshold: 12, pxPerMM: 22, plannedPxPerMM: 24).isEmpty)
        expect(ScanFlow.photoProblems(sharpness: 30, sharpThreshold: 12, pxPerMM: nil, plannedPxPerMM: 43).isEmpty)
    }
    test("手機沒認出卡片（第 30 輪）：照片裡沒找到、按快門時也沒說可以拍，才說一句；從相簿選的、影片不說") {
        func gate(_ verdict: String?) -> [String: Any] { verdict.map { ["counts": [:], "at_shutter": ["verdict": $0]] } ?? ["counts": [:]] }
        let hint = "手機沒認出卡片，Mac 會再找一次"
        expect(ScanFlow.unseenHint(["card_found": false, "live_gate": gate(nil)]) == hint)            // 預覽裡也沒有卡片（camera.live 是 nil）
        expect(ScanFlow.unseenHint(["card_found": false, "live_gate": gate("tooFar")]) == hint)       // 按了「還是要拍」
        expect(ScanFlow.unseenHint(["card_found": false]) == hint)
        expect(ScanFlow.unseenHint(["card_found": false, "live_gate": gate("ok")]) == nil)
        expect(ScanFlow.unseenHint(["card_found": true, "live_gate": gate(nil)]) == nil)
        expect(ScanFlow.unseenHint([:]) == nil && ScanFlow.unseenHint(["fps": 60]) == nil)
        expect("\(LensPlan.Live.Verdict.ok)" == "ok")          // 拍攝紀錄寫的就是這個字
    }
}
