import Foundation

/// 拍法的算術：一顆鏡頭的數字（全部是手機自己回報的：最近對焦距離、視角、照片／影片的像素）→ 手機要拿多遠、卡片上 1 公釐有幾個像素。
/// 純計算，不碰相機，所以可以在模擬器和 Mac 上測（ios/Tests）。
///
/// 照片的規則（2026-12-20 第 7 輪改的）：每一顆鏡頭都找「卡片 px/mm 最高、又對得到焦、又放得下」的距離，再挑 px/mm 最高的那顆。
/// 距離越近 px/mm 越高，所以距離 = 下面四個下限裡最大的那一個：
///   1. 對焦：最近對焦距離 × focusMargin
///   2. 影子：至少 minWorkingMM（7 公分），再近手機會擋光、在卡片上留影子
///   3. 放得下：卡片加上裁切留邊（評級盒的標籤也在裡面）要在畫面中間 frameShare 以內
///   4. 清楚：卡片本身要在畫面中間 sharpShare 以內（超廣角的四周比較糊，所以它的比例比較小）
/// 舊規則只在主鏡頭和望遠之中挑，超廣角幾乎不會被選到；這支手機主鏡頭最近只能對焦 20 公分，照片只有 24 px/mm，
/// 比原相機的微距（超廣角）32～40 px/mm 還差。
enum LensPlan {
    static let cardLongMM = 88.0
    static let cardShortMM = 63.0
    /// 照片的目標：卡片上 1 mm 至少 35 個像素。手機做不到時照樣拍，但要說出拿到幾 px/mm。
    static let targetPhotoPxPerMM = 35.0
    /// 手機至少離卡片 7 公分：再近手機會擋光、在卡片上留影子
    static let minWorkingMM = 70.0
    /// 框比「最近對焦距離」再遠 15%（按快門時先對焦一次、再前後各拍一張挑最清楚的）
    static let focusMargin = 1.15
    /// 存檔的照片：卡片長邊方向的左右每一邊多留卡片長邊的 18%（約 16 mm），Mac 找卡片要看得到卡片四周的背景
    static let cropMargin = 0.18
    /// 卡片短邊外面（上下）每一邊多留卡片長邊的 45%（約 40 mm）：評級盒的標籤在卡片上緣外 10～35 mm
    static let cropMarginEnds = 0.45
    /// 卡片加留邊要在畫面中間這個比例以內（四周留一點給手晃和變形校正的裁邊）
    static let frameShare = 0.95
    /// 卡片本身要在畫面中間這個比例以內才算清楚。暫定、還沒在手機上量過：主鏡頭和望遠 0.9、超廣角 0.6
    /// （超廣角近拍四周會糊、會被變形校正拉長）。每張照片都會量卡片四個角和中間的清晰度（拍攝紀錄 corner_sharpness），
    /// 下一次實機測試用它來改這兩個數字。
    static func sharpShare(ultraWide: Bool) -> Double { ultraWide ? 0.6 : 0.9 }

    /// 裁切後的照片要涵蓋的範圍（公釐）：長邊方向、短邊方向
    static var cropLongMM: Double { cardLongMM * (1 + 2 * cropMarginEnds) }
    static var cropShortMM: Double { cardShortMM + 2 * cropMargin * cardLongMM }

    /// 距離被哪一個下限決定
    enum Limit: String {
        case focus, shade, frame, sharp
        var text: String {
            switch self {
            case .focus: return "最近對焦距離"
            case .shade: return "不擋光（至少 7 公分）"
            case .frame: return "卡片和留邊要放得下"
            case .sharp: return "卡片要在畫面中間清楚的範圍"
            }
        }
    }

    struct Photo: Equatable {
        let distanceMM: Double
        let pxPerMM: Double
        /// 卡片長邊佔照片長邊的比例（黃框大小、裁切用）
        let cardFraction: Double
        let limit: Limit
    }

    /// fovDeg = 照片那個格式的水平視角（感光元件長邊）；變形校正打開時要用校正後的視角。
    /// minFocusMM ≤ 0（手機沒回報）→ nil：不知道對不對得到焦，不能算。
    static func photo(fovDeg: Double, minFocusMM: Int, longPx: Int, shortPx: Int, sharpShare: Double) -> Photo? {
        guard minFocusMM > 0, fovDeg > 1, fovDeg < 179, longPx > 0, shortPx > 0 else { return nil }
        let k = 2 * tan(fovDeg / 2 * .pi / 180)                  // 畫面長邊 = k × 距離
        let aspect = Double(shortPx) / Double(longPx)
        let candidates: [(Double, Limit)] = [
            (Double(minFocusMM) * focusMargin, .focus),
            (minWorkingMM, .shade),
            (max(cropLongMM, cropShortMM / aspect) / (frameShare * k), .frame),
            (max(cardLongMM, cardShortMM / aspect) / (sharpShare * k), .sharp),
        ]
        let (d, limit) = candidates.max { $0.0 < $1.0 }!
        let field = k * d
        return Photo(distanceMM: d, pxPerMM: Double(longPx) / field, cardFraction: cardLongMM / field, limit: limit)
    }

    // MARK: 掃光影片

    /// 掃光影片裡卡片寬度（63 mm）最多佔畫面寬度（直拿的短邊）多少：四周要留一點，卡片轉動、手晃時才不會出框
    static let sweepCardWidthFill = 0.70
    /// 兩顆鏡頭的影片 px/mm 差不到 5% 時，挑手機離卡片比較遠的那顆：掃光要讓燈光照到卡片，手機越近擋越多
    static let sweepTie = 0.05

    struct VideoFormat: Equatable {
        let width: Int
        let height: Int
        let fovDeg: Double
        /// 感光元件裁切、不損畫質的最大放大倍率（videoZoomFactorUpscaleThreshold）
        let losslessZoom: Double
        let maxZoom: Double
    }

    struct Video: Equatable {
        let format: VideoFormat
        let distanceMM: Double
        let zoom: Double
        /// 卡片寬度佔畫面短邊的比例
        let widthFill: Double
        let pxPerMM: Double
        let limit: Limit
    }

    /// 這顆鏡頭 60fps 的格式裡，卡片上像素最多的那一個（一樣多時挑像素少的格式：檔案小）。
    static func video(_ formats: [VideoFormat], minFocusMM: Int, sharpShare: Double) -> Video? {
        guard minFocusMM > 0 else { return nil }
        var best: Video?
        for f in formats where f.fovDeg > 1 && f.fovDeg < 179 && f.width > 0 && f.height > 0 {
            let k = 2 * tan(f.fovDeg / 2 * .pi / 180)
            let (long, short) = (Double(max(f.width, f.height)), Double(min(f.width, f.height)))
            let candidates: [(Double, Limit)] = [
                (Double(minFocusMM) * focusMargin, .focus),
                (minWorkingMM, .shade),
                (max(cardLongMM, cardShortMM * long / short) / (sharpShare * k), .sharp),
            ]
            let (d, limit) = candidates.max { $0.0 < $1.0 }!
            let shortField = k * d * short / long
            let natural = cardShortMM / shortField
            let zoom = min(max(sweepCardWidthFill / natural, 1), max(f.losslessZoom, 1), max(f.maxZoom, 1))
            let fill = natural * zoom
            let v = Video(format: f, distanceMM: d, zoom: zoom, widthFill: fill, pxPerMM: fill * short / cardShortMM, limit: limit)
            if let b = best {
                let same = abs(v.pxPerMM - b.pxPerMM) <= 0.01
                let better = v.pxPerMM > b.pxPerMM + 0.01 || (same && f.width * f.height < b.format.width * b.format.height)
                if !better { continue }
            }
            best = v
        }
        return best
    }

    /// 在好幾顆鏡頭的影片計畫裡挑一個：px/mm 最高；差不到 sweepTie 時挑距離比較遠的。回傳 index。
    static func pickVideo(_ plans: [Video?]) -> Int? {
        let ok = plans.indices.filter { plans[$0] != nil }
        guard let top = ok.map({ plans[$0]!.pxPerMM }).max() else { return nil }
        return ok.filter { plans[$0]!.pxPerMM >= top * (1 - sweepTie) }
            .max { plans[$0]!.distanceMM < plans[$1]!.distanceMM }
    }

    // MARK: 拍的時候：畫面裡找到的卡片 → 手機現在離卡片多遠、照片會有幾 px/mm

    struct Live: Equatable {
        enum Verdict: Equatable { case ok, tooFar, tooClose }
        let pxPerMM: Double
        let distanceMM: Double
        let verdict: Verdict
        /// 這一格是照評級盒算的（上下要留標籤那 40 mm）
        let slab: Bool
    }

    /// longShare = 卡片長邊佔畫面長邊的比例（從預覽畫面量的）；plan = 這顆鏡頭的計畫；photoLongPx、photoShortPx = 照片的像素。
    /// 太遠：照片會低於目標，而且這顆鏡頭近一點做得到（做不到就不算太遠，照樣拍）。
    /// 太近：卡片加留邊放不進畫面。裸卡四周各留 cropMargin（約 16 mm，Mac 找卡片的邊要看得到背景）；
    /// 看到評級盒（slab）時上下要留 cropMarginEnds（約 40 mm，標籤在那裡）。
    /// 第 7 輪以前裸卡也照評級盒留邊：超廣角上只有約 6.3～8.7 公分可以按快門；改成這樣是約 4.8～8.7 公分。
    static func live(longShare: Double, plan: Photo, photoLongPx: Int, photoShortPx: Int, slab: Bool) -> Live? {
        guard longShare > 0.02, longShare < 1.5, photoLongPx > 0, photoShortPx > 0 else { return nil }
        let px = longShare * Double(photoLongPx) / cardLongMM
        let d = plan.distanceMM * plan.cardFraction / longShare
        let reachable = plan.pxPerMM >= targetPhotoPxPerMM
        let aspect = Double(photoShortPx) / Double(photoLongPx)
        let needLong = longShare * (1 + 2 * (slab ? cropMarginEnds : cropMargin))
        let needShort = longShare * (cardShortMM / cardLongMM + 2 * cropMargin) / aspect
        var verdict = Live.Verdict.ok
        if needLong > 1.0 || needShort > 1.0 { verdict = .tooClose }
        else if reachable && px < targetPhotoPxPerMM { verdict = .tooFar }
        return Live(pxPerMM: px, distanceMM: d, verdict: verdict, slab: slab)
    }

    /// 存檔裁切用的「卡片長邊佔照片長邊的比例」：照計畫（黃框）的，但照片裡量到的卡片比較大時（手機比計畫近）用量到的，
    /// 不然卡片的左右會被裁掉。量不到卡片就照計畫。
    static func cropFraction(planned: Double, measuredPxPerMM: Double?, photoLongPx: Int) -> Double {
        guard let px = measuredPxPerMM, px > 0, photoLongPx > 0 else { return planned }
        return max(planned, px * cardLongMM / Double(photoLongPx))
    }
}
