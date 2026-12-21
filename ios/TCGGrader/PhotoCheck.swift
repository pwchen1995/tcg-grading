import CoreGraphics
import Foundation
import ImageIO

/// 拍好的一張照片量兩件事（不改照片）：
/// 1. 卡片實際有幾 px/mm：在照片裡找卡片的四個邊（CardFinder），卡片長邊的像素 ÷ 88 mm。找不到（閃卡和桌面分不開）就是 nil，當「不知道」。
/// 2. 四周有沒有比較糊：卡片四個角、四條邊的中間各取一小塊（都跨在卡片的邊上，內容差不多），算清晰度（Laplacian 標準差）。
///    角離鏡頭中心比較遠：falloff = 最糊的角 ÷ 四條邊中間的平均。超廣角近拍四周會糊，這個數字給下一次實機測試校正 LensPlan.sharpShare。
enum PhotoCheck {
    struct Result {
        var found = false
        var pxPerMM: Double?
        var corners: [Double] = []
        var middles: [Double] = []
        var falloff: Double? {
            guard corners.count == 4, middles.count == 4, let worst = corners.min() else { return nil }
            let mid = middles.reduce(0, +) / 4
            return mid > 0 ? worst / mid : nil
        }
    }

    /// cardFraction = 卡片長邊佔照片長邊的比例（黃框的大小）：找不到卡片時，角和邊的位置照黃框算。
    static func run(_ url: URL, cardFraction: Double) -> Result {
        var out = Result()
        guard let src = CGImageSourceCreateWithURL(url as CFURL, nil),
              let p = CGImageSourceCopyPropertiesAtIndex(src, 0, nil) as? [CFString: Any],
              let w = p[kCGImagePropertyPixelWidth] as? Int, let h = p[kCGImagePropertyPixelHeight] as? Int else { return out }
        let options: [CFString: Any] = [                     // 縮一半、不轉正（和裁切一樣是感光元件方向）
            kCGImageSourceCreateThumbnailFromImageAlways: true,
            kCGImageSourceCreateThumbnailWithTransform: false,
            kCGImageSourceThumbnailMaxPixelSize: max(w, h) / 2,
        ]
        guard let image = CGImageSourceCreateThumbnailAtIndex(src, 0, options as CFDictionary) else { return out }
        let (iw, ih) = (Double(image.width), Double(image.height))
        var corners: [CGPoint]
        var shortPx: Double
        if let f = CardFinder.find(image) {
            out.found = true
            out.pxPerMM = f.longPx * Double(max(w, h)) / max(iw, ih) / LensPlan.cardLongMM
            corners = f.corners.map { CGPoint(x: $0.x * iw, y: $0.y * ih) }
            shortPx = f.shortPx
        } else {
            let long = max(iw, ih) * min(max(cardFraction, 0.05), 1)
            let short = long * LensPlan.cardShortMM / LensPlan.cardLongMM
            let (cw, ch) = iw >= ih ? (long, short) : (short, long)
            let (x0, y0) = ((iw - cw) / 2, (ih - ch) / 2)
            corners = [CGPoint(x: x0, y: y0), CGPoint(x: x0 + cw, y: y0), CGPoint(x: x0 + cw, y: y0 + ch), CGPoint(x: x0, y: y0 + ch)]
            shortPx = short
        }
        let side = max(16, shortPx * 0.12)
        func patch(_ c: CGPoint) -> Double? {
            Sharpness.laplacianStd(image, in: CGRect(x: c.x - side / 2, y: c.y - side / 2, width: side, height: side).integral)
        }
        let mids = (0..<4).map { i in
            CGPoint(x: (corners[i].x + corners[(i + 1) % 4].x) / 2, y: (corners[i].y + corners[(i + 1) % 4].y) / 2)
        }
        let c = corners.compactMap(patch), m = mids.compactMap(patch)
        if c.count == 4 && m.count == 4 { (out.corners, out.middles) = (c, m) }
        return out
    }
}
