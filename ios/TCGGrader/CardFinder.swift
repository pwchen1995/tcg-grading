import CoreGraphics
import CoreVideo
import Foundation
import ImageIO
import Vision

/// 在畫面裡找卡片（Vision 的找矩形，比例限在卡片 63:88 附近），量卡片長邊有幾個像素。
/// 用在兩個地方：拍之前（預覽的每幾格）算「手機離卡片幾公分、照片會有幾 px/mm」；拍之後（存好的照片）量實際的 px/mm 和卡片有沒有在裁切框裡。
/// 不用 ML 模型、不改照片。找不到（閃卡和桌面分不開、手擋到）回傳 nil，呼叫的地方要當成「不知道」，不能當成「不合格」。
enum CardFinder {
    struct Found: Equatable {
        /// 四個角（0–1，原點在左上，x 往右、y 往下；照影像本來的方向，沒有轉正）
        let corners: [CGPoint]
        /// 卡片長邊、短邊各有幾個像素（兩條邊的平均），用影像本身的像素算
        let longPx: Double
        let shortPx: Double
        /// 卡片中心（0–1）
        let centre: CGPoint
        let confidence: Float
        /// 卡片長邊佔影像長邊的比例
        let longShare: Double
    }

    /// 卡片 63:88 = 0.716。評級盒約 0.6，比例限在 0.64–0.80 就不會把盒子當成卡片
    static let minAspect: Float = 0.64
    static let maxAspect: Float = 0.80

    static func request() -> VNDetectRectanglesRequest {
        let r = VNDetectRectanglesRequest()
        r.minimumAspectRatio = minAspect
        r.maximumAspectRatio = maxAspect
        r.minimumSize = 0.2
        r.maximumObservations = 4
        r.quadratureTolerance = 12
        r.minimumConfidence = 0.5
        return r
    }

    static func find(_ image: CGImage) -> Found? {
        let r = request()
        guard (try? VNImageRequestHandler(cgImage: image, options: [:]).perform([r])) != nil else { return nil }
        return best(r.results ?? [], width: image.width, height: image.height)
    }

    static func find(_ buffer: CVPixelBuffer) -> Found? {
        let r = request()
        guard (try? VNImageRequestHandler(cvPixelBuffer: buffer, options: [:]).perform([r])) != nil else { return nil }
        return best(r.results ?? [], width: CVPixelBufferGetWidth(buffer), height: CVPixelBufferGetHeight(buffer))
    }

    /// 照片檔：縮到長邊 maxSide 再找（快、省記憶體），量到的像素再換回原圖的像素。
    static func find(url: URL, maxSide: Int = 1600) -> (found: Found, imageLong: Int)? {
        guard let src = CGImageSourceCreateWithURL(url as CFURL, nil),
              let p = CGImageSourceCopyPropertiesAtIndex(src, 0, nil) as? [CFString: Any],
              let w = p[kCGImagePropertyPixelWidth] as? Int, let h = p[kCGImagePropertyPixelHeight] as? Int else { return nil }
        let options: [CFString: Any] = [
            kCGImageSourceCreateThumbnailFromImageAlways: true,
            kCGImageSourceCreateThumbnailWithTransform: false,       // 不轉正：和 crop 用的方向一樣（感光元件方向）
            kCGImageSourceThumbnailMaxPixelSize: min(maxSide, max(w, h)),
        ]
        guard let thumb = CGImageSourceCreateThumbnailAtIndex(src, 0, options as CFDictionary), let f = find(thumb) else { return nil }
        let scale = Double(max(w, h)) / Double(max(thumb.width, thumb.height))
        let found = Found(corners: f.corners, longPx: f.longPx * scale, shortPx: f.shortPx * scale, centre: f.centre,
                          confidence: f.confidence, longShare: f.longShare)
        return (found, max(w, h))
    }

    // MARK: 評級盒

    /// 評級盒的外框：PSA 約 84 × 136 mm（BGS、CGC 差不多），短長比約 0.62，長邊約卡片的 1.5 倍。
    /// 套卡（toploader，約 77 × 101 mm）比例 0.75、長邊 1.15 倍，不算。
    static let slabMinAspect: Float = 0.52
    static let slabMaxAspect: Float = 0.68
    static let slabLongRatio = 1.3...1.8

    static func slabRequest() -> VNDetectRectanglesRequest {
        let r = VNDetectRectanglesRequest()
        r.minimumAspectRatio = slabMinAspect
        r.maximumAspectRatio = slabMaxAspect
        r.minimumSize = 0.3
        r.maximumObservations = 6
        r.quadratureTolerance = 12
        r.minimumConfidence = 0.5
        return r
    }

    /// 預覽的一格：卡片（找不到是 nil）和卡片外面有沒有評級盒（找不到 = 沒看到，不是「一定沒有」）
    static func look(_ buffer: CVPixelBuffer) -> (card: Found?, slab: Found?) {
        let r = request(), s = slabRequest()
        guard (try? VNImageRequestHandler(cvPixelBuffer: buffer, options: [:]).perform([r, s])) != nil else { return (nil, nil) }
        let (w, h) = (CVPixelBufferGetWidth(buffer), CVPixelBufferGetHeight(buffer))
        guard let card = best(r.results ?? [], width: w, height: h) else { return (nil, nil) }
        let boxes = (s.results ?? []).compactMap { best([$0], width: w, height: h) }
        return (card, slab(around: card, in: boxes))
    }

    /// 照片檔（縮到長邊 maxSide）：同上。Mac 上量真實照片用（out/build 的檢查程式）。
    static func look(_ image: CGImage) -> (card: Found?, slab: Found?) {
        let r = request(), s = slabRequest()
        guard (try? VNImageRequestHandler(cgImage: image, options: [:]).perform([r, s])) != nil else { return (nil, nil) }
        guard let card = best(r.results ?? [], width: image.width, height: image.height) else { return (nil, nil) }
        let boxes = (s.results ?? []).compactMap { best([$0], width: image.width, height: image.height) }
        return (card, slab(around: card, in: boxes))
    }

    /// 候選矩形裡套住卡片中心、長邊是卡片 1.3～1.8 倍的那一個（評級盒）
    static func slab(around card: Found, in candidates: [Found]) -> Found? {
        candidates.filter { b in
            let xs = b.corners.map(\.x), ys = b.corners.map(\.y)
            let inside = (xs.min()! ... xs.max()!).contains(card.centre.x) && (ys.min()! ... ys.max()!).contains(card.centre.y)
            return inside && slabLongRatio.contains(b.longPx / max(card.longPx, 1))
        }.max { $0.longPx < $1.longPx }
    }

    /// 好幾個矩形時挑最大的（卡片在框裡時就是最大的那個，裡面的圖框比較小）
    static func best(_ results: [VNRectangleObservation], width: Int, height: Int) -> Found? {
        let (w, h) = (Double(width), Double(height))
        func px(_ p: CGPoint) -> CGPoint { CGPoint(x: Double(p.x) * w, y: (1 - Double(p.y)) * h) }
        var out: Found?
        for o in results {
            let tl = px(o.topLeft), tr = px(o.topRight), br = px(o.bottomRight), bl = px(o.bottomLeft)
            let a = (hypot(tr.x - tl.x, tr.y - tl.y) + hypot(br.x - bl.x, br.y - bl.y)) / 2
            let b = (hypot(bl.x - tl.x, bl.y - tl.y) + hypot(br.x - tr.x, br.y - tr.y)) / 2
            let (long, short) = (max(a, b), min(a, b))
            guard long > 0, long > (out?.longPx ?? 0) else { continue }
            let corners = [tl, tr, br, bl].map { CGPoint(x: $0.x / w, y: $0.y / h) }
            let centre = CGPoint(x: corners.map(\.x).reduce(0, +) / 4, y: corners.map(\.y).reduce(0, +) / 4)
            out = Found(corners: corners, longPx: long, shortPx: short, centre: centre, confidence: o.confidence,
                        longShare: long / max(w, h))
        }
        return out
    }
}
