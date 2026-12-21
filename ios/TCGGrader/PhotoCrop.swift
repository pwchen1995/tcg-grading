import CoreGraphics
import Foundation
import ImageIO
import UniformTypeIdentifiers

/// 在手機上把照片裁成「黃框 + 四周留邊」，不縮放、不修圖，原像素照搬。
/// EXIF 原樣保留（焦距、鏡頭型號……），只改兩樣：35 mm 等效焦距乘上裁切倍率（裁切後的視角變小，等效焦距要跟著變長，
/// Mac 用它算傾斜角）、像素尺寸。GPS 一律拿掉。
enum PhotoCrop {
    struct Output {
        let url: URL
        let rect: CGRect            // 在原始照片（感光元件方向、沒轉正）裡的位置，像素
        let full: CGSize            // 原始照片尺寸
        let f35Before: Double?
        let f35After: Int?
        let codec: String
    }

    /// cardLong = 卡片長邊佔照片長邊的比例（卡片放滿黃框時）；margin = 左右每一邊多留卡片長邊的幾成；
    /// marginEnds = 上下（卡片短邊外面）每一邊多留的，評級盒的標籤在那裡。
    /// 裁切框以照片中心為中心（黃框就在預覽正中間），卡片長邊和照片長邊同方向（直拿手機拍直的卡片）。
    static func crop(_ src: URL, cardLong: Double, margin: Double, marginEnds: Double, quality: Double = 0.92) -> Output? {
        guard cardLong > 0,
              let source = CGImageSourceCreateWithURL(src as CFURL, nil),
              var props = CGImageSourceCopyPropertiesAtIndex(source, 0, nil) as? [CFString: Any],
              let image = CGImageSourceCreateImageAtIndex(source, 0, nil) else { return nil }
        let (w, h) = (Double(image.width), Double(image.height))
        let rect = PhotoCrop.rect(width: w, height: h, cardLong: cardLong, margin: margin, marginEnds: marginEnds)
        guard let cropped = image.cropping(to: rect) else { return nil }

        var exif = props[kCGImagePropertyExifDictionary] as? [CFString: Any] ?? [:]
        let f35 = (exif[kCGImagePropertyExifFocalLenIn35mmFilm] as? NSNumber)?.doubleValue
        var f35After: Int?
        if let f35, f35 > 0 {
            let factor = hypot(w, h) / hypot(Double(cropped.width), Double(cropped.height))
            f35After = Int((f35 * factor).rounded())
            exif[kCGImagePropertyExifFocalLenIn35mmFilm] = f35After
        }
        exif[kCGImagePropertyExifPixelXDimension] = cropped.width
        exif[kCGImagePropertyExifPixelYDimension] = cropped.height
        props[kCGImagePropertyExifDictionary] = exif
        props[kCGImagePropertyGPSDictionary] = nil
        props[kCGImagePropertyPixelWidth] = nil
        props[kCGImagePropertyPixelHeight] = nil
        props[kCGImageDestinationLossyCompressionQuality] = quality

        // HEIC 優先；這台裝置不能編 HEIC（例如模擬器）才用 JPEG
        for (type, ext) in [(UTType.heic, "heic"), (UTType.jpeg, "jpg")] {
            let url = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString + "." + ext)
            guard let dst = CGImageDestinationCreateWithURL(url as CFURL, type.identifier as CFString, 1, nil) else { continue }
            CGImageDestinationAddImage(dst, cropped, props as CFDictionary)
            if CGImageDestinationFinalize(dst) {
                return Output(url: url, rect: rect, full: CGSize(width: w, height: h), f35Before: f35, f35After: f35After,
                              codec: ext == "heic" ? "HEIC" : "JPEG")
            }
            try? FileManager.default.removeItem(at: url)
        }
        return nil
    }

    /// 裁切框（以照片中心為中心，超出照片的部分不要）
    static func rect(width w: Double, height h: Double, cardLong: Double, margin: Double, marginEnds: Double) -> CGRect {
        let long = min(max(w, h), (cardLong * (1 + 2 * marginEnds) * max(w, h)).rounded())
        let short = min(min(w, h), (cardLong * (63.0 / 88 + 2 * margin) * max(w, h)).rounded())
        let (cw, ch) = w >= h ? (long, short) : (short, long)
        return CGRect(x: ((w - cw) / 2).rounded(.down), y: ((h - ch) / 2).rounded(.down), width: cw, height: ch)
    }
}
