import AVFoundation
import Foundation

// 鏡頭挑選：只用舊版也有的介面（LensReport 的四個欄位、LensSurvey.pick），所以同一份測試在舊版上也編得過、而且會失敗。
// 主鏡頭的數字是 iPhone 17 Pro Max 實機上傳的拍攝紀錄裡的（最近對焦 200 mm、視角 72.04°、8064 × 6048）。
// 超廣角的數字手機還沒回報過（舊版的紀錄沒有鏡頭表）：最近對焦 20 mm（原相機的微距）、視角 106°、48MP 是假設，
// 下一次實機上傳的 lens_survey 會有真的數字。

func dims(_ w: Int32, _ h: Int32) -> CMVideoDimensions { CMVideoDimensions(width: w, height: h) }

let wide17 = LensReport(kind: .wide, minFocusMM: 200, fov: 72.04411, maxPhoto: dims(8064, 6048))
let ultra17 = LensReport(kind: .ultra, minFocusMM: 20, fov: 106, maxPhoto: dims(8064, 6048))
let teleUnreported = LensReport(kind: .tele, minFocusMM: -1, fov: 20, maxPhoto: dims(8064, 6048))

func lensPickTests() {
    test("主鏡頭在它自己的距離是 24 px/mm（和實機紀錄 expected_px_per_mm 24.109 一樣）") {
        expectNear(wide17.pxPerMM ?? 0, 24.109, 0.01)
    }
    test("自動挑鏡頭：這支手機挑超廣角（近拍 px/mm 最高）") {
        let (r, why) = LensSurvey.pick([wide17, teleUnreported, ultra17], choice: .auto)
        expect(r?.kind == .ultra, "挑到 \(r?.kind.rawValue ?? "nil")：\(why)")
    }
    test("超廣角：手機至少離卡片 7 公分，照片至少 35 px/mm") {
        expect((ultra17.workingMM ?? 0) >= 70, "距離 \(ultra17.workingMM ?? -1)")
        expect((ultra17.pxPerMM ?? 0) >= 35, "px/mm \(ultra17.pxPerMM ?? -1)")
    }
    test("沒有可以近拍的超廣角（最近對焦 15 公分）：主鏡頭贏") {
        let farUltra = LensReport(kind: .ultra, minFocusMM: 150, fov: 106, maxPhoto: dims(4032, 3024))
        let closeWide = LensReport(kind: .wide, minFocusMM: 100, fov: 70, maxPhoto: dims(8064, 6048))
        let (r, _) = LensSurvey.pick([closeWide, farUltra], choice: .auto)
        expect(r?.kind == .wide, "挑到 \(r?.kind.rawValue ?? "nil")")
    }
    test("設定裡指定鏡頭：照用") {
        expect(LensSurvey.pick([wide17, ultra17], choice: .wide).0?.kind == .wide)
    }
}
