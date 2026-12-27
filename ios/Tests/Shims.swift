import UIKit
// 測試只編拍攝流程用到的幾個檔案；Draft.swift 用到的條紋掃描秒數在 FringeScreen.swift（SwiftUI 畫面，不編進來），這裡補一個一樣的值。
enum FringeSpec { static let recordSeconds = 8.0 }
// Outbox.swift 做清單小圖用的 DonePage.thumb 在 CaptureView.swift（整個拍攝畫面，不編進來）：測試裡不做小圖。
enum DonePage { static func thumb(_ url: URL) -> UIImage? { nil } }
