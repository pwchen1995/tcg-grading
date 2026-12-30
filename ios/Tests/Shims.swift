import UIKit
// 測試只編拍攝流程用到的幾個檔案。
// Outbox.swift 做清單小圖用的 DonePage.thumb 在 CaptureView.swift（整個拍攝畫面，不編進來）：測試裡不做小圖。
enum DonePage { static func thumb(_ url: URL) -> UIImage? { nil } }
