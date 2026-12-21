import Foundation

/// 一張卡要交的檔案。前四個是一般的四步（順序就是拍攝順序），後兩個是「條紋掃描（實驗）」。rawValue 是伺服器的欄位名稱。
/// 上傳順序 = allCases 的順序，所以條紋影片排最後：Mac 不收它們時，其他檔案已經傳完了。
enum Slot: String, CaseIterable, Identifiable {
    case front
    case frontSweep = "front_sweep"
    case back
    case backSweep = "back_sweep"
    case frontFringe = "front_fringe"
    case backFringe = "back_fringe"

    /// 一般的四步拍攝流程（步驟列），不含實驗的條紋掃描
    static let steps: [Slot] = [.front, .frontSweep, .back, .backSweep]

    var id: String { rawValue }
    var isVideo: Bool { self != .front && self != .back }
    var isFringe: Bool { self == .frontFringe || self == .backFringe }
    /// 同一面的照片那一格
    var photo: Slot { self == .front || self == .frontSweep || self == .frontFringe ? .front : .back }

    var title: String {
        switch self {
        case .front: return "正面照片"
        case .frontSweep: return "正面掃光影片"
        case .back: return "背面照片"
        case .backSweep: return "背面掃光影片"
        case .frontFringe: return "正面條紋掃描（實驗）"
        case .backFringe: return "背面條紋掃描（實驗）"
        }
    }

    /// 步驟列上的短名字
    var short: String {
        switch self {
        case .front: return "正面照"
        case .frontSweep: return "正面掃光"
        case .back: return "背面照"
        case .backSweep: return "背面掃光"
        case .frontFringe: return "正面條紋"
        case .backFringe: return "背面條紋"
        }
    }
}

/// 一次掃描的走法（純邏輯，ios/Tests 測）：步驟列 正面照 → 正面掃光 → 背面照 → 背面掃光 → 完成。
/// 拍好（或略過）一步就自己走到下一個還沒有、也沒略過的；都有了就是完成（nil）。
enum ScanFlow {
    static func next(after current: Slot?, have: Set<Slot>, skipped: Set<Slot>) -> Slot? {
        let rail = Slot.steps
        let start = current.flatMap { rail.firstIndex(of: $0) }.map { $0 + 1 } ?? 0
        let order = Array(rail[start...]) + Array(rail[..<start])        // 先往後找，再回頭找前面還缺的
        return order.first { !have.contains($0) && !skipped.contains($0) && $0 != current }
    }

    /// 打開掃描時在哪一步：草稿裡已經有檔案（上次拍到一半）→ 完成頁（看得到拍了什麼、缺什麼）；什麼都沒有 → 正面照
    static func opening(have: Set<Slot>) -> Slot? {
        have.isEmpty ? .front : nil
    }

    enum Resume: Equatable {
        /// 直接打開，草稿算這張卡的（nil = 新的一張）
        case open(card: String?)
        /// 草稿裡是另一張卡拍到一半的：先問「先傳那張／清掉重來」，不能把那些照片改算成這張卡的
        case ask(draftCard: String?)
    }

    /// 打開掃描時（requested = 從哪一張卡的頁面按的，nil = 新的一張）：草稿空的、或就是這張卡的 → 打開；是別張的 → 先問。
    static func resume(draftCard: String?, hasFiles: Bool, requested: String?) -> Resume {
        !hasFiles || draftCard == requested ? .open(card: requested) : .ask(draftCard: draftCard)
    }

    /// 對話框裡怎麼稱呼草稿那一張
    static func draftName(_ card: String?) -> String {
        card.map { "收藏裡的另一張卡（編號 " + $0 + "）" } ?? "新的一張"
    }

    /// 傳好以後打開哪一頁：Mac 的回覆有卡片編號（card_id）→ 卡片頁 #/card/<編號>；沒有 → 這次掃描的結果頁 #/scan/<編號>
    static func landing(base: String, scan: String, answer: [String: Any]?) -> URL? {
        if let card = answer?["card_id"] as? String, !card.isEmpty,
           let c = card.addingPercentEncoding(withAllowedCharacters: .urlPathAllowed) {
            return URL(string: base + "/#/card/" + c)
        }
        return URL(string: base + "/#/scan/" + scan)
    }

    /// 一張照片要不要重拍：回傳原因（空的 = 好）。糊了；或量到的 px/mm 低於目標、而且這顆鏡頭照計畫拿做得到（做不到的手機不擋，只說數字）。
    /// 量不到（找不到卡片的邊）不算不好。
    static func photoProblems(sharpness: Double?, sharpThreshold: Double, pxPerMM: Double?, plannedPxPerMM: Double?) -> [String] {
        var why: [String] = []
        if let s = sharpness, s < sharpThreshold {
            why.append(String(format: "這張糊了（清晰度 %.1f，要 %.0f 以上）：手機拿穩、等對焦再按", s, sharpThreshold))
        }
        let target = LensPlan.targetPhotoPxPerMM
        if let px = pxPerMM, px < target, (plannedPxPerMM ?? 0) >= target {
            why.append(String(format: "卡片只有 %.0f px/mm（要 %.0f）：手機再靠近一點，讓卡片貼齊框", px, target))
        }
        return why
    }

    /// 掃光影片和 Mac 那邊的條件（至少 1080p、60fps、3–5 秒）不合的地方。4K 也收（Mac 會縮到它的工作解析度）。
    static func sweepVideoProblems(width: Int, height: Int, fps: Double, seconds: Double) -> [String] {
        var warn: [String] = []
        if min(width, height) < 1080 { warn.append("比 1080p 小") }
        if fps < 50 { warn.append(String(format: "只有 %.0ffps（Mac 是照 60fps 調的）", fps)) }
        if seconds > 6 { warn.append(String(format: "有 %.0f 秒，比 3–5 秒長很多", seconds)) }
        return warn
    }
}
