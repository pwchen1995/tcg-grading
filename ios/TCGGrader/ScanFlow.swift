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

/// 設定 →「實驗室」的開關。條紋掃描：實機測過，紙卡上看不到條紋、評級盒只拍到塑膠，對評分沒有幫助，所以預設關、不在一般流程裡。
enum Lab {
    /// 存在 UserDefaults（和 Mac 的位址、鏡頭選擇放在一起）
    static let fringeKey = "labFringeScan"
    static let fringeDefault = false

    /// 開關現在是開還是關（沒設定過 = 預設）
    static func fringeOn(_ defaults: UserDefaults) -> Bool {
        defaults.object(forKey: fringeKey) as? Bool ?? fringeDefault
    }

    /// 設定裡開關下面那一行
    static let fringeNote = "紙卡上看不到條紋，所以現在對評分沒有幫助。打開只是多錄一段影片，給開發用。"
    /// 開關開著時，完成頁問的那一段（不說能找到傷）
    static let fringeOfferTitle = "也錄條紋影片？"
    static let fringeOfferBody = "手機螢幕朝下拿在卡片上方，螢幕放會動的條紋，前鏡頭錄 8 秒。只給開發用，不會讓評分更準。可以不錄。"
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

    /// 完成頁要不要問「也錄條紋影片？」：只有實驗室的開關開著、而且這次還沒按「不用了」才問。
    static func offersFringe(labOn: Bool, dismissed: Bool) -> Bool {
        labOn && !dismissed
    }

    /// 這一格要不要上傳：條紋影片只有實驗室的開關開著才傳（更新前錄的、開關又關著的不傳，一段可能好幾百 MB）。
    static func uploads(_ slot: Slot, labOn: Bool) -> Bool {
        labOn || !slot.isFringe
    }

    /// 開關關著、草稿裡卻有的條紋影片：完成頁列一行，傳完搬到「檔案」app 的條紋影片資料夾（Draft.keepForLab）。
    static func strayFringe(have: Set<Slot>, labOn: Bool) -> [Slot] {
        labOn ? [] : [Slot.frontFringe, .backFringe].filter { have.contains($0) }
    }

    static func strayFringeText(_ n: Int) -> String {
        "草稿裡還有 \(n) 段條紋影片（實驗室）：不會上傳，傳完放到「檔案」app 的「\(Draft.labFolderName)」。"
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

    /// 最後一步拍好（或略過）以後，要不要直接放進寄件匣：四步都拍了或略過、照片夠（ready = 沒有 Draft.problem）。
    /// 實驗室的開關開著時先到完成頁，才問得到條紋影片。
    static func putsAway(have: Set<Slot>, skipped: Set<Slot>, ready: Bool, labOn: Bool) -> Bool {
        ready && !labOn && Slot.steps.allSatisfy { have.contains($0) || skipped.contains($0) }
    }

    /// 上一版留下來的草稿是不是拍完了、只差上傳：四步都有，或已經按過上傳（Mac 上開好了一筆）
    static func wasComplete(have: Set<Slot>, uploadBegan: Bool) -> Bool {
        uploadBegan || Slot.steps.allSatisfy(have.contains)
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

    /// 手機沒認出卡片（按快門時的預覽沒說可以拍，拍好的照片裡也沒找到），照樣往下走：說一句，不擋。從相簿選的沒有拍攝紀錄，不說。
    static func unseenHint(_ meta: [String: Any]) -> String? {
        let shutter = (meta["live_gate"] as? [String: Any])?["at_shutter"] as? [String: Any]      // 那時候預覽裡沒有卡片：沒有這一格
        return meta["card_found"] as? Bool == false && shutter?["verdict"] as? String != "ok" ? "手機沒認出卡片，Mac 會再找一次" : nil
    }

    /// 掃光影片和 Mac 那邊的條件（至少 1080p、60fps、3–5 秒）不合的地方。4K 也收（Mac 會縮到它的工作解析度）。
    static func sweepVideoProblems(width: Int, height: Int, fps: Double, seconds: Double) -> [String] {
        var warn: [String] = []
        if min(width, height) < 1080 { warn.append("畫質比 1080p 低") }
        if fps < 50 { warn.append(String(format: "每秒只有 %.0f 格（要 60 格）", fps)) }
        if seconds < 3 { warn.append(String(format: "只有 %.1f 秒（要 3–5 秒）", seconds)) }      // 錄到一半停掉、離開的
        if seconds > 6 { warn.append(String(format: "有 %.0f 秒，比 3–5 秒長很多", seconds)) }
        return warn
    }
}
