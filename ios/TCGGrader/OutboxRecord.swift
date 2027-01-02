import Foundation

/// 寄件匣裡的一張卡（純資料和規則，不碰畫面、網路，ios/Tests 測）。
/// 一張卡一個資料夾：照片、影片、每一格的拍攝紀錄、capture.json（整張的拍攝紀錄）、record.json（就是這個）。
/// 一路：等上傳 → 開一筆 → 一個一個檔案傳 → 傳拍攝紀錄 → 請 Mac 開始算 → Mac 收下了（mac 不是 nil）→ 手機的檔案才刪。
struct OutboxRecord: Codable, Equatable, Identifiable {
    enum Step: Equatable { case create, upload(Slot), meta, start }
    /// Mac 收下以後的狀態。gone = Mac 說沒有這一筆（在 Mac 上刪掉了）；elsewhere = 傳到另一台 Mac 的，現在的位址查不到
    enum MacState: String, Codable { case queued, running, done, failed, gone, elsewhere }
    struct Problem: Codable, Equatable {
        var text: String
        /// Mac 明確不收這個檔案：不會自己一直重傳，等人按「再試一次」或下次回到 app
        var rejected = false
        /// 不收的是哪一格
        var slot: String?
    }

    let id: String                                    // 也是資料夾的名字
    let created: Date
    /// 收藏裡的哪一張卡（nil = 新的一張）
    let card: String?
    /// 欄位 → 檔名
    let files: [String: String]
    /// Mac 上那一筆：編號、已經傳過去的欄位
    var scan: ServerScan?
    var metaSent = false
    /// 請 Mac 開始算過（回答可能斷在路上）：再試之前先問 Mac 是不是已經收下，不要重算一次
    var startAsked = false
    var mac: MacState?
    /// Mac 給的編號（貼紙上的「No 66」，第 28 輪）：收下那一刻就有，以後不變。還沒給是 nil
    var no: Int?
    var macStep = ""
    /// Mac 收下的時間（重算的話是重算那一次）。Mac 照這個順序一張一張算
    var startedAt: Date?
    var problem: Problem?
    /// Mac 上的程式重開過、沒有算完：自己請它重算過一次了（只一次，再不行就等人按）
    var restarted = false
    /// 你按了「不傳這段影片」的那幾格
    var dropped: Set<String>?
    /// 還沒傳完時就有人在網頁按了計算（少算幾個檔案）：那一次算完再請 Mac 算一次
    var again: Bool?
    /// 清單說算好了，還沒打開結果看每一面有沒有判成
    var unread: Bool?

    var onMac: Bool { mac != nil }
    /// 還沒交給 Mac、而且該自己再試的
    var retriesItself: Bool { mac == nil && problem?.rejected != true }
    /// Mac 還在排隊或在算
    var computing: Bool { mac == .queued || mac == .running }
    var failed: Bool { mac == .failed || mac == .gone || (mac == .done && problem != nil) || problem?.rejected == true }
    /// 算好了，而且每一面都判了
    var finished: Bool { mac == .done && problem == nil && unread != true }
    /// Mac 收下以後才打得開那一頁（檔案還沒傳完時網頁會說沒有算完，在那裡按重新計算會少算幾個檔案）
    var opens: Bool { onMac && mac != .gone && mac != .elsewhere }
    /// Mac 不收的是掃光影片：可以不傳它，其他的照傳
    var droppable: Slot? {
        guard let problem, problem.rejected, let slot = problem.slot.flatMap(Slot.init(rawValue:)), slot == .frontSweep || slot == .backSweep else { return nil }
        return slot
    }
    func skips(_ slot: Slot) -> Bool { dropped?.contains(slot.rawValue) == true }

    /// record.json 讀不出來時，照資料夾裡的檔案重做一份（從頭傳）。沒有照片或影片就是 nil
    static func rebuilt(id: String, names: [String], card: String?, created: Date) -> OutboxRecord? {
        var files: [String: String] = [:]
        for name in names {
            if let slot = Slot(rawValue: (name as NSString).deletingPathExtension) { files[slot.rawValue] = name }
        }
        return files.isEmpty ? nil : OutboxRecord(id: id, created: created, card: card, files: files)
    }

    private func sent(_ slot: Slot) -> Bool { scan?.sent.contains(slot.rawValue) == true }

    /// 下一件事。skipping：這一次沒傳成的條紋影片（不擋其他檔案）
    func nextStep(labOn: Bool, skipping: Set<Slot> = []) -> Step {
        if scan == nil { return .create }
        for slot in Slot.allCases where files[slot.rawValue] != nil && ScanFlow.uploads(slot, labOn: labOn) {
            if !sent(slot) && !skipping.contains(slot) && !skips(slot) { return .upload(slot) }
        }
        return metaSent ? .start : .meta
    }

    /// Mac 不認得這一筆了：整張從頭來。檔案都還在手機裡（Mac 收下以前不刪）
    static func scanGone(status: Int, notOurs: Bool, at step: Step) -> Bool {
        !notOurs && (status == 404 || (step == .start && status == 400))     // 開始算時說「還沒有照片」= 檔案在 Mac 上不見了
    }

    /// 這一次沒成功。status 是 HTTP 狀態碼（沒連上是 0）；notOurs = 回答的不是預評的伺服器
    mutating func fail(_ text: String, status: Int, notOurs: Bool, at step: Step) {
        if OutboxRecord.scanGone(status: status, notOurs: notOurs, at: step) {
            scan = nil
            no = nil                                  // 重傳會拿到新的號碼
            metaSent = false
            startAsked = false
            problem = Problem(text: "Mac 上找不到這一筆了，會整張重新傳")
            return
        }
        problem = Problem(text: text)
        if case .upload(let slot) = step, !notOurs, (400..<500).contains(status), status != 408 {
            problem = Problem(text: text.hasPrefix(slot.title) ? text : slot.title + "：" + text, rejected: true, slot: slot.rawValue)
        }
    }

    /// 手機裡的檔案不見了：再試也沒有用，等人決定
    mutating func lost(_ slot: Slot) {
        problem = Problem(text: slot.title + "：手機裡的檔案不見了。" + (slot.isVideo ? "按「不傳這段影片」，或" : "") + "刪掉這張再掃描一次",
                          rejected: true, slot: slot.rawValue)
    }

    /// 問的那一台 Mac 說沒有這一筆：就是收下的那一台 = 刪掉了；位址換過 = 在另一台
    mutating func notFound(at base: String) {
        mac = scan?.base == base ? .gone : .elsewhere
        unread = nil
    }

    /// 同一台 Mac 換了位址：記在舊位址上的那一筆跟著過去。別台的不動
    mutating func follow(_ old: String, to new: String) {
        if scan?.base == old { scan?.base = new }
    }

    /// Mac 收下了
    mutating func accept(at now: Date) {
        mac = .queued
        macStep = ""
        startedAt = now
        problem = nil
        again = nil
        unread = nil
    }

    /// Mac 的回答裡有編號（card.no）就記下來；沒有（收藏查不出來）就留著原來的
    mutating func number(_ answer: [String: Any]) {
        no = (answer["card"] as? [String: Any])?["no"] as? Int ?? no
    }

    /// GET /api/scan/<編號> 的回答
    mutating func read(_ answer: [String: Any]) {
        number(answer)
        problem = nil
        unread = nil
        switch answer["state"] as? String {
        case "queued": mac = .queued
        case "running": mac = .running
        case "done":
            mac = .done
            problem = OutboxRecord.unjudged(answer["result"] as? [String: Any]).map { Problem(text: $0) }
        default:                                      // failed、lost（Mac 上的程式重開過，沒有算完）
            mac = .failed
            problem = Problem(text: answer["error"] as? String ?? "Mac 沒有算完")
        }
        macStep = answer["doing"] as? String ?? answer["step"] as? String ?? ""      // step 前面有編號（給舊版 app 看的），doing 沒有：編號已經寫在上面那一行
    }

    /// 算完了、卻有一面沒判成（例如找不到卡片）：要重拍的原因；都判了是 nil。
    /// 隔著評級盒、找得到卡片的不算：盒子的背面常常判不了，重拍也一樣。
    static func unjudged(_ result: [String: Any]?) -> String? {
        let faces = result?["faces"] as? [String: [String: Any]] ?? [:]
        let inSlab = (result?["slab"] as? [String: Any])?["in_slab"] as? Bool == true
        for (name, title) in [("front", "正面"), ("back", "背面")] {
            guard let face = faces[name], face["ok"] as? Bool == false, !(inSlab && face["located"] as? Bool == true) else { continue }
            return title + "要重拍（" + (face["error"] as? String ?? "沒有判成") + "）"
        }
        return nil
    }

    /// 自己請 Mac 再算一次：沒有算完的（排隊的只記在 Mac 的記憶體裡，程式重開就不見了）只一次；少算檔案的那一次算完也再算一次
    func restartsItself(_ answer: [String: Any]) -> Bool {
        switch answer["state"] as? String {
        case "lost": return !restarted || again == true
        case "done", "failed": return again == true
        default: return false
        }
    }

    /// Mac 收下以後才有東西可以刪：傳過去的刪掉；沒傳的條紋影片留著（搬到「檔案」app）
    func leftovers() -> (delete: [Slot], keep: [Slot]) {
        guard onMac else { return ([], []) }
        let have = Slot.allCases.filter { files[$0.rawValue] != nil }
        let keep = have.filter { $0.isFringe && !sent($0) }
        return (have.filter { !keep.contains($0) }, keep)
    }

    /// 傳了幾成（照檔案大小算）。current：正在傳的那一格和它的進度
    func fraction(sizes: [Slot: Int], current: Slot?, progress: Double) -> Double {
        let total = sizes.values.reduce(0, +)
        guard total > 0 else { return 0 }
        let done = sizes.reduce(0.0) { sum, item in
            sum + Double(item.value) * (sent(item.key) ? 1 : item.key == current ? progress : 0)
        }
        return min(1, done / Double(total))
    }

    // MARK: 給人看的字

    /// 清單裡上面那一行：幾號（Mac 給了以後，每一種狀態都有）、什麼時候拍的
    var title: String {
        (no.map { "No \($0) · " } ?? "") + created.formatted(date: .omitted, time: .shortened) + (card == nil ? " 拍的卡" : " 再掃一次的卡")
    }

    /// 清單裡那一行。uploading：正在傳的話，傳了幾成
    func stateText(uploading: Double?) -> String {
        if let uploading { return "上傳中 \(Int(uploading * 100))%" }
        switch mac {
        case .queued: return "排隊中"
        case .running: return macStep.isEmpty ? "計算中" : "計算中 · " + macStep
        case .done: return problem.map { "沒成功：" + $0.text } ?? "好了"
        case .elsewhere: return "這張傳到另一台 Mac 了，連回那一台就看得到"
        case .gone: return "沒成功：Mac 上找不到這一筆了，可能已經刪掉"
        case .failed: return "沒成功：" + (problem?.text ?? "Mac 沒有算完")
        case nil:
            guard let problem else { return "等上傳" }
            return "沒成功：" + problem.text + (problem.rejected ? "" : "。會自己再試")
        }
    }

    // MARK: 整個寄件匣

    /// 連續幾輪都沒有一張成功 → 停幾秒再試：5、10、20、40，最多 60
    static func retryDelay(rounds: Int) -> Double {
        min(60, 5 * pow(2, Double(max(1, rounds) - 1)))
    }

    /// 現在問 Mac 哪一張：Mac 照收下的順序一張一張算，所以只要問最早收下、還沒算完的那一張。
    /// base：現在的位址（傳到另一台的，位址換回去才問）；passed：剛剛問不到的，先問別張
    static func toAsk(_ cards: [OutboxRecord], at base: String, passed: Set<String> = []) -> OutboxRecord? {
        cards.filter { ($0.computing || $0.unread == true || ($0.mac == .elsewhere && $0.scan?.base == base)) && !passed.contains($0.id) }
            .min { ($0.startedAt ?? .distantPast) < ($1.startedAt ?? .distantPast) }
    }

    static func allDone(_ cards: [OutboxRecord]) -> Bool {
        !cards.isEmpty && cards.allSatisfy(\.finished)
    }

    /// 沒有還在傳、在算的了（剩下的不是好了就是沒成功）：收藏那一頁該重新載入了
    static func settled(_ cards: [OutboxRecord]) -> Bool {
        !cards.isEmpty && !cards.contains { $0.retriesItself || $0.computing || $0.unread == true }
    }

    /// 還有在傳、等著傳的：螢幕不要自動鎖定（鎖了就停下來不傳）
    static func keepsAwake(_ cards: [OutboxRecord]) -> Bool {
        cards.contains(where: \.retriesItself)
    }

    /// 上面那一條的字；沒有卡就是 nil（不顯示）。offline：上一次連不上 Mac
    static func chip(_ cards: [OutboxRecord], uploading: String?, offline: Bool = false) -> String? {
        if cards.isEmpty { return nil }
        if allDone(cards) { return "\(cards.count) 張都算好了" }
        let sending = cards.filter { $0.id == uploading }.count
        let failed = cards.filter(\.failed).count
        let waiting = cards.filter { $0.retriesItself && $0.id != uploading }.count
        let computing = cards.filter(\.computing).count
        let elsewhere = cards.filter { $0.mac == .elsewhere }.count
        let parts = [("等上傳", waiting), ("上傳中", sending), ("計算中", computing), ("沒成功", failed), ("在另一台 Mac", elsewhere)]
            .filter { $0.1 > 0 }.map { "\($0.0) \($0.1)" }
        if parts.isEmpty { return "算好了 \(cards.count)" }              // 結果還沒一張一張看完
        return ((offline && waiting > 0 && sending == 0 ? ["連不上 Mac"] : []) + parts).joined(separator: " · ")
    }

    /// 手機空間不到 1 GB 時，拍下一張以前要說的話；夠或量不到是 nil。waiting：還有會自己傳的
    static func lowDisk(freeBytes: Int64?, waiting: Bool) -> String? {
        guard let freeBytes, freeBytes < 1_000_000_000 else { return nil }
        return waiting ? "手機空間不到 1 GB：先等前面的傳完，再拍下一張。還沒傳的不會刪。"
            : "手機空間不到 1 GB，下一張可能存不下。先刪掉手機裡不要的東西再拍。"
    }
}
