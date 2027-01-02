import SwiftUI
import UIKit

/// 寄件匣：拍好的卡放在手機的 Outbox/<編號>/，app 開著的時候自己一張一張傳給 Mac（舊的先）。規則在 OutboxRecord。
/// 每走一步就把 record.json 寫好才走下一步：關掉 app、當掉、Mac 關著、Wi-Fi 斷掉，再開都從沒傳完的那個檔案接著傳。
@MainActor
final class Outbox: ObservableObject {
    static let askEvery = 3.0                         // 問 Mac 算到哪裡：最多 3 秒一次
    static let doneShown: UInt64 = 8_000_000_000      // 「都算好了」顯示多久

    /// 照放進來的順序，舊的在前
    @Published private(set) var cards: [OutboxRecord] = []
    /// 正在傳的那一張、傳了幾成
    @Published private(set) var uploading: (id: String, fraction: Double)?
    /// 上一次傳的時候連不上 Mac
    @Published private(set) var offline = false
    /// 清單開著的時候，「都算好了」先不收掉
    var listing = false { didSet { if !listing { sayDone() } } }

    private let draft: Draft
    private let finder: MacFinder
    private let folder: URL
    private var front = false
    private var attempting: String?                   // 正在試的那一張（還沒真的送出東西時 uploading 是空的）
    private var unwanted: String?                     // 試到一半時按了「刪掉」的那一張
    private var worker: Task<Void, Never>?
    private var kicked = false
    private var pause: Task<Void, Never>?
    private var asking: Task<Void, Never>?
    private var asked = Date.distantPast
    private var wantsList = false                     // 剛回到 app：先看一次整份紀錄，不用一張一張等
    private var closing: Task<Void, Never>?
    private var creating: [UUID: CheckedContinuation<String, Error>] = [:]      // 等 Mac 說開好了、還沒等超過 20 秒的

    init(draft: Draft, folder: URL? = nil, finder: MacFinder? = nil) {
        self.draft = draft
        self.finder = finder ?? .shared
        let folder = folder ?? FileManager.default.urls(for: .applicationSupportDirectory, in: .userDomainMask)[0]
            .appendingPathComponent("Outbox", isDirectory: true)
        self.folder = folder
        let firstTime = !FileManager.default.fileExists(atPath: folder.path)
        try? FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
        let found = (try? FileManager.default.contentsOfDirectory(at: folder, includingPropertiesForKeys: nil)) ?? []
        cards = found.compactMap(Outbox.load).sorted { $0.created < $1.created }
        // 有寄件匣的這一版第一次打開：上一版拍完還沒傳的那一張自己放進來
        if firstTime, draft.problem == nil,
           ScanFlow.wasComplete(have: Set(draft.files.keys), uploadBegan: draft.memo.current != nil) {
            try? put()
        }
        self.finder.moved = { [weak self] old, new, same in
            if same, old != new { self?.follow(old, to: new) }
            self?.kick()
        }
        if draft.finishing != nil { Task { try? await finish() } }                 // 最後一個檔案拍好、還沒放進來就被關掉的
        for card in cards where card.onMac { Task { await cleanUp(card.id) } }     // 收下以後、刪檔案以前被關掉的
    }

    /// 一張卡的紀錄。讀不出來就照檔案重做一份，不讓那張卡從清單上不見
    private static func load(_ dir: URL) -> OutboxRecord? {
        let file = dir.appendingPathComponent("record.json")
        if let card = try? JSONDecoder().decode(OutboxRecord.self, from: Data(contentsOf: file)) { return card }
        let names = (try? FileManager.default.contentsOfDirectory(atPath: dir.path)) ?? []
        let meta = (try? Data(contentsOf: dir.appendingPathComponent("capture.json"))).flatMap { try? JSONSerialization.jsonObject(with: $0) as? [String: Any] }
        let created = (try? dir.resourceValues(forKeys: [.creationDateKey]).creationDate) ?? Date()
        guard let card = OutboxRecord.rebuilt(id: dir.lastPathComponent, names: names, card: meta?["card"] as? String, created: created) else { return nil }
        try? JSONEncoder().encode(card).write(to: file, options: .atomic)
        return card
    }

    // MARK: 放進來、再試、拿掉

    /// 最後一個檔案拍好了（Draft.finishing）：檢查過馬上放進來。回傳要停下來的原因（空的 = 放進來了）。
    /// 拍攝畫面關掉也照樣做完；做到一半 app 被關掉，下次打開再做。
    @discardableResult
    func finish() async throws -> [String] {
        guard let slot = draft.finishing else { return [] }
        let why = await draft.stops(slot)
        guard draft.finishing == slot else { return [] }        // 檢查的時候已經放進來了
        if why.isEmpty { try put() } else { draft.finishing = nil }
        return why
    }

    /// 草稿整個搬進來（紀錄先寫好才搬），草稿變空的，可以拍下一張。丟錯誤的話草稿原封不動。
    func put() throws {
        cards.append(try draft.putAway(into: folder))
        kick()
    }

    func retry(_ id: String) {
        guard let card = card(id) else { return }
        if card.onMac {
            Task { await restart(id) }
        } else {
            edit(id) { $0.problem = nil }
            kick()
        }
    }

    /// Mac 不收的那段掃光影片不傳了，其他的照傳
    func drop(_ id: String) {
        guard let slot = card(id)?.droppable else { return }
        edit(id) {
            $0.dropped = ($0.dropped ?? []).union([slot.rawValue])
            $0.problem = nil
        }
        kick()
    }

    /// 還沒傳完、人自己按「刪掉」的（清單會先問）。Mac 上沒算過的那一筆也請它刪掉。正在試的那一張等這一次試完：沒傳成就刪掉
    func remove(_ id: String) {
        guard attempting != id else { unwanted = id; return }
        guard let card = card(id) else { return }
        if let scan = card.scan, !card.onMac {
            draft.discard(scan)
            Task { await Outbox.purge(draft) }
        }
        try? FileManager.default.removeItem(at: dir(id))
        cards.removeAll { $0.id == id }
        sayDone()
    }

    /// app 回到前面：沒成功的馬上都再試一次。到背景：傳完手上這個檔案就停。
    func setFront(_ now: Bool) {
        guard now != front else { return }
        front = now
        guard now else { return }
        for card in cards where !card.onMac && card.problem?.rejected == true { edit(card.id) { $0.problem = nil } }
        wantsList = true
        kick()
        sayDone()
    }

    /// 現在就傳（正在等下一次重試的話不等了），也接著問 Mac
    func kick() {
        kicked = true
        pause?.cancel()
        if front && worker == nil { worker = Task { await run() } }
        ask()
    }

    /// 同一台 Mac 換了位址：傳到一半的接著傳、傳完的還找得到
    private func follow(_ old: String, to new: String) {
        draft.follow(old, to: new)
        for card in cards where card.scan?.base == old { edit(card.id) { $0.follow(old, to: new) } }
    }

    // MARK: 上傳

    private func run() async {
        defer { worker = nil }
        Task { await Outbox.purge(draft) }
        var rounds = 0
        while front {
            kicked = false
            var moved = false
            for id in cards.filter(\.retriesItself).map(\.id) {
                guard front else { return }
                unwanted = nil
                if await attempt(id) { moved = true } else if unwanted == id { remove(id) }          // 沒成功就換下一張，不擋後面的
            }
            guard cards.contains(where: \.retriesItself) else { return }
            rounds = moved ? 1 : rounds + 1
            if kicked { continue }
            let nanoseconds = UInt64(OutboxRecord.retryDelay(rounds: rounds) * 1e9)
            let wait = Task<Void, Never> { try? await Task.sleep(nanoseconds: nanoseconds) }
            pause = wait
            await wait.value
        }
    }

    /// 一張卡試一次。true = Mac 收下了
    private func attempt(_ id: String) async -> Bool {
        guard let first = card(id), first.retriesItself else { return false }
        guard var api = ServerAPI(address: Outbox.address) else {
            edit(id) { $0.problem = .init(text: MacFinder.on ? "還沒找到 Mac" : "Mac 的位址格式不對，到設定改") }
            return false
        }
        var sizes: [Slot: Int] = [:]
        let labOn = Lab.fringeOn(.standard)
        for slot in Slot.allCases where ScanFlow.uploads(slot, labOn: labOn) && !first.skips(slot) { sizes[slot] = file(first, slot).flatMap(Draft.bytes) }
        attempting = id
        // 切到背景時多要一點時間把這個檔案傳完（大約 30 秒）
        var background = UIBackgroundTaskIdentifier.invalid
        background = UIApplication.shared.beginBackgroundTask(withName: "upload") {
            UIApplication.shared.endBackgroundTask(background)
            background = .invalid
        }
        defer {
            uploading = nil
            attempting = nil
            if background != .invalid { UIApplication.shared.endBackgroundTask(background) }
        }
        var skipping: Set<Slot> = []
        var again = false                                          // 這一步連不上、已經再試過一次了
        while let card = card(id) {
            // 手機裡的檔案不見了：再試幾次都一樣，停下來等人（條紋影片本來就會略過）
            if let lost = missing(card) {
                edit(id) { $0.lost(lost) }
                return false
            }
            let step = card.nextStep(labOn: labOn, skipping: skipping)
            do {
                switch step {
                case .create:
                    let scan = try await create(api)
                    edit(id) { $0.scan = ServerScan(base: api.base, id: scan) }
                case .upload(let slot):
                    guard front, let scan = card.scan?.id, let url = file(card, slot) else { return false }
                    if let big = Draft.tooBig(url) { throw APIError(message: slot.title + "：" + big, advice: "", status: 413) }
                    try await api.upload(scan: scan, slot: slot.rawValue, file: url) { p in
                        Task { @MainActor in
                            guard self.attempting == id, let now = self.card(id) else { return }
                            let old = self.uploading?.fraction ?? -1, new = now.fraction(sizes: sizes, current: slot, progress: p)
                            if new >= old + 0.01 || (new >= 1 && old < 1) { self.uploading = (id, new) }      // 多 1% 才說：每說一次整個畫面都要重算
                        }
                    }
                    edit(id) { $0.scan?.sent.insert(slot.rawValue) }
                case .meta:
                    guard let scan = card.scan?.id else { return false }
                    do {
                        try await api.postMeta(scan: scan, meta: captureMeta(id))
                    } catch let e as APIError where (400..<500).contains(e.status) && e.status != 404 && e.status != 408 {}   // Mac 不收拍攝紀錄：不擋
                    edit(id) { $0.metaSent = true }
                case .start:
                    guard let scan = card.scan?.id else { return false }
                    var answer: [String: Any] = [:]
                    var early = false                              // 我們還沒請它算，它已經在算了：檔案沒收齊就有人在網頁按了計算
                    if card.startAsked { answer = try await api.status(scan: scan) }
                    if !["queued", "running", "done"].contains(answer["state"] as? String) {
                        edit(id) { $0.startAsked = true }
                        answer = try await api.start(scan: scan)
                        early = answer["state"] as? String == "running" && !card.startAsked
                    }
                    offline = false
                    let saved = edit(id) {
                        $0.accept(at: Date())
                        $0.number(answer)
                        $0.scan?.base = api.base
                        $0.again = early ? true : nil
                    }
                    if saved { await cleanUp(id) }                 // 紀錄寫好了才刪檔案
                    ask()
                    return true
                }
                offline = false
                again = false
                if card.problem != nil { edit(id) { $0.problem = nil } }        // 上一次的原因：這一次過了才拿掉
            } catch {
                let e = error as? APIError ?? APIError(message: "上傳失敗", advice: "")
                if e.status == 0, MacFinder.on, !again {
                    again = true
                    await finder.apply()                               // Mac 可能換了位址：用現在找到的，接著同一步
                    api = ServerAPI(address: Outbox.address) ?? api
                    continue
                }
                offline = e.status == 0
                let notOurs = e.message == ServerAPI.notOursMessage
                if case .upload(let slot) = step, slot.isFringe, !OutboxRecord.scanGone(status: e.status, notOurs: notOurs, at: step) {
                    skipping.insert(slot)                              // 實驗的條紋影片：不管什麼原因沒傳成都略過，不擋其他檔案
                    continue
                }
                let old = card.scan
                edit(id) { $0.fail(e.message, status: e.status, notOurs: notOurs, at: step) }
                if let old, old.base != api.base, self.card(id)?.scan == nil { draft.discard(old) }   // 位址換成另一台 Mac：之前那台開到一半的請它刪掉
                return false
            }
        }
        return false
    }

    /// 開一筆。20 秒沒有回答就當作連不上（等一下再開一筆）；之後才到的那一筆是空的，請 Mac 刪掉
    private func create(_ api: ServerAPI) async throws -> String {
        try await withCheckedThrowingContinuation { waiting in
            let id = UUID()
            creating[id] = waiting
            Task {
                do {
                    let scan = try await api.createScan()
                    if let waiting = creating.removeValue(forKey: id) { return waiting.resume(returning: scan) }
                    draft.discard(ServerScan(base: api.base, id: scan))
                    await Outbox.purge(draft)
                } catch {
                    creating.removeValue(forKey: id)?.resume(throwing: error)
                }
            }
            Task {
                try? await Task.sleep(nanoseconds: 20_000_000_000)
                creating.removeValue(forKey: id)?.resume(throwing: APIError.network(URLError(.timedOut)))
            }
        }
    }

    /// Mac 沒算成的：檔案都在 Mac 上，請它再算一次就好。byItself：不是人按的，連不上就下次再請（那一次機會還在）
    private func restart(_ id: String, byItself: Bool = false) async {
        guard let scan = card(id)?.scan?.id, var base = ServerAPI(address: Outbox.address)?.base else { return }
        do {
            let answer = try await finder.ask { api in
                base = api.base
                return try await api.start(scan: scan)
            }
            edit(id) {
                if byItself && $0.again != true { $0.restarted = true }
                $0.accept(at: Date())
                $0.number(answer)
                $0.scan?.base = base
            }
            ask()
        } catch let e as APIError where e.status == 404 && e.message != ServerAPI.notOursMessage {
            edit(id) { $0.notFound(at: base) }
        } catch {
            let e = error as? APIError
            if !byItself {
                edit(id) { $0.problem = .init(text: e?.message ?? "連線失敗") }
            } else if e?.status != 0 {                             // Mac 有回答、但不肯：不一直請
                edit(id) {
                    $0.restarted = true
                    $0.again = nil
                }
            }
        }
    }

    /// Mac 收下以後：留一張小圖給清單用，沒傳的條紋影片搬到「檔案」app，其他的刪掉
    private func cleanUp(_ id: String) async {
        guard let card = card(id) else { return }
        let small = dir(id).appendingPathComponent("thumb.jpg")
        if !FileManager.default.fileExists(atPath: small.path), let photo = photo(card) {
            await Task.detached {
                if let data = DonePage.thumb(photo)?.jpegData(compressionQuality: 0.8) { try? data.write(to: small, options: .atomic) }
            }.value
        }
        let left = card.leftovers()
        for slot in left.keep {
            if let url = file(card, slot) { Draft.keepForLab(slot, file: url, meta: Draft.metaFile(slot, in: dir(id)), card: card.card, scan: card.scan?.id) }
        }
        for slot in left.delete {
            if let url = file(card, slot) { try? FileManager.default.removeItem(at: url) }
            try? FileManager.default.removeItem(at: Draft.metaFile(slot, in: dir(id)))
        }
    }

    /// 請 Mac 刪掉不要了的那幾筆。連不上就下次再說；Mac 上已經沒有了就忘掉。
    static func purge(_ draft: Draft) async {
        for scan in draft.memo.discard {
            guard let api = ServerAPI(address: scan.base) else { draft.forget(scan); continue }
            do {
                try await api.delete(scan: scan.id)
                draft.forget(scan)
            } catch let e as APIError where e.status == 404 {
                draft.forget(scan)
            } catch {}
        }
    }

    // MARK: 問 Mac 算到哪裡

    /// 有在 Mac 上排隊或在算的、而且 app 在前面，才問；整個 app 最多 3 秒一次
    private func ask() {
        guard front, asking == nil else { return }
        asking = Task {
            defer { asking = nil }
            var passed: Set<String> = []
            while front, let now = ServerAPI(address: Outbox.address), OutboxRecord.toAsk(cards, at: now.base) != nil {
                await pace()
                guard front, let api = ServerAPI(address: Outbox.address) else { continue }     // 等的時候可能換了位址
                if wantsList, cards.filter(\.computing).count > 1 {
                    await readList(api)
                    continue
                }
                if OutboxRecord.toAsk(cards, at: api.base, passed: passed) == nil { passed = [] }
                guard let card = OutboxRecord.toAsk(cards, at: api.base, passed: passed), let scan = card.scan?.id else { continue }
                do {
                    let answer = try await api.status(scan: scan)
                    if card.restartsItself(answer) {
                        await pace()
                        await restart(card.id, byItself: true)
                    } else {
                        edit(card.id) {
                            $0.read(answer)
                            $0.scan?.base = api.base
                        }
                    }
                    if !passed.isEmpty { passed.insert(card.id) }          // 有問不到的：輪流問，不要一直等同一張
                } catch let e as APIError where e.status == 404 && e.message != ServerAPI.notOursMessage {
                    edit(card.id) { $0.notFound(at: api.base) }
                } catch {
                    passed.insert(card.id)                                 // 問不到這一張：下一次先問別張
                }
            }
            sayDone()
        }
    }

    /// 離上一次問 Mac 滿 3 秒才往下走
    private func pace() async {
        let wait = min(Outbox.askEvery, Outbox.askEvery - Date().timeIntervalSince(asked))
        if wait > 0 { try? await Task.sleep(nanoseconds: UInt64(wait * 1e9)) }
        asked = Date()
    }

    /// 離開的時候 Mac 可能算完好幾張：一次看整份紀錄，算完的先寫「好了」，每一面有沒有判成再照 3 秒一張看
    private func readList(_ api: ServerAPI) async {
        do {
            let done = try await api.finished()
            wantsList = false
            for card in cards where card.computing && card.again != true && done.contains(card.scan?.id ?? "") {
                edit(card.id) {
                    $0.mac = .done
                    $0.unread = true
                }
            }
        } catch {
            if (error as? APIError)?.status != 0 { wantsList = false }     // 連不上：下一次再看
        }
    }

    /// 全部好了：說一次，過幾秒收掉（清單開著就等關掉再收）。之後在網頁的收藏和紀錄裡看
    private func sayDone() {
        guard front, closing == nil, OutboxRecord.allDone(cards) else { return }
        closing = Task {
            defer { closing = nil }
            try? await Task.sleep(nanoseconds: Outbox.doneShown)
            guard front, !listing, OutboxRecord.allDone(cards) else { return }
            for card in cards { try? FileManager.default.removeItem(at: dir(card.id)) }
            cards = []
        }
    }

    // MARK: 檔案

    /// 現在用的位址：自己找到的，或人填的（MacFinder）。空的 = 還沒有
    static var address: String { UserDefaults.standard.string(forKey: ServerAPI.addressKey) ?? "" }

    /// 清單的小圖：還沒刪的照片，或刪以前留的那一張
    func picture(_ card: OutboxRecord) -> URL? {
        let small = dir(card.id).appendingPathComponent("thumb.jpg")
        return FileManager.default.fileExists(atPath: small.path) ? small : photo(card)
    }

    private func photo(_ card: OutboxRecord) -> URL? { file(card, .front) ?? file(card, .back) }

    private func card(_ id: String) -> OutboxRecord? { cards.first { $0.id == id } }
    private func dir(_ id: String) -> URL { folder.appendingPathComponent(id, isDirectory: true) }

    private func file(_ card: OutboxRecord, _ slot: Slot) -> URL? {
        card.files[slot.rawValue].map { dir(card.id).appendingPathComponent($0) }
    }

    /// 還沒傳、手機裡卻找不到檔案的那一格
    private func missing(_ card: OutboxRecord) -> Slot? {
        Slot.allCases.first { slot in
            guard !slot.isFringe, !card.skips(slot), card.scan?.sent.contains(slot.rawValue) != true, let url = file(card, slot) else { return false }
            return !FileManager.default.fileExists(atPath: url.path)
        }
    }

    private func captureMeta(_ id: String) -> [String: Any] {
        let data = try? Data(contentsOf: dir(id).appendingPathComponent("capture.json"))
        return data.flatMap { try? JSONSerialization.jsonObject(with: $0) as? [String: Any] } ?? [:]
    }

    /// 改一張卡的紀錄，馬上寫進磁碟。false = 沒寫成（磁碟滿了）
    @discardableResult
    private func edit(_ id: String, _ change: (inout OutboxRecord) -> Void) -> Bool {
        guard let i = cards.firstIndex(where: { $0.id == id }) else { return false }
        change(&cards[i])
        return (try? JSONEncoder().encode(cards[i]).write(to: dir(id).appendingPathComponent("record.json"), options: .atomic)) != nil
    }
}
