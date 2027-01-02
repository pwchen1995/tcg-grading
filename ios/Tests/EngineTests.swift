import Combine
import Foundation

// 真的 Outbox 對著測試程式裡的假 Mac（FakeMac）跑：上傳的順序、接著傳、再試、刪檔案、問狀態。時間都是真的。

@MainActor func asyncTest(_ name: String, _ body: () async -> Void) async {
    current = name
    let before = failures
    await body()
    print(failures == before ? "PASS  \(name)" : "FAIL  \(name)")
}

@MainActor final class Bench {
    let mac = FakeMac()
    let root = FileManager.default.temporaryDirectory.appendingPathComponent("engine-" + UUID().uuidString)
    let draft: Draft
    var box: Outbox

    init(finder: MacFinder? = nil) {
        try! FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        draft = Draft(folder: root.appendingPathComponent("Draft"))
        box = Outbox(draft: draft, folder: root.appendingPathComponent("Outbox"), finder: finder)
        Bench.point(mac)
    }
    /// 只在這個程式裡，不寫進模擬器。「自己找 Mac」關著：填的位址照舊用（FinderTests 測開著的）
    static func point(_ mac: FakeMac) { UserDefaults.standard.register(defaults: [ServerAPI.addressKey: mac.base, MacFinder.autoKey: false]) }

    func shoot(_ slots: [Slot] = Slot.steps) {
        for s in slots {
            let tmp = root.appendingPathComponent(UUID().uuidString + (s.isVideo ? ".mov" : ".jpg"))
            try! Data(("x" + s.rawValue).utf8).write(to: tmp)
            try! draft.put(s, from: tmp)
        }
    }
    func add(_ slots: [Slot] = Slot.steps) { shoot(slots); try! box.put() }
    /// app 被關掉再打開
    func reopen() {
        box.setFront(false)
        box = Outbox(draft: draft, folder: root.appendingPathComponent("Outbox"))
    }
    func files(_ i: Int = 0) -> [String] {
        let dir = root.appendingPathComponent("Outbox/" + box.cards[i].id)
        return ((try? FileManager.default.contentsOfDirectory(atPath: dir.path)) ?? []).filter { $0.hasSuffix(".mov") || $0.hasSuffix(".jpg") }.sorted()
    }
    func until(_ seconds: Double = 15, _ ok: () -> Bool) async -> Bool {
        let end = Date().addingTimeInterval(seconds)
        while !ok() {
            if Date() > end { return false }
            try? await Task.sleep(nanoseconds: 20_000_000)
        }
        return true
    }
    func close() {
        box.setFront(false)
        try? FileManager.default.removeItem(at: root)
    }
}

private func nap(_ s: Double) async { try? await Task.sleep(nanoseconds: UInt64(s * 1e9)) }
private let whole = ["POST scan", "POST scan/file/front", "POST scan/file/front_sweep", "POST scan/file/back", "POST scan/file/back_sweep", "POST scan/file/meta", "POST scan/start"]

@MainActor func engineTests() async {
    await asyncTest("上傳：兩張照順序一張一張傳，開始算以後才刪手機的檔案") {
        let b = Bench(); defer { b.close() }
        var before: [String] = []
        let dir = b.root
        b.mac.fault { _, path in                            // 收到「開始算」的那一刻，手機的檔案要都還在
            if path.hasSuffix("/start"), before.isEmpty {
                let e = FileManager.default.enumerator(atPath: dir.appendingPathComponent("Outbox").path)
                before = (e?.allObjects as? [String] ?? []).filter { $0.hasSuffix(".mov") || $0.hasSuffix(".jpg") }
            }
            return nil
        }
        b.add(); b.add()
        b.box.setFront(true)
        expect(await b.until { b.box.cards.allSatisfy(\.onMac) }, "\(b.mac.short)")
        expect(b.mac.short.filter { $0.hasPrefix("POST") } == whole + whole, "\(b.mac.short)")
        expect(before.count == 8, "\(before.count)")
        expect(await b.until { b.files(0).isEmpty && b.files(1).isEmpty })
        expect(b.box.cards.map(\.mac) == [.queued, .queued], "\(b.box.cards.map(\.mac))")
    }
    await asyncTest("上傳到一半關掉 app：再開從沒傳完的那個檔案接著傳，同一筆，傳過的不重傳") {
        let b = Bench(); defer { b.close() }
        b.mac.fault { _, path in path.hasSuffix("/back") ? .drop : nil }
        b.add()
        b.box.setFront(true)
        expect(await b.until { b.box.cards[0].problem != nil })
        b.reopen()
        b.mac.fault(nil)
        let n = b.mac.short.count
        b.box.setFront(true)
        expect(await b.until { b.box.cards[0].onMac })
        expect(Array(b.mac.short[n...]).filter { $0.hasPrefix("POST") } == Array(whole[3...]), "\(b.mac.short[n...])")
    }
    await asyncTest("開始算的回答斷在路上：先問 Mac，已經收下就不再請它算一次") {
        let b = Bench(); defer { b.close() }
        var dropped = false
        b.mac.fault { _, path in
            guard path.hasSuffix("/start"), !dropped else { return nil }
            dropped = true
            b.mac.set("s1", ["state": "queued"])
            return .drop
        }
        b.add()
        b.box.setFront(true)
        expect(await b.until { b.box.cards[0].problem != nil })
        expect(b.files().count == 4)
        b.box.retry(b.box.cards[0].id)
        expect(await b.until { b.box.cards[0].onMac })
        expect(b.mac.count("POST scan/start") == 1, "\(b.mac.short)")
    }
    await asyncTest("Mac 忘了這一筆（404）：開新的一筆整張重傳；沒連上時隔 5 秒自己再試") {
        let b = Bench(); defer { b.close() }
        var hit = false
        b.mac.fault { _, path in
            guard path.hasSuffix("/back"), !hit else { return nil }
            hit = true
            b.mac.forget()
            return nil
        }
        b.add()
        let t = Date()
        b.box.setFront(true)
        expect(await b.until(9) { b.box.cards[0].onMac })
        expect(Date().timeIntervalSince(t) > 4.5, "\(Date().timeIntervalSince(t))")
        expect(b.mac.count("POST scan") == 2 && b.mac.files("s1").count == 5, "\(b.mac.short)")
    }
    await asyncTest("Mac 不收的影片：不擋後面那一張、不自己重傳；按「不傳這段影片」其他的照傳") {
        let b = Bench(); defer { b.close() }
        b.mac.fault { _, path in path == "/api/scan/s1/file/back_sweep" ? .json(400, ["error": "不認得這種檔案"]) : nil }
        b.add(); b.add()
        b.box.setFront(true)
        expect(await b.until(3) { b.box.cards[1].onMac })
        expect(b.box.cards[0].failed && b.box.cards[0].droppable == .backSweep, "\(b.box.cards[0])")
        expect(b.files(0).count == 4)
        await nap(5.5)
        expect(b.mac.requests.filter { $0.path == "/api/scan/s1/file/back_sweep" }.count == 1)
        b.box.setFront(false)
        b.box.setFront(true)                                // 回到 app：再試一次，還是不收
        expect(await b.until { b.mac.requests.filter { $0.path == "/api/scan/s1/file/back_sweep" }.count == 2 && b.box.cards[0].failed })
        b.box.drop(b.box.cards[0].id)
        expect(await b.until { b.box.cards[0].onMac })
        expect(b.mac.files("s1") == ["front", "front_sweep", "back", "meta"], "\(b.mac.files("s1"))")
    }
    await asyncTest("連不上 Mac：不說上傳中，說連不上；按再試一次馬上試") {
        let b = Bench(); defer { b.close() }
        b.mac.fault { _, _ in .drop }
        b.add()
        b.box.setFront(true)
        expect(await b.until { b.box.offline && b.box.cards[0].problem != nil })
        expect(b.box.uploading == nil)
        await nap(12)
        expect(b.mac.count("POST scan") == 2, "隔 5 秒、再隔 10 秒：\(b.mac.count("POST scan"))")
        b.mac.fault(nil)
        let t = Date()
        b.box.retry(b.box.cards[0].id)
        expect(await b.until { b.box.cards[0].onMac })
        expect(Date().timeIntervalSince(t) < 2 && !b.box.offline)
    }
    await asyncTest("app 到背景：傳完手上這個檔案就停，回來接著傳；背景裡也不問 Mac") {
        let b = Bench(); defer { b.close() }
        b.mac.fault { _, path in
            if path.hasSuffix("/front_sweep") { Thread.sleep(forTimeInterval: 0.6) }
            return nil
        }
        b.add()
        b.box.setFront(true)
        expect(await b.until { b.mac.count("POST scan/file/front_sweep") == 1 })
        b.box.setFront(false)
        await nap(1.5)
        expect(b.box.cards[0].scan?.sent == ["front", "front_sweep"] && b.mac.count("POST scan/file/back") == 0, "\(b.mac.short)")
        b.box.setFront(true)
        expect(await b.until { b.box.cards[0].onMac && b.mac.count("GET scan") > 0 })
        b.box.setFront(false)
        let n = b.mac.requests.count
        await nap(3.6)
        expect(b.mac.requests.count == n)
        expect(b.mac.count("POST scan") == 1)
    }
    await asyncTest("問 Mac：兩次之間至少 3 秒；全部算好約 8 秒後收掉") {
        let b = Bench(); defer { b.close() }
        b.add()
        b.box.setFront(true)
        expect(await b.until(10) { b.mac.count("GET scan") >= 3 })
        let times = b.mac.requests.filter { $0.method == "GET" }.map(\.time)
        for (a, z) in zip(times, times.dropFirst()) { expect(z.timeIntervalSince(a) > 2.9, "\(z.timeIntervalSince(a))") }
        b.mac.set("s1", ["state": "done", "result": ["faces": ["front": ["ok": true]]]])
        expect(await b.until { b.box.cards[0].mac == .done })
        await nap(5)
        expect(b.box.cards.count == 1)
        expect(await b.until { b.box.cards.isEmpty })
        expect(((try? FileManager.default.contentsOfDirectory(atPath: b.root.appendingPathComponent("Outbox").path)) ?? ["?"]).isEmpty)
    }
    await asyncTest("說「都算好了」的那幾秒裡又放進一張：不會跟著收掉") {
        let b = Bench(); defer { b.close() }
        b.mac.set("s1", ["state": "done", "result": [:]])
        b.add()
        b.box.setFront(true)
        expect(await b.until { OutboxRecord.allDone(b.box.cards) })
        b.mac.fault { _, _ in .drop }
        b.add()
        await nap(9)
        expect(b.box.cards.count == 2 && b.files(1).count == 4, "\(b.box.cards.count)")
    }
    await asyncTest("Mac 上的程式重開過：請它再算時連不上，下一次再請；真的請到了就只有一次") {
        let b = Bench(); defer { b.close() }
        b.add()
        b.box.setFront(true)
        expect(await b.until { b.box.cards[0].onMac })
        var starts = 0
        let n = b.mac.requests.count
        b.mac.set("s1", ["state": "lost", "error": "沒有算完"])
        b.mac.fault { _, path in
            guard path.hasSuffix("/start") else { return nil }
            starts += 1
            return starts == 1 ? .drop : nil
        }
        expect(await b.until(16) { starts == 1 })
        await nap(0.5)
        expect(b.box.cards[0].problem == nil)               // 自己請的沒連上：不用嚇人，下一次再請
        expect(await b.until(16) { b.box.cards[0].restarted })
        let times = b.mac.requests[n...].map(\.time)
        for (a, z) in zip(times, times.dropFirst()) { expect(z.timeIntervalSince(a) > 2.9, "\(z.timeIntervalSince(a))") }
        expect(starts == 2 && b.box.cards[0].mac == .queued, "\(starts) \(b.box.cards[0])")
        b.mac.set("s1", ["state": "lost", "error": "沒有算完"])
        expect(await b.until(8) { b.box.cards[0].mac == .failed })
        expect(starts == 2)
    }
    await asyncTest("回到 app：先看一次整份紀錄，算完的一次都寫好了；每一張的結果照 3 秒一張看完才說都算好了") {
        let b = Bench(); defer { b.close() }
        b.add(); b.add(); b.add()
        b.box.setFront(true)
        expect(await b.until { b.box.cards.allSatisfy(\.onMac) })
        b.box.setFront(false)
        await nap(3.2)
        for id in ["s1", "s2"] { b.mac.set(id, ["state": "done", "result": ["faces": ["front": ["ok": true]]]]) }
        b.mac.set("s3", ["state": "done", "result": ["faces": ["back": ["ok": false, "located": false, "error": "找不到卡片"]]]])
        let n = b.mac.requests.count
        b.box.setFront(true)
        expect(await b.until(3.5) { b.box.cards.allSatisfy { $0.mac == .done } }, "\(b.mac.short)")
        expect(!OutboxRecord.allDone(b.box.cards))
        expect(await b.until(12) { b.box.cards.allSatisfy { $0.unread != true } })
        expect(b.box.cards.map(\.failed) == [false, false, true])
        expect(Array(b.mac.short[n...]) == ["GET history", "GET scan", "GET scan", "GET scan"], "\(b.mac.short[n...])")
    }
    await asyncTest("一張問不到（不是 404）：下一次先問別張") {
        let b = Bench(); defer { b.close() }
        b.mac.fault { method, path in method == "GET" && path == "/api/scan/s1" ? .json(500, ["error": "x"]) : path == "/api/history" ? .json(500, [:]) : nil }
        b.add(); b.add()
        b.box.setFront(true)
        expect(await b.until { b.box.cards.allSatisfy(\.onMac) })
        b.mac.set("s2", ["state": "running", "step": "找傷痕"])
        expect(await b.until(14) { b.box.cards[1].mac == .running }, "\(b.mac.short)")
    }
    await asyncTest("換到另一台 Mac：不說刪掉了；位址換回去接著看") {
        let b = Bench(); defer { b.close() }
        b.add()
        b.box.setFront(true)
        expect(await b.until { b.box.cards[0].onMac })
        let other = FakeMac()
        Bench.point(other)
        expect(await b.until { b.box.cards[0].mac == .elsewhere }, "\(b.box.cards[0])")
        await nap(3.2)
        Bench.point(b.mac)
        b.mac.set("s1", ["state": "running"])
        b.box.kick()
        expect(await b.until { b.box.cards[0].mac == .running }, "\(b.box.cards[0])")
        b.mac.forget()
        expect(await b.until { b.box.cards[0].mac == .gone })
    }
    await asyncTest("檔案沒收齊就有人在網頁按了計算：那一次算完，再請 Mac 算一次") {
        let b = Bench(); defer { b.close() }
        var early = true
        b.mac.fault { _, path in
            guard path.hasSuffix("/start"), early else { return nil }
            early = false
            b.mac.set("s1", ["state": "running"])
            return .json(200, ["state": "running"])
        }
        b.add()
        b.box.setFront(true)
        expect(await b.until { b.box.cards[0].again == true })
        b.mac.set("s1", ["state": "done", "result": [:]])
        expect(await b.until(9) { b.mac.count("POST scan/start") == 2 }, "\(b.mac.short)")
        expect(await b.until { b.box.cards[0].again == nil })
        expect(await b.until(6) { b.box.cards[0].mac == .done })
        expect(b.mac.count("POST scan/start") == 2)
    }
    await asyncTest("Mac 收下了、還沒刪檔案就被關掉：下次打開刪掉，不重傳") {
        let b = Bench(); defer { b.close() }
        b.add()
        b.box.setFront(true)
        expect(await b.until { b.box.cards[0].onMac })
        b.box.setFront(false)
        let left = b.root.appendingPathComponent("Outbox/" + b.box.cards[0].id + "/back.jpg")
        try! Data("x".utf8).write(to: left)
        b.reopen()
        expect(await b.until { !FileManager.default.fileExists(atPath: left.path) })
    }
    await asyncTest("實驗室開著、Mac 不收條紋影片：略過它、其他的照傳，影片搬到「條紋影片」留著") {
        let b = Bench()
        UserDefaults.standard.register(defaults: [Lab.fringeKey: true])
        let kept = FileManager.default.urls(for: .documentDirectory, in: .userDomainMask)[0].appendingPathComponent(Draft.labFolderName)
        func mine() -> [String] { ((try? FileManager.default.contentsOfDirectory(atPath: kept.path)) ?? []).filter { $0.contains("-s1-front_fringe") } }
        defer {
            UserDefaults.standard.register(defaults: [Lab.fringeKey: false])
            for f in mine() { try? FileManager.default.removeItem(at: kept.appendingPathComponent(f)) }
            b.close()
        }
        b.mac.fault { _, path in path.hasSuffix("front_fringe") ? .json(400, ["error": "沒有這一格"]) : nil }
        b.add([.front, .frontFringe])
        b.box.setFront(true)
        expect(await b.until { b.box.cards[0].onMac && b.files().isEmpty }, "\(b.box.cards[0])")
        expect(mine().contains { $0.hasSuffix(".mov") }, "\(mine())")
    }
    await asyncTest("手機裡的檔案不見了：說清楚、不一直試、螢幕可以鎖；影片可以不傳，其他的照傳") {
        let b = Bench(); defer { b.close() }
        @MainActor func delete(_ i: Int, _ name: String) { try! FileManager.default.removeItem(at: b.root.appendingPathComponent("Outbox/" + b.box.cards[i].id + "/" + name)) }
        b.add(); b.add(); b.add()
        delete(0, "back.jpg")
        delete(1, "back_sweep.mov")
        b.box.setFront(true)
        expect(await b.until(4) { b.box.cards[2].onMac }, "\(b.mac.short)")
        await nap(0.3)
        expect(b.box.cards[0].stateText(uploading: nil).contains("背面照片：手機裡的檔案不見了"), b.box.cards[0].stateText(uploading: nil))
        expect(b.box.cards[0].failed && b.box.cards[1].failed && !OutboxRecord.keepsAwake(b.box.cards) && !b.box.offline)
        expect(b.mac.count("POST scan") == 1, "Mac 上不要留下空的那一筆：\(b.mac.short)")
        await nap(5.5)
        expect(b.mac.count("POST scan") == 1)
        expect(b.box.cards[0].droppable == nil && b.box.cards[1].droppable == .backSweep)
        b.box.drop(b.box.cards[1].id)
        expect(await b.until { b.box.cards[1].onMac })
        expect(b.mac.files("s2") == ["front", "front_sweep", "back", "meta"], "\(b.mac.files("s2"))")
    }
    await asyncTest("上傳的進度：多 1% 才更新一次畫面，最後到 100%") {
        let b = Bench(); defer { b.close() }
        b.shoot([.front])
        let big = b.root.appendingPathComponent("big.mov")
        FileManager.default.createFile(atPath: big.path, contents: nil)
        let h = try! FileHandle(forWritingTo: big)
        try! h.truncate(atOffset: 100 * 1_048_576)          // 空洞檔：不佔磁碟
        try! h.close()
        try! b.draft.put(.frontSweep, from: big)
        try! b.box.put()
        var seen: [Double] = []
        let watch = b.box.$uploading.sink { if let p = $0?.fraction { seen.append(p) } }
        defer { watch.cancel() }
        b.mac.pace = 10_000                                 // 慢慢收：太快的話 iOS 自己就會把進度併在一起
        b.box.setFront(true)
        expect(await b.until(60) { b.box.cards[0].onMac })
        expect(seen.count > 20 && seen.count <= 102, "\(seen.count) 次")
        for (a, z) in zip(seen, seen.dropFirst()) where z < 1 { expect(z - a >= 0.01, "\(a) → \(z)") }
        expect(seen.last == 1, "\(seen.last ?? -1)")
    }
    await asyncTest("開一筆的回答等超過 20 秒：再開一筆照傳；晚到的那一筆是空的，請 Mac 刪掉") {
        let b = Bench(); defer { b.close() }
        var slow = true
        b.mac.fault { _, path in
            if path == "/api/scan", slow { slow = false; Thread.sleep(forTimeInterval: 32) }
            return nil
        }
        b.add()
        let t = Date()
        b.box.setFront(true)
        expect(await b.until(30) { b.box.offline }, "20 秒就說連不上，不等晚到的")
        expect(Date().timeIntervalSince(t) < 23, "\(Date().timeIntervalSince(t))")
        expect(await b.until(20) { b.box.cards[0].onMac }, "\(b.mac.short)")
        let kept = b.box.cards[0].scan!.id
        expect(await b.until(15) { b.mac.requests.contains { $0.path.hasSuffix("/delete") } }, "\(b.mac.short)")
        expect(b.mac.count("POST scan") == 2 && b.mac.count("POST scan/start") == 1, "\(b.mac.short)")
        expect(b.mac.requests.filter { $0.path.hasSuffix("/delete") }.allSatisfy { !$0.path.contains("/" + kept + "/") }, "\(b.mac.requests.map(\.path))")
        expect(await b.until(3) { b.draft.memo.discard.isEmpty })
    }
    await asyncTest("正在傳的那一張刪不掉") {
        let b = Bench(); defer { b.close() }
        b.mac.fault { _, path in
            if path.hasSuffix("/scan") { Thread.sleep(forTimeInterval: 0.5) }
            return nil
        }
        b.add()
        b.box.setFront(true)
        expect(await b.until { b.mac.count("POST scan") == 1 })
        expect(b.box.uploading == nil)                      // 還沒真的送檔案
        b.box.remove(b.box.cards[0].id)
        expect(b.box.cards.count == 1)
        expect(await b.until { b.box.cards[0].onMac })
    }
    await asyncTest("正在試的那一張按了刪掉：這一次沒傳成就刪掉，不再試") {
        let b = Bench(); defer { b.close() }
        b.mac.fault { _, path in
            guard path.hasSuffix("/scan") else { return nil }
            Thread.sleep(forTimeInterval: 0.5)
            return .drop
        }
        b.add()
        b.box.setFront(true)
        expect(await b.until { b.mac.count("POST scan") >= 1 })
        b.box.remove(b.box.cards[0].id)
        expect(await b.until(4) { b.box.cards.isEmpty })
    }
    await asyncTest("編號（第 30 輪）：Mac 收下的回答裡就有，關掉 app 再開還在；再試一次的回答也讀") {
        let b = Bench(); defer { b.close() }
        b.mac.set("s1", ["state": "queued", "card": ["id": "c1", "no": 66]])
        b.add([.front])
        b.mac.fault { method, _ in method == "GET" ? .drop : nil }     // 只有「開始算」的回答到得了
        b.box.setFront(true)
        expect(await b.until { b.box.cards[0].onMac })
        expect(b.box.cards[0].no == 66, "\(b.box.cards[0])")
        b.reopen()
        expect(b.box.cards[0].no == 66 && b.box.cards[0].title.hasPrefix("No 66 · "), b.box.cards[0].title)
        b.mac.set("s1", ["state": "queued", "card": ["id": "c2", "no": 67]])
        b.box.retry(b.box.cards[0].id)
        expect(await b.until { b.box.cards[0].no == 67 }, "\(b.box.cards[0])")
    }
    await asyncTest("最後一個檔案拍好就離開或被關掉：下次打開自己放進寄件匣；檢查沒過的留在草稿") {
        let b = Bench(); defer { b.close() }
        b.shoot()
        b.draft.finishing = .backSweep                      // 拍攝畫面記下「最後一個拍好了」，還沒檢查完就被關掉
        let again = Draft(folder: b.root.appendingPathComponent("Draft"))
        expect(again.finishing == .backSweep)
        let box = Outbox(draft: again, folder: b.root.appendingPathComponent("Outbox"))
        expect(await b.until { box.cards.count == 1 && again.files.isEmpty && again.finishing == nil })
        // 檔案太大（Mac 不收）：不放，留在草稿等人決定
        b.shoot([.front])
        let big = b.root.appendingPathComponent("big.mov")
        FileManager.default.createFile(atPath: big.path, contents: nil)
        let h = try! FileHandle(forWritingTo: big)
        try! h.truncate(atOffset: UInt64(Draft.maxVideoBytes) + 1)     // 空洞檔：不佔磁碟
        try! h.close()
        let third = Draft(folder: b.root.appendingPathComponent("Draft"))
        try! third.put(.frontSweep, from: big)
        let next = Outbox(draft: third, folder: b.root.appendingPathComponent("Outbox2"))
        third.finishing = .frontSweep
        let why = (try? await next.finish()) ?? []
        expect(why.count == 1 && why[0].contains("檔案太大"), "\(why)")
        expect(third.files.count == 2 && third.finishing == nil)
    }
}
