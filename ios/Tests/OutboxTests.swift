import Foundation

// 寄件匣（背景上傳）的規則：一張卡走到哪一步、沒成功怎麼辦、什麼時候可以刪檔案、上面那一條寫什麼。

private func card(_ id: String = "a", _ slots: [Slot] = Slot.steps, card: String? = nil, minute: Double = 0) -> OutboxRecord {
    OutboxRecord(id: id, created: Date(timeIntervalSince1970: minute * 60), card: card,
                 files: Dictionary(uniqueKeysWithValues: slots.map { ($0.rawValue, $0.rawValue + ".mov") }))
}
private func onMac(_ id: String, _ state: OutboxRecord.MacState, at: Double = 0) -> OutboxRecord {
    var c = card(id)
    c.scan = ServerScan(base: "http://127.0.0.1:9", id: "s-" + id)
    c.accept(at: Date(timeIntervalSince1970: at))
    c.mac = state
    return c
}

private let here = "http://127.0.0.1:9"

func outboxTests() {
    test("寄件匣：一張卡的順序是開一筆、四個檔案、拍攝紀錄、開始算") {
        var c = card()
        var walked: [OutboxRecord.Step] = []
        for _ in 0..<7 {
            let step = c.nextStep(labOn: false)
            walked.append(step)
            switch step {
            case .create: c.scan = ServerScan(base: "http://127.0.0.1:9", id: "s1")
            case .upload(let s): c.scan?.sent.insert(s.rawValue)
            case .meta: c.metaSent = true
            case .start: break
            }
        }
        expect(walked == [.create, .upload(.front), .upload(.frontSweep), .upload(.back), .upload(.backSweep), .meta, .start], "\(walked)")
    }
    test("寄件匣：關掉 app 再開，從沒傳完的那個檔案接著傳，卡片編號還在") {
        var c = card(card: "c002")
        c.scan = ServerScan(base: "http://127.0.0.1:9", id: "s1", sent: ["front", "front_sweep"])
        let back = try! JSONDecoder().decode(OutboxRecord.self, from: try! JSONEncoder().encode(c))
        expect(back == c)
        expect(back.nextStep(labOn: false) == .upload(.back))
        expect(back.card == "c002")
    }
    test("寄件匣：條紋影片開關開著才傳；這次沒傳成就略過，不擋其他的") {
        var c = card("a", [.front, .frontFringe])
        c.scan = ServerScan(base: "b", id: "s", sent: ["front"])
        expect(c.nextStep(labOn: false) == .meta)
        expect(c.nextStep(labOn: true) == .upload(.frontFringe))
        expect(c.nextStep(labOn: true, skipping: [.frontFringe]) == .meta)
    }
    test("Mac 不認得這一筆了（404）：整張從頭來、開新的一筆，不是一直失敗") {
        var c = card()
        c.scan = ServerScan(base: "b", id: "s", sent: ["front"])
        c.metaSent = true
        c.startAsked = true
        c.fail("沒有這筆掃描", status: 404, notOurs: false, at: .upload(.back))
        expect(c.scan == nil && !c.metaSent && !c.startAsked)
        expect(c.nextStep(labOn: false) == .create)
        expect(c.retriesItself)
        c.accept(at: Date())
        expect(c.problem == nil)                             // 上一次沒成功的原因不能留著：算好了會被當成沒成功
        // 開始算時 Mac 說還沒有照片：檔案在 Mac 上不見了，一樣從頭來
        var d = card()
        d.scan = ServerScan(base: "b", id: "s", sent: Set(Slot.steps.map(\.rawValue)))
        d.fail("還沒有照片", status: 400, notOurs: false, at: .start)
        expect(d.scan == nil && d.retriesItself)
    }
    test("位址填到別的伺服器（也回 404）：進度留著，不重來") {
        var c = card()
        c.scan = ServerScan(base: "b", id: "s", sent: ["front"])
        c.fail("不是", status: 404, notOurs: true, at: .upload(.back))
        expect(c.scan?.sent == ["front"] && c.retriesItself)
    }
    test("連不上、逾時、Mac 出錯：自己再試；Mac 明確不收的檔案：停下來等人") {
        for status in [0, 408, 500, 503] {
            var c = card()
            c.scan = ServerScan(base: "b", id: "s")
            c.fail("x", status: status, notOurs: false, at: .upload(.front))
            expect(c.retriesItself && !c.failed && c.scan != nil, "\(status)")
        }
        for status in [400, 413] {
            var c = card()
            c.scan = ServerScan(base: "b", id: "s")
            c.fail("x", status: status, notOurs: false, at: .upload(.front))
            expect(!c.retriesItself && c.failed && c.scan != nil, "\(status)")
        }
    }
    test("再試的間隔：5 秒開始加倍，最多一分鐘") {
        expect((1...7).map { OutboxRecord.retryDelay(rounds: $0) } == [5, 10, 20, 40, 60, 60, 60])
        expect(OutboxRecord.retryDelay(rounds: 0) == 5)
    }
    test("手機的檔案：Mac 收下以前一個都不刪；收下以後刪傳過去的，沒傳的條紋影片留著") {
        var c = card("a", Slot.allCases)
        c.scan = ServerScan(base: "b", id: "s", sent: ["front", "front_sweep", "back", "back_sweep", "back_fringe"])
        expect(c.leftovers().delete.isEmpty && c.leftovers().keep.isEmpty)
        c.accept(at: Date())
        expect(c.leftovers().delete == [.front, .frontSweep, .back, .backSweep, .backFringe], "\(c.leftovers())")
        expect(c.leftovers().keep == [.frontFringe])
    }
    test("問 Mac 哪一張：最早收下、還沒算完的那一張；都算完就不問") {
        expect(OutboxRecord.toAsk([onMac("a", .done, at: 1), onMac("b", .queued, at: 9), onMac("c", .running, at: 3), card("d")], at: here)?.id == "c")
        expect(OutboxRecord.toAsk([onMac("a", .done), onMac("b", .failed), onMac("c", .gone), card("d")], at: here) == nil)
        // 問不到的先跳過；傳到另一台 Mac 的，位址換回去才問；清單說好了、結果還沒看的也要問
        expect(OutboxRecord.toAsk([onMac("b", .queued, at: 9), onMac("c", .running, at: 3)], at: here, passed: ["c"])?.id == "b")
        expect(OutboxRecord.toAsk([onMac("a", .elsewhere)], at: here)?.id == "a" && OutboxRecord.toAsk([onMac("a", .elsewhere)], at: "http://127.0.0.1:8") == nil)
        var listed = onMac("a", .done)
        listed.unread = true
        expect(OutboxRecord.toAsk([listed], at: here)?.id == "a" && !OutboxRecord.allDone([listed]))
    }
    test("Mac 的回答：排隊、在算（帶步驟）、好了、失敗、程式重開過") {
        var c = onMac("a", .queued)
        c.read(["state": "running", "step": "正面：找傷痕"])
        expect(c.mac == .running && c.stateText(uploading: nil) == "計算中 · 正面：找傷痕", c.stateText(uploading: nil))
        c.read(["state": "lost", "error": "這筆掃描沒有算完（伺服器重新啟動過）"])
        expect(c.mac == .failed && c.stateText(uploading: nil).hasPrefix("沒成功：這筆掃描沒有算完"))
        c.read(["state": "queued", "step": "排隊中"])
        expect(c.stateText(uploading: nil) == "排隊中" && c.problem == nil)
        c.read(["state": "done", "result": [:]])
        expect(c.mac == .done && c.stateText(uploading: nil) == "好了")
    }
    test("編號（第 30 輪）：Mac 給了以後每一種狀態都寫，算的那一行不寫兩次；還沒給、查不出來、整張重來") {
        var c = card()
        expect(!c.title.contains("No ") && c.title.hasSuffix(" 拍的卡"), c.title)
        let given: [String: Any] = ["id": "c66", "no": 66, "name": "x", "first": true]
        c.scan = ServerScan(base: here, id: "s-a")
        c.accept(at: Date())
        c.number(["state": "queued", "card": given])
        expect(c.title.hasPrefix("No 66 · ") && c.title.hasSuffix(" 拍的卡"), c.title)                // 排隊中
        c.read(["state": "running", "step": "Nº 66・正面：找傷痕", "doing": "正面：找傷痕", "card": given])
        expect(c.stateText(uploading: nil) == "計算中 · 正面：找傷痕" && c.title.hasPrefix("No 66 · "), c.stateText(uploading: nil))
        for answer: [String: Any] in [["state": "done", "result": [:], "card": given], ["state": "failed", "error": "x", "card": given], ["state": "done", "result": [:], "card": NSNull()], ["state": "queued"]] {
            c.read(answer)
            expect(c.title.hasPrefix("No 66 · "), "\(answer) \(c.title)")
        }
        c.read(["state": "done", "result": [:], "card": ["no": 12]])                              // 合併到別的號碼
        expect(c.no == 12)
        expect((try? JSONDecoder().decode(OutboxRecord.self, from: JSONEncoder().encode(c)))?.no == 12)
        c.fail("沒有這筆掃描", status: 404, notOurs: false, at: .start)
        expect(c.no == nil)
        // 上一版留下來的 record.json 沒有這一格：照樣讀得出來
        let old = #"{"id":"o","created":0,"files":{"front":"front.jpg"},"metaSent":true,"startAsked":true,"macStep":"","restarted":false,"mac":"running"}"#
        expect((try? JSONDecoder().decode(OutboxRecord.self, from: Data(old.utf8))).map { $0.no == nil && $0.mac == .running } == true)
    }
    test("算完了、卻有一面沒判成：是沒成功、要重拍，不算在「都算好了」裡；評級盒的背面判不了不算") {
        var c = onMac("a", .running)
        c.read(["state": "done", "result": ["faces": ["front": ["ok": true, "located": true],
                                                      "back": ["ok": false, "located": false, "error": "找不到卡片：四邊都要看得到"]]]])
        expect(c.stateText(uploading: nil) == "沒成功：背面要重拍（找不到卡片：四邊都要看得到）", c.stateText(uploading: nil))
        expect(c.failed && c.opens && !OutboxRecord.allDone([c, onMac("b", .done)]))
        expect(OutboxRecord.chip([c, onMac("b", .done)], uploading: nil) == "沒成功 1")
        let back: [String: Any] = ["ok": false, "located": true, "error": "沒有判：解析度不夠"]
        c.read(["state": "done", "result": ["faces": ["front": ["ok": true], "back": back], "slab": ["in_slab": true]]])
        expect(c.finished)
        c.read(["state": "done", "result": ["faces": ["front": ["ok": true], "back": back]]])
        expect(c.failed)
    }
    test("Mac 說沒有這一筆：是收下的那一台才算刪掉了；位址換過的說在另一台") {
        var c = onMac("a", .queued)
        c.notFound(at: "http://127.0.0.1:8")
        expect(c.mac == .elsewhere && !c.failed && !c.opens && c.stateText(uploading: nil).contains("另一台 Mac"))
        expect(OutboxRecord.chip([c], uploading: nil) == "在另一台 Mac 1")
        c.notFound(at: here)
        expect(c.mac == .gone && c.failed && c.stateText(uploading: nil).hasPrefix("沒成功：Mac 上找不到"))
    }
    test("Mac 不收的檔案：掃光影片可以不傳、其他的照傳；照片不行") {
        var c = card()
        c.scan = ServerScan(base: "b", id: "s", sent: ["front", "front_sweep", "back"])
        c.fail("太大", status: 413, notOurs: false, at: .upload(.backSweep))
        expect(c.droppable == .backSweep)
        c.dropped = ["back_sweep"]
        c.problem = nil
        expect(c.nextStep(labOn: false) == .meta && c.droppable == nil)
        c.fail("不認得", status: 400, notOurs: false, at: .upload(.front))
        expect(c.droppable == nil)
    }
    test("record.json 讀不出來：照資料夾裡的檔案重做一份，從頭傳") {
        let made = OutboxRecord.rebuilt(id: "z", names: ["front.heic", "back_sweep.mov", "meta-front.json", "capture.json", "thumb.jpg", "record.json"],
                                        card: "c004", created: Date(timeIntervalSince1970: 5))
        expect(made?.files == ["front": "front.heic", "back_sweep": "back_sweep.mov"] && made?.card == "c004" && made?.scan == nil)
        expect(OutboxRecord.rebuilt(id: "z", names: ["thumb.jpg"], card: nil, created: Date()) == nil)
    }
    test("網頁停在收藏才重新載入；都傳完、算完才載入（有沒成功的也算）") {
        expect(OutboxRecord.settled([onMac("a", .done), onMac("b", .failed)]) && !OutboxRecord.settled([]))
        expect(!OutboxRecord.settled([onMac("a", .done), onMac("b", .running)]) && !OutboxRecord.settled([onMac("a", .done), card("b")]))
        for u in ["http://a:1/", "http://a:1", "http://a:1/#/", "http://a:1/#"] { expect(ServerAPI.isCollection(URL(string: u)), u) }
        for u in ["http://a:1/#/scan/2026", "http://a:1/#/card/c001", "http://a:1/x"] { expect(!ServerAPI.isCollection(URL(string: u)), u) }
        expect(!ServerAPI.isCollection(nil))
    }
    test("螢幕不自動鎖定：還有等著傳的才亮著；在 Mac 上算的、Mac 不收的、空的都可以鎖") {
        expect(OutboxRecord.keepsAwake([onMac("a", .done), card("b")]))
        var stuck = card("b")
        stuck.fail("連不上 Mac", status: 0, notOurs: false, at: .create)
        expect(OutboxRecord.keepsAwake([stuck]))                       // 會自己再試
        stuck.fail("不收", status: 413, notOurs: false, at: .upload(.back))
        expect(!OutboxRecord.keepsAwake([stuck, onMac("a", .running), onMac("c", .queued)]) && !OutboxRecord.keepsAwake([]))
    }
    test("Mac 上的程式重開過、沒有算完：自己請它重算一次，只一次；算失敗的不自己重算") {
        var c = onMac("a", .running)
        expect(c.restartsItself(["state": "lost"]))
        expect(!c.restartsItself(["state": "failed"]) && !c.restartsItself(["state": "queued"]))
        c.restarted = true
        expect(!c.restartsItself(["state": "lost"]))
        c.again = true
        expect(c.restartsItself(["state": "done"]) && !c.restartsItself(["state": "running"]))
    }
    test("清單的字：等上傳、上傳中幾 %、沒成功的原因和會不會自己再試") {
        var c = card()
        expect(c.stateText(uploading: nil) == "等上傳")
        expect(c.stateText(uploading: 0.426) == "上傳中 42%")
        c.fail("連不上 Mac", status: 0, notOurs: false, at: .create)
        expect(c.stateText(uploading: nil) == "沒成功：連不上 Mac。會自己再試")
        c.fail("不認得這種檔案", status: 400, notOurs: false, at: .upload(.front))
        expect(c.stateText(uploading: nil) == "沒成功：正面照片：不認得這種檔案")
    }
    test("清單：Mac 收下以後才打得開那一頁") {
        var c = card()
        c.scan = ServerScan(base: "b", id: "s")
        expect(!c.opens)
        expect(onMac("a", .queued).opens && onMac("a", .running).opens && onMac("a", .done).opens && onMac("a", .failed).opens)
        expect(!onMac("a", .gone).opens)
    }
    test("上傳幾成：照檔案大小算") {
        var c = card()
        c.scan = ServerScan(base: "b", id: "s", sent: ["front"])
        let sizes: [Slot: Int] = [.front: 100, .frontSweep: 300, .back: 100, .backSweep: 500]
        expectNear(c.fraction(sizes: sizes, current: .frontSweep, progress: 0.5), 0.25, 1e-9)
        expectNear(c.fraction(sizes: [:], current: nil, progress: 0), 0, 1e-9)
    }
    test("上面那一條：幾張在等、在傳、在算、沒成功；都好了說一次；沒有卡不顯示") {
        expect(OutboxRecord.chip([], uploading: nil) == nil)
        var bad = card("x")
        bad.fail("不收", status: 400, notOurs: false, at: .upload(.front))
        let some = [onMac("a", .done), onMac("b", .running), onMac("c", .queued), card("d"), card("e"), card("f"), bad]
        expect(OutboxRecord.chip(some, uploading: "d") == "等上傳 2 · 上傳中 1 · 計算中 2 · 沒成功 1", OutboxRecord.chip(some, uploading: "d") ?? "nil")
        expect(OutboxRecord.chip([onMac("a", .done), onMac("b", .done)], uploading: nil) == "2 張都算好了")
        expect(OutboxRecord.chip([onMac("a", .done), onMac("b", .failed)], uploading: nil) == "沒成功 1")
        // 連不上 Mac：說連不上；真的在傳就不說
        expect(OutboxRecord.chip([card("d"), card("e")], uploading: nil, offline: true) == "連不上 Mac · 等上傳 2")
        expect(OutboxRecord.chip([card("d"), card("e")], uploading: "d", offline: true) == "等上傳 1 · 上傳中 1")
        var listed = onMac("a", .done)
        listed.unread = true
        expect(OutboxRecord.chip([listed, onMac("b", .done)], uploading: nil) == "算好了 2")
    }
    test("空間不到 1 GB 才說：還有在傳的說先等，而且還沒傳的不會刪；沒有在傳的說先清空間") {
        expect(OutboxRecord.lowDisk(freeBytes: 1_000_000_000, waiting: true) == nil && OutboxRecord.lowDisk(freeBytes: nil, waiting: false) == nil)
        expect(OutboxRecord.lowDisk(freeBytes: 999_999_999, waiting: true)?.contains("不會刪") == true)
        let alone = OutboxRecord.lowDisk(freeBytes: 999_999_999, waiting: false)
        expect(alone?.contains("不要的東西") == true && alone?.contains("等") == false)
    }
    test("最後一步拍好或略過：直接放到背景；還缺、照片不夠、實驗室開著就不放") {
        let all = Set(Slot.steps)
        expect(ScanFlow.putsAway(have: all, skipped: [], ready: true, labOn: false))
        expect(ScanFlow.putsAway(have: [.front], skipped: [.frontSweep, .back, .backSweep], ready: true, labOn: false))
        expect(!ScanFlow.putsAway(have: [.front, .back], skipped: [.frontSweep], ready: true, labOn: false))
        expect(!ScanFlow.putsAway(have: [], skipped: all, ready: false, labOn: false))
        expect(!ScanFlow.putsAway(have: all, skipped: [], ready: true, labOn: true))
    }
    test("上一版留下來的草稿：四步都有、或已經按過上傳，才算拍完") {
        expect(ScanFlow.wasComplete(have: Set(Slot.steps), uploadBegan: false))
        expect(ScanFlow.wasComplete(have: [.front], uploadBegan: true))
        expect(!ScanFlow.wasComplete(have: [.front, .back], uploadBegan: false))
    }
}

// 真的資料夾（暫存的），不連網路：放進來、關掉再開、上一版的草稿、紀錄寫不進去。
@MainActor func outboxDiskTests() {
    let fm = FileManager.default
    let root = fm.temporaryDirectory.appendingPathComponent("outbox-test-" + UUID().uuidString)
    defer { try? fm.removeItem(at: root) }

    func shoot(_ draft: Draft, _ slots: [Slot], text: String) {
        for s in slots {
            let tmp = root.appendingPathComponent(UUID().uuidString + (s.isVideo ? ".mov" : ".jpg"))
            try! Data((text + s.rawValue).utf8).write(to: tmp)
            try! draft.put(s, from: tmp, meta: ["lens": text])
        }
    }
    func read(_ box: URL, _ card: OutboxRecord, _ slot: Slot) -> String? {
        card.files[slot.rawValue].flatMap { try? String(contentsOf: box.appendingPathComponent(card.id).appendingPathComponent($0), encoding: .utf8) }
    }
    func place(_ name: String) -> (URL, URL) {
        let d = root.appendingPathComponent(name)
        try! fm.createDirectory(at: d, withIntermediateDirectories: true)
        return (d.appendingPathComponent("Draft"), d.appendingPathComponent("Outbox"))
    }

    test("放進寄件匣：連放兩張，草稿馬上空的；重開以後兩張都在、檔案一個位元組都沒變、卡片編號跟著走") {
        let (d, o) = place("two")
        let draft = Draft(folder: d)
        let box = Outbox(draft: draft, folder: o)
        draft.start(for: "c007")
        shoot(draft, Slot.steps, text: "one-")
        try! box.put()
        expect(draft.files.isEmpty && draft.card == nil && draft.memo.current == nil)
        shoot(draft, [.front], text: "two-")
        try! box.put()
        let again = Outbox(draft: Draft(folder: d), folder: o)
        expect(again.cards == box.cards && again.cards.count == 2, "\(again.cards.count)")
        guard again.cards.count == 2 else { return }
        expect(again.cards[0].card == "c007" && again.cards[1].card == nil)
        for s in Slot.steps { expect(read(o, again.cards[0], s) == "one-" + s.rawValue) }
        expect(read(o, again.cards[1], .front) == "two-front")
        let meta = try! JSONSerialization.jsonObject(with: Data(contentsOf: o.appendingPathComponent(again.cards[0].id).appendingPathComponent("capture.json"))) as! [String: Any]
        expect(meta["card"] as? String == "c007" && (meta["shots"] as? [String: Any])?.count == 4)
    }
    test("上一版拍完還沒傳的草稿：第一次打開自己放進來，Mac 上那一筆和傳過的都接著用；之後打開不再自己放") {
        let (d, o) = place("old")
        let old = Draft(folder: d)
        shoot(old, Slot.steps, text: "old-")
        let memo = "{\"discard\":[],\"card\":\"c003\",\"current\":{\"base\":\"http://127.0.0.1:9\",\"id\":\"s9\",\"sent\":[\"front\"]}}"
        try! Data(memo.utf8).write(to: d.appendingPathComponent("upload.json"))
        let draft = Draft(folder: d)
        let box = Outbox(draft: draft, folder: o)
        expect(box.cards.count == 1 && draft.files.isEmpty)
        expect(box.cards.first?.card == "c003" && box.cards.first?.scan?.id == "s9")
        expect(box.cards.first?.nextStep(labOn: false) == .upload(.frontSweep))
        shoot(draft, Slot.steps, text: "new-")
        expect(Outbox(draft: Draft(folder: d), folder: o).cards.count == 1, "沒有記「最後一個拍好了」的（拍得不好停下來的）留在草稿")
    }
    test("上一版拍到一半的草稿：留在草稿裡") {
        let (d, o) = place("half")
        shoot(Draft(folder: d), [.front, .frontSweep], text: "half-")
        let draft = Draft(folder: d)
        expect(Outbox(draft: draft, folder: o).cards.isEmpty)
        expect(draft.files.count == 2)
    }
    test("寄件匣裡有一張的紀錄少一欄：照樣列出來、從頭傳，卡片編號還在") {
        let (d, o) = place("broken")
        let draft = Draft(folder: d)
        let box = Outbox(draft: draft, folder: o)
        draft.start(for: "c009")
        shoot(draft, Slot.steps, text: "b-")
        try! box.put()
        let file = o.appendingPathComponent(box.cards[0].id).appendingPathComponent("record.json")
        var j = try! JSONSerialization.jsonObject(with: Data(contentsOf: file)) as! [String: Any]
        j["metaSent"] = nil
        try! JSONSerialization.data(withJSONObject: j).write(to: file)
        let again = Outbox(draft: Draft(folder: d), folder: o)
        expect(again.cards.count == 1 && again.cards.first?.card == "c009" && again.cards.first?.files.count == 4)
        expect(again.cards.first?.nextStep(labOn: false) == .create)
        expect(Outbox(draft: Draft(folder: d), folder: o).cards == again.cards)
    }
    test("放進寄件匣：不要的那幾筆還記著請 Mac 刪；資料夾不進 iCloud 備份") {
        let (d, o) = place("memo")
        let draft = Draft(folder: d)
        let box = Outbox(draft: draft, folder: o)
        draft.discard(ServerScan(base: "http://127.0.0.1:9", id: "s8"))
        shoot(draft, [.front], text: "m-")
        try! box.put()
        expect(draft.memo.discard.map(\.id) == ["s8"])
        for u in [d, o.appendingPathComponent(box.cards[0].id)] {
            expect((try? URL(fileURLWithPath: u.path).resourceValues(forKeys: [.isExcludedFromBackupKey]).isExcludedFromBackup) == true)
        }
    }
    test("放不進去（寄件匣的資料夾寫不了）：丟錯誤，草稿原封不動") {
        let (d, o) = place("fail")
        let draft = Draft(folder: d)
        let box = Outbox(draft: draft, folder: o)
        shoot(draft, Slot.steps, text: "x-")
        try! fm.removeItem(at: o)
        try! Data().write(to: o)
        expect((try? box.put()) == nil)
        expect(box.cards.isEmpty && draft.files.count == 4)
        expect(Draft(folder: d).files.count == 4)
    }
    test("重拍存不進去：舊的那一張和它的拍攝紀錄都還在；存得進去才換掉（同名、不同副檔名都是）") {
        let (d, _) = place("swap")
        let draft = Draft(folder: d)
        func names() -> [String] { ((try? fm.contentsOfDirectory(atPath: d.path)) ?? []).filter { $0 != "upload.json" }.sorted() }
        @MainActor func text(_ s: Slot, _ draft: Draft) -> String? { draft.files[s].flatMap { try? String(contentsOf: $0, encoding: .utf8) } }
        shoot(draft, [.front], text: "old-")
        expect((try? draft.put(.front, from: root.appendingPathComponent("沒有這個檔案.jpg"))) == nil)
        expect(text(.front, draft) == "old-front" && names() == ["front.jpg", "meta-front.json"], "\(names())")
        expect(text(.front, Draft(folder: d)) == "old-front")
        // 重開以後的檔案網址可能多一段 /private：同一個檔案，不能把剛換上的刪掉
        let again = Draft(folder: d)
        shoot(again, [.front], text: "new-")
        expect(text(.front, again) == "new-front" && names() == ["front.jpg", "meta-front.json"], "\(names())")
        let heic = root.appendingPathComponent("x.heic")
        try! Data("heic".utf8).write(to: heic)
        try! again.put(.front, from: heic)
        expect(text(.front, again) == "heic" && names() == ["front.heic"], "\(names())")
        // 換到一半被關掉：兩個都在，後來放進來的才算（檔案自己的日期比較舊也一樣）
        usleep(1_100_000)
        try! Data("later".utf8).write(to: root.appendingPathComponent("y.jpg"))
        try! fm.setAttributes([.modificationDate: Date(timeIntervalSince1970: 0)], ofItemAtPath: root.appendingPathComponent("y.jpg").path)
        try! fm.moveItem(at: root.appendingPathComponent("y.jpg"), to: d.appendingPathComponent("front.jpg"))
        expect(text(.front, Draft(folder: d)) == "later" && names() == ["front.jpg"], "\(names())")
    }
    test("開 app 時清暫存檔：拍到一半留下的照片和影片刪掉，別的東西、草稿和寄件匣都不動") {
        let (d, o) = place("temp")
        let draft = Draft(folder: d)
        let box = Outbox(draft: draft, folder: o)
        shoot(draft, Slot.steps, text: "sent-")
        try! box.put()
        shoot(draft, [.front], text: "half-")
        let tmp = root.appendingPathComponent("tmp")
        for name in [UUID().uuidString, "WebKit"] { try! fm.createDirectory(at: tmp.appendingPathComponent(name), withIntermediateDirectories: true) }
        for name in [UUID().uuidString + ".heic", UUID().uuidString + ".mov", "front.jpg", "CFNetworkDownload_a1.tmp"] { try! Data("x".utf8).write(to: tmp.appendingPathComponent(name)) }
        Draft.clearTemp(tmp)
        let left = try! fm.contentsOfDirectory(atPath: tmp.path)
        expect(left.count == 4 && !left.contains { $0.hasSuffix(".heic") || $0.hasSuffix(".mov") }, "\(left)")
        Draft.clearTemp(d)
        Draft.clearTemp(o)
        expect(Draft(folder: d).files.count == 1 && Outbox(draft: Draft(folder: d), folder: o).cards == box.cards)
        for s in Slot.steps { expect(read(o, box.cards[0], s) == "sent-" + s.rawValue) }
    }
    test("刪掉沒成功的那一張：資料夾不見、其他的還在、Mac 上開到一半的那一筆記下來請它刪") {
        let (d, o) = place("remove")
        let seed = Draft(folder: d)
        shoot(seed, [.front], text: "a-")
        try! Data("{\"discard\":[],\"current\":{\"base\":\"http://127.0.0.1:9\",\"id\":\"s1\",\"sent\":[]}}".utf8).write(to: d.appendingPathComponent("upload.json"))
        let draft = Draft(folder: d)
        let box = Outbox(draft: draft, folder: o)
        shoot(draft, [.front], text: "b-")
        try! box.put()
        expect(box.cards.count == 2)
        guard let first = box.cards.first else { return }
        box.remove(first.id)
        expect(box.cards.count == 1 && !fm.fileExists(atPath: o.appendingPathComponent(first.id).path))
        expect(draft.memo.discard.map(\.id) == ["s1"])
        expect(Outbox(draft: Draft(folder: d), folder: o).cards == box.cards)
    }
}
