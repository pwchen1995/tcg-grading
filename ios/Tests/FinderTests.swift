import Combine
import dnssd
import Foundation
import Network

// 自己找 Mac（MacFinder）：TXT 紀錄怎麼變成位址、用哪一台、換了位址以後寄件匣跟著走、連不上先再試一次。

private let a = FoundMac(id: "A", name: "TCG Grader", address: "http://mac-a.local:8790")
private let b = FoundMac(id: "B", name: "TCG Grader (2)", address: "http://mac-b.local:8790")

func finderTests() {
    test("自己找 Mac：TXT 紀錄 → 位址用 .local 的名字（小寫），不是 IP") {
        let got = MacRule.read(NWTXTRecord(["host": "My-Mac.local", "port": "8790", "id": "ab12"]))
        expect(got?.id == "ab12" && got?.address == "http://my-mac.local:8790", "\(String(describing: got))")
        expect(ServerAPI(address: got?.address ?? "")?.base == got?.address)
        let nameless = MacRule.read(NWTXTRecord(["port": "8790", "id": "ab12"]))
        expect(nameless?.id == "ab12" && nameless?.address == nil)                 // 改查 IPv4
        expect(MacRule.read(NWTXTRecord(["host": "my-mac.local", "port": "8790"])) == nil && MacRule.read(NWTXTRecord(["id": ""])) == nil)
    }
    test("自己找 Mac：不是 .local 的名字、奇怪的埠不收") {
        for h in ["example.com", "my-mac.local.example.com", "x.local/y", "a@b.local", ".local", "mac local", "麥.local", ""] {
            expect(MacRule.address(host: h, port: "8790") == nil, h)
        }
        for p in ["", "0", "-1", "99999", "x"] { expect(MacRule.address(host: "my-mac.local", port: p) == nil, p) }
        expect(MacRule.address(host: nil, port: "8790") == nil && MacRule.address(host: "my-mac.local", port: nil) == nil)
    }
    test("自己找 Mac：用過的那一台才自己用；第一次只看到一台就問是不是它，看到好幾台讓人選，說不是的不算") {
        expect(MacRule.pick([], known: nil) == nil && MacRule.pick([a], known: nil) == nil && MacRule.pick([a, b], known: nil) == nil)
        expect(MacRule.pick([a, b], known: "B") == b && MacRule.pick([a], known: "B") == nil && MacRule.pick([], known: "A") == nil)
        expect(MacRule.ask([a], known: nil, no: []) == a && MacRule.ask([a, b], known: nil, no: []) == nil && MacRule.ask([], known: nil, no: []) == nil)
        expect(MacRule.ask([a, b], known: nil, no: ["A"]) == b && MacRule.ask([a], known: nil, no: ["A"]) == nil)
        expect(MacRule.ask([a], known: "A", no: []) == nil && MacRule.ask([b], known: "A", no: []) == nil)       // 用過了：不問
    }
    test("同一台 Mac 換了位址：傳到一半的、算好的、說在另一台的都跟過去，別的欄位不變；別台的不動") {
        func card(_ base: String?, _ change: (inout OutboxRecord) -> Void = { _ in }) -> OutboxRecord {
            var c = OutboxRecord(id: "x", created: Date(timeIntervalSince1970: 0), card: nil, files: ["front": "front.jpg", "back": "back.jpg"])
            c.scan = base.map { ServerScan(base: $0, id: "s1", sent: ["front"]) }
            change(&c)
            return c
        }
        let old = "http://127.0.0.1:1", new = "http://my-mac.local:8790"
        for change: (inout OutboxRecord) -> Void in [{ _ in }, { $0.mac = .done }, { $0.mac = .elsewhere }, { $0.mac = .queued }] {
            var c = card(old, change)
            c.follow(old, to: new)
            expect(c == card(new, change), "\(c)")
        }
        var half = card(old)
        half.follow(old, to: new)
        expect(half.nextStep(labOn: false) == .upload(.back))          // 傳過的不重傳
        for other in [card("http://127.0.0.1:2"), card(nil)] {
            var c = other
            c.follow(old, to: new)
            expect(c == other)
        }
        var away = card(old) { $0.mac = .elsewhere }
        away.follow(old, to: new)
        expect(OutboxRecord.toAsk([away], at: new)?.id == "x")         // 位址對了：會再問
    }
}

@MainActor private func fresh(on: Bool = true, address: String? = nil) {
    for key in [ServerAPI.addressKey, MacFinder.idKey, MacFinder.usedKey] { UserDefaults.standard.removeObject(forKey: key) }
    UserDefaults.standard.register(defaults: [ServerAPI.addressKey: ""])
    UserDefaults.standard.set(on, forKey: MacFinder.autoKey)
    if let address { UserDefaults.standard.set(address, forKey: ServerAPI.addressKey) }
}
private var stored: String? { UserDefaults.standard.string(forKey: MacFinder.idKey) }
private func nap(_ s: Double) async { try? await Task.sleep(nanoseconds: UInt64(s * 1e9)) }

/// 在這台 Mac 裡面登記一個服務（只在 lo0：不送到網路上，別的裝置看不到）。放掉就收掉
private final class Advert {
    private var ref: DNSServiceRef?
    init(_ name: String, _ txt: [String: String]) {
        let t = NWTXTRecord(txt).data
        let e = t.withUnsafeBytes { DNSServiceRegister(&ref, 0, if_nametoindex("lo0"), name, "_tcggrader._tcp", nil, nil, UInt16(1).bigEndian, UInt16(t.count), $0.baseAddress, nil, nil) }
        expect(e == 0, "\(e)")
    }
    deinit { DNSServiceRefDeallocate(ref) }
}

@MainActor func finderEngineTests() async {
    defer {
        fresh()
        UserDefaults.standard.removeObject(forKey: MacFinder.autoKey)        // 不留在模擬器裡
    }
    await asyncTest("第一次：只有一台，等一下先問，說是才用它、記住它；一台一台出現的兩台都不問，讓人選") {
        fresh()
        let f = MacFinder(settle: 0.3)
        f.see([a])
        expect(f.question == nil && f.state == .looking, "還沒確定只有一台就問了")
        await nap(0.6)
        expect(f.question == a && f.state == .asking(a) && f.text.contains(a.name), f.text)
        expect(Outbox.address == "" && stored == nil && f.arrivals == 0, "還沒說是就用了：\(Outbox.address)")
        f.choose(a)
        await f.apply()
        expect(Outbox.address == a.address && stored == "A" && f.arrivals == 1 && f.question == nil && f.state == .found(a), "\(Outbox.address) \(f.arrivals)")
        fresh()
        let h = MacFinder(settle: 0.3)
        h.see([a])
        await nap(0.1)
        expect(h.question == nil, "還沒等就問了")
        await nap(0.5)
        expect(h.question == a)
        h.stop()                                                     // 關掉「自己找 Mac」、到背景：問的那一塊收起來
        expect(h.question == nil && stored == nil && Outbox.address == "")
        fresh()
        let g = MacFinder(settle: 0.3)
        g.see([a])
        await nap(0.1)
        g.see([a, b])
        await nap(0.6)
        expect(Outbox.address == "" && stored == nil && g.question == nil && g.state == .several)
        g.choose(b)
        await g.apply()
        expect(Outbox.address == b.address && stored == "B" && g.state == .found(b))
    }
    await asyncTest("說不是這一台：不用它、繼續找，這次不再問它；別台照問；到設定還是可以選它") {
        fresh()
        let f = MacFinder(settle: 0)
        f.see([a])
        await f.apply()
        f.refuse(a)
        await f.apply()
        expect(f.question == nil && f.state == .refused && Outbox.address == "" && stored == nil, f.text)
        f.stop()                                                     // 到背景再回來、它不見又出現
        for now in [[a], [], [FoundMac(id: "A", name: "別的名字", address: "http://other.local:8790")]] {
            f.see(now)
            await f.apply()
            expect(f.question == nil && Outbox.address == "", "又問了")
        }
        f.see([a, b])
        await f.apply()
        expect(f.question == b, f.text)
        f.choose(a)
        await f.apply()
        expect(Outbox.address == a.address && stored == "A" && f.question == nil)
        let again = MacFinder(settle: 0)                             // 關掉 app 再開：說好的那一台不再問，換了名字、位址、埠也不問
        again.see([FoundMac(id: "A", name: "新名字", address: "http://new-name.local:8800"), b])
        await again.apply()
        expect(again.question == nil && Outbox.address == "http://new-name.local:8800" && stored == "A")
    }
    await asyncTest("更新以前就用過一台的手機：不問，照舊用") {
        fresh(address: "http://old-name.local:8790")                 // 上一版留下的三個值
        UserDefaults.standard.set("A", forKey: MacFinder.idKey)
        UserDefaults.standard.set("A http://old-name.local:8790", forKey: MacFinder.usedKey)
        let f = MacFinder(settle: 0)
        var asked = false
        let watch = f.$question.sink { if $0 != nil { asked = true } }
        f.see([a])
        await f.apply()
        f.see([b])
        await f.apply()
        expect(!asked && Outbox.address == a.address && stored == "A", "\(Outbox.address)")
        withExtendedLifetime(watch) {}
    }
    await asyncTest("QA Q-060：別人的 Mac 先出現、穩定超過一秒，自己的晚一點才出現：選好以前哪一台都沒收到東西，選好以後只傳到選的那一台") {
        fresh()
        let f = MacFinder(), bench = Bench(finder: f), theirs = FakeMac(); defer { bench.close() }      // 真的等一秒
        let mine = FoundMac(id: "MINE", name: "TCG Grader (2)", address: bench.mac.base), other = FoundMac(id: "THEIRS", name: "TCG Grader", address: theirs.base)
        UserDefaults.standard.set("", forKey: ServerAPI.addressKey)
        bench.box.setFront(true)
        bench.add()                                                  // 還沒有 Mac 也拍得了，等著
        f.see([other])
        await nap(1.5)
        expect(f.question == other && Outbox.address == "", f.text)
        f.see([mine, other])
        await nap(1.5)
        expect(f.question == nil && f.state == .several && Outbox.address == "", f.text)
        expect(theirs.requests.isEmpty && bench.mac.requests.isEmpty && bench.box.cards.count == 1 && !bench.box.cards[0].onMac)
        f.choose(mine)
        expect(await bench.until(10) { bench.box.cards[0].onMac })
        f.see([other])                                               // 自己的不見了，只剩別人的；又回來
        bench.add()
        await nap(1.5)
        f.see([mine, other])
        expect(await bench.until(10) { bench.box.cards.allSatisfy(\.onMac) })
        expect(theirs.requests.isEmpty && Outbox.address == bench.mac.base, "\(theirs.short)")
        f.stop()
    }
    await asyncTest("之後：只用同一台；那一台換了位址就跟；只看到別台不用，按「忘記」才用") {
        fresh()
        let f = MacFinder(settle: 0)
        f.see([a])
        f.choose(a)
        await f.apply()
        f.see([b])
        await f.apply()
        expect(Outbox.address == a.address && f.state == .other && f.question == nil)
        let moved = FoundMac(id: "A", name: "TCG Grader", address: "http://mac-a-2.local:8790")
        f.see([b, moved])
        await f.apply()
        expect(Outbox.address == moved.address && stored == "A")
        f.see([b])
        await f.apply()
        var told: [Bool] = []
        f.moved = { told.append($2) }
        f.forget()
        await f.apply()
        expect(Outbox.address == moved.address && f.question == b && told.isEmpty)        // 忘記以後又是第一次：先問
        f.choose(b)
        await f.apply()
        expect(Outbox.address == b.address && stored == "B" && told == [false], "\(told)")       // 換了一台：舊的卡不跟
    }
    await asyncTest("換位址時是不是同一台：填的位址連不到了 = 是；還連得到 = 不一定，照換了一台走") {
        let mac = FakeMac()
        for alive in [true, false] {
            fresh(address: mac.base)
            mac.fault(alive ? nil : { _, _ in .drop })
            let f = MacFinder(settle: 0)
            var told: [String] = []
            f.moved = { told = [$0, $1, "\($2)"] }
            f.see([a])
            f.choose(a)
            await f.apply()
            expect(told == [mac.base, a.address, "\(!alive)"] && Outbox.address == a.address, "\(told)")
        }
        fresh(address: mac.base)                                     // 位址給了別的東西：有回答，但不是我們的
        mac.fault { _, _ in .page("router") }
        let f = MacFinder(settle: 0)
        var same: Bool?
        f.moved = { same = $2 }
        f.see([a])
        f.choose(a)
        await f.apply()
        expect(same == true)
    }
    await asyncTest("設定關掉：看到了也不用，填的位址不動；連不上也不多試") {
        let mac = FakeMac()
        fresh(on: false, address: mac.base)
        let f = MacFinder(settle: 0)
        f.see([a])
        await f.apply()
        f.start()
        expect(Outbox.address == mac.base && stored == nil)
        mac.fault { _, _ in .drop }
        var asks = 0                                                 // 不數假 Mac 收到幾次：GET 斷線時 iOS 自己會多試
        _ = try? await f.ask { asks += 1; return try await $0.history() }
        expect(asks == 1, "\(asks)")
    }
    await asyncTest("連不上：先用現在找到的那一台、再試一次；再不行才說") {
        let old = FakeMac(), new = FakeMac()
        old.fault { _, _ in .drop }
        fresh(address: old.base)
        let f = MacFinder(settle: 0.5)
        f.see([FoundMac(id: "A", name: "x", address: new.base)])
        f.choose(f.macs[0])
        let n = try? await f.ask { try await $0.history() }
        expect(n == 0 && new.requests.count >= 1 && Outbox.address == new.base)
        new.fault { _, _ in .drop }
        var asks = 0
        do { _ = try await f.ask { asks += 1; return try await $0.history() }; expect(false) } catch { expect((error as? APIError)?.status == 0) }
        expect(asks == 2, "\(asks)")
    }
    await asyncTest("寄件匣：斷一次馬上再試，不說沒成功；一直連不上，一輪試兩次") {
        fresh()
        let f = MacFinder(settle: 0), bench = Bench(finder: f); defer { bench.close() }
        UserDefaults.standard.set(bench.mac.base, forKey: ServerAPI.addressKey)
        var cut = false
        bench.mac.fault { _, path in
            guard path == "/api/scan", !cut else { return nil }
            cut = true
            return .drop
        }
        bench.add()
        let t = Date()
        bench.box.setFront(true)
        expect(await bench.until { bench.box.cards[0].onMac } && Date().timeIntervalSince(t) < 3, "\(Date().timeIntervalSince(t))")
        bench.mac.fault { _, _ in .drop }
        let n = bench.mac.count("POST scan")
        bench.add()
        expect(await bench.until { bench.box.offline && bench.box.cards[1].problem != nil })
        expect(bench.mac.count("POST scan") == n + 2, "\(bench.mac.count("POST scan") - n)")
    }
    await asyncTest("Mac 換了位址：傳到一半的那張從沒傳完的檔案接著傳；Mac 收下的那張還問得到；不重傳") {
        fresh()
        let f = MacFinder(settle: 0), bench = Bench(finder: f), new = FakeMac(); defer { bench.close() }
        f.see([FoundMac(id: "A", name: "x", address: bench.mac.base)])
        f.choose(f.macs[0])
        await f.apply()
        bench.add()
        bench.box.setFront(true)
        expect(await bench.until { bench.box.cards[0].onMac })
        bench.mac.fault { _, path in path.hasSuffix("/back") ? .drop : nil }
        bench.add()
        expect(await bench.until { bench.box.cards[1].problem != nil })
        bench.draft.discard(ServerScan(base: bench.mac.base, id: "s1x"))
        new.become(bench.mac)
        bench.mac.fault { _, _ in .drop }
        f.see([FoundMac(id: "A", name: "x", address: new.base)])
        expect(await bench.until { bench.box.cards[1].onMac })
        expect(new.short.filter { $0.hasPrefix("POST scan") && !$0.hasSuffix("delete") } == ["POST scan/file/back", "POST scan/file/back_sweep", "POST scan/file/meta", "POST scan/start"], "\(new.short)")
        expect(bench.box.cards.allSatisfy { $0.scan?.base == new.base }, "\(bench.box.cards)")
        expect(await bench.until { new.count("GET scan") > 0 })
        expect(bench.box.cards.map(\.mac) == [.queued, .queued])
        expect(bench.draft.memo.discard.map(\.base) == [new.base])          // 舊位址上不要了的那一筆也跟著，下一次傳的時候請它刪
        expect(await bench.until { bench.box.kick(); return bench.draft.memo.discard.isEmpty })
        bench.reopen()
        expect(bench.box.cards.allSatisfy { $0.scan?.base == new.base })     // 寫進磁碟了
    }
    await asyncTest("換成另一台 Mac：和以前一樣，那一台收下的說在另一台；傳到一半的整張重新傳") {
        fresh()
        let f = MacFinder(settle: 0), bench = Bench(finder: f), new = FakeMac(); defer { bench.close() }
        f.see([FoundMac(id: "A", name: "x", address: bench.mac.base)])
        f.choose(f.macs[0])
        await f.apply()
        bench.add()
        bench.box.setFront(true)
        expect(await bench.until { bench.box.cards[0].onMac })
        bench.mac.fault { _, path in path.hasSuffix("/back") ? .drop : nil }
        bench.add()
        expect(await bench.until { bench.box.cards[1].problem != nil })
        f.see([FoundMac(id: "B", name: "y", address: new.base)])
        await f.apply()
        expect(Outbox.address == bench.mac.base)
        f.forget()
        f.choose(f.macs[0])
        expect(await bench.until { bench.box.cards[0].mac == .elsewhere }, "\(bench.box.cards[0])")
        expect(bench.box.cards[0].scan?.base == bench.mac.base)
        expect(await bench.until(20) { bench.box.cards[1].onMac })
        expect(new.files(bench.box.cards[1].scan?.id ?? "") == ["front", "front_sweep", "back", "back_sweep", "meta"], "\(new.short)")
    }
    await asyncTest("Mac 不見了又在同一個位址出現：說一聲，等著傳的馬上傳，不等下一輪") {
        fresh()
        let f = MacFinder(settle: 0), bench = Bench(finder: f); defer { bench.close() }
        let mac = FoundMac(id: "A", name: "x", address: bench.mac.base)
        UserDefaults.standard.set("", forKey: ServerAPI.addressKey)
        f.see([mac])
        f.choose(mac)
        await f.apply()
        f.see([mac])
        expect(f.arrivals == 1, "\(f.arrivals)")                     // 一直都在：不說
        bench.mac.fault { _, _ in .drop }
        bench.add()
        bench.box.setFront(true)
        expect(await bench.until { bench.box.cards[0].problem != nil && bench.box.offline })
        f.see([])
        bench.mac.fault(nil)
        f.see([mac])
        expect(f.arrivals == 2, "\(f.arrivals)")
        expect(await bench.until(2.5) { bench.box.cards[0].onMac })  // 下一輪是 5 秒以後
    }
    await asyncTest("寄件匣再試的那一次用新的位址，不是再問一次舊的") {
        fresh()
        let f = MacFinder(settle: 0.5), bench = Bench(finder: f), new = FakeMac(); defer { bench.close() }
        UserDefaults.standard.set(bench.mac.base, forKey: ServerAPI.addressKey)
        bench.mac.fault { _, _ in .drop }
        bench.add()
        bench.box.setFront(true)
        f.see([FoundMac(id: "A", name: "x", address: new.base)])
        f.choose(f.macs[0])
        expect(await bench.until { bench.box.cards[0].onMac })
        expect(bench.mac.count("POST scan") == 1 && new.count("POST scan") == 1, "\(bench.mac.count("POST scan")) \(new.count("POST scan"))")
    }
    await asyncTest("還在問舊位址的時候人自己改了位址：不蓋掉他填的") {
        let mac = FakeMac(), typed = "http://127.0.0.1:2"
        fresh(address: mac.base)
        mac.fault { _, _ in usleep(600_000); return .page("router") }
        let f = MacFinder(settle: 0)
        var told = 0
        f.moved = { _, _, _ in told += 1 }
        f.see([a])
        f.choose(a)
        await nap(0.2)
        UserDefaults.standard.set(typed, forKey: ServerAPI.addressKey)
        await f.apply()
        expect(Outbox.address == typed && told == 0 && f.arrivals == 0, "\(Outbox.address) \(told)")
    }
    await asyncTest("請 Mac 再算一次的時候它換了位址：記的是有回答的那個位址") {
        fresh()
        let f = MacFinder(settle: 0), bench = Bench(finder: f), new = FakeMac(); defer { bench.close() }
        f.see([FoundMac(id: "A", name: "x", address: bench.mac.base)])
        f.choose(f.macs[0])
        await f.apply()
        bench.add()
        bench.box.setFront(true)
        expect(await bench.until { bench.box.cards[0].onMac })
        bench.mac.set(bench.box.cards[0].scan!.id, ["state": "failed", "error": "x"])
        expect(await bench.until { bench.box.cards[0].mac == .failed }, "\(bench.box.cards[0])")
        new.become(bench.mac)
        new.set(bench.box.cards[0].scan!.id, ["state": "queued"])
        bench.mac.fault { _, _ in .drop }
        bench.box.retry(bench.box.cards[0].id)
        f.see([FoundMac(id: "A", name: "x", address: new.base)])
        expect(await bench.until { bench.box.cards[0].mac == .queued })
        expect(bench.box.cards[0].scan?.base == new.base && bench.mac.count("POST scan/start") == 2, "\(bench.box.cards[0]) \(bench.mac.short)")
    }
    await asyncTest("不找了（到背景）：查到一半的、之後才出現的都不要；再開始找又看得到") {
        fresh()
        UserDefaults.standard.set("elsewhere", forKey: MacFinder.idKey)      // 看到了也不會用
        let f = MacFinder(settle: 0), n = "TCG Grader test \(getpid()) "
        let named = Advert(n + "a", ["id": "TA", "host": "test-a.local", "port": "1"]), nameless = Advert(n + "b", ["id": "TB", "port": "1"])   // 沒有名字的要查 3 秒
        f.start()
        await nap(1.5)
        f.stop()
        expect(f.macs.isEmpty)
        let later = Advert(n + "c", ["id": "TC", "host": "test-c.local", "port": "1"])
        for _ in 0..<45 {
            await nap(0.1)
            if !f.macs.isEmpty { break }
        }
        expect(f.macs.isEmpty, "\(f.macs.map(\.id))")
        f.start()
        for _ in 0..<80 where !f.macs.contains(where: { $0.id == "TC" }) { await nap(0.1) }
        expect(Set(["TA", "TC"]).isSubset(of: f.macs.map(\.id)), "\(f.macs.map(\.id))")
        f.stop()
        withExtendedLifetime((named, nameless, later)) {}
    }
    await asyncTest("自己找 Mac 開著：沒有一句叫他去看位址；關掉才說") {
        let mac = FakeMac()
        mac.fault { _, _ in .page("router") }
        for on in [true, false] {
            fresh(on: on, address: mac.base)
            var advice = ""
            do { _ = try await ServerAPI(address: mac.base)!.history() } catch { advice = (error as? APIError)?.advice ?? "" }
            expect(!advice.isEmpty && advice.contains("檢查位址") == !on, advice)
            expect(APIError.unreachableAdvice.contains("位址對不對") == !on)
        }
        var card = OutboxRecord(id: "x", created: Date(), card: nil, files: [:])
        card.mac = .elsewhere
        expect(!card.stateText(uploading: nil).contains("位址"), card.stateText(uploading: nil))
    }
}
