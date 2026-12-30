import Foundation

// 計時紀錄（TimingLog）的檔案和卡住的偵測（StallWatch）；問 Mac 用的 GET 沒有變時不重新下載、變了馬上看得到。

private func fresh() -> URL { FileManager.default.temporaryDirectory.appendingPathComponent("timing-\(UUID().uuidString)/timing.jsonl") }
private func lines(_ file: URL) -> [[String: Any]] {
    TimingLog.flush()
    return ((try? String(contentsOf: file, encoding: .utf8)) ?? "").split(separator: "\n").compactMap {
        try? JSONSerialization.jsonObject(with: Data($0.utf8)) as? [String: Any]
    }
}

func timingLogTests() {
    test("計時紀錄：一行一筆 JSON，有時間、有事件；寫不成 JSON 的不寫、也不當掉") {
        let file = fresh()
        TimingLog.write("camera", ["mode": "photo", "how": "reused", "ms": 3], to: file)
        TimingLog.write("bad", ["ms": Double.nan], to: file)
        TimingLog.write("app_start", ["ms": 812], to: file)
        let got = lines(file)
        expect(got.count == 2 && got.map { $0["event"] as? String } == ["camera", "app_start"], "\(got)")
        expect(got.first?["how"] as? String == "reused" && got.first?["ms"] as? Int == 3)
        expect((got.first?["at"] as? String)?.hasSuffix("Z") == true, "\(got)")
    }
    test("計時紀錄：不超過 200 kB，丟的是最舊的，留下的每一行都完整、照順序") {
        let file = fresh()
        for i in 0..<6000 { TimingLog.write("home_load", ["n": i, "why": "refresh", "bytes": 734_000], to: file) }
        let got = lines(file), n = got.compactMap { $0["n"] as? Int }
        let size = (try? Data(contentsOf: file).count) ?? 0
        expect(size <= TimingLog.limit && size > TimingLog.limit / 2, "\(size)")
        let rows = ((try? String(contentsOf: file, encoding: .utf8)) ?? "").split(separator: "\n").count
        expect(rows == got.count, "有 \(rows - got.count) 行壞掉")
        expect(n.last == 5999 && n.first! > 0 && n == Array(n.first!...5999), "\(n.first ?? -1)…\(n.last ?? -1)")
    }
    test("計時紀錄：檔案在、這一次打不開（讀寫一起開被拒絕）時少那一行，以前的都留著") {
        let file = fresh()
        TimingLog.write("camera", ["n": 1], to: file)
        TimingLog.flush()
        try? FileManager.default.setAttributes([.posixPermissions: 0o200], ofItemAtPath: file.path)
        TimingLog.write("camera", ["n": 2], to: file)
        TimingLog.flush()
        try? FileManager.default.setAttributes([.posixPermissions: 0o644], ofItemAtPath: file.path)
        TimingLog.write("camera", ["n": 3], to: file)
        expect(lines(file).compactMap { $0["n"] as? Int } == [1, 3], "\(lines(file))")
    }
    test("條紋：中止以後才到的第一格不算，下一次照自己的第一格從頭算") {
        let r = FringeRenderer(screen: ScreenSpec.current(nil))
        r.wait(for: 1)
        r.wait(for: nil)                                 // 第一次中止了
        r.begin(1, at: 10)
        expect(r.t0 == nil, "中止以後條紋又動了")
        r.wait(for: 2)                                   // 重拍，在倒數
        r.begin(1, at: 11)
        expect(r.t0 == nil, "第二次用了第一次的時間")
        r.begin(2, at: 12)
        r.begin(1, at: 13)
        expect(r.t0 == 12, "\(r.t0 ?? -1)")
    }
    test("計時紀錄：叫的人不等寫檔（檔案滿了要重寫時也一樣）") {
        let file = fresh()
        var worst = 0.0
        for i in 0..<4000 {
            let t = ProcessInfo.processInfo.systemUptime
            TimingLog.write("camera", ["n": i, "mode": "photo", "how": "configured", "ms": 700], to: file)
            worst = max(worst, ProcessInfo.processInfo.systemUptime - t)
        }
        let queued = ProcessInfo.processInfo.systemUptime
        TimingLog.flush()
        let writing = ProcessInfo.processInfo.systemUptime - queued
        expect(writing > 0.02, "叫完的時候已經寫完了：\(writing)")          // 真的是後來才寫的
        expect(worst < 0.05, "最久等了 \(worst) 秒")
    }
}

@MainActor func timingTests() async {
    await asyncTest("卡住的偵測：主執行緒停 0.4 秒記一行（哪個畫面、多久），0.1 秒不記，閒著不記；停 4 秒的，還沒好就先記") {
        let file = fresh()
        StallWatch.start(to: file)
        StallWatch.screen = "scan:front"
        func block(_ s: Double) async {
            DispatchQueue.main.async { Thread.sleep(forTimeInterval: s) }
            try? await Task.sleep(nanoseconds: UInt64((s + 0.3) * 1e9))
        }
        await block(0.1)
        try? await Task.sleep(nanoseconds: 1_000_000_000)
        expect(lines(file).isEmpty, "\(lines(file))")
        await block(0.4)
        var got = lines(file)
        expect(got.count == 1 && got[0]["event"] as? String == "stall" && got[0]["screen"] as? String == "scan:front", "\(got)")
        expect((390...600).contains(got.first?["ms"] as? Int ?? 0), "\(got)")
        await block(5)
        got = lines(file)
        expect(got.count == 3 && got[1]["still"] as? Bool == true && got[2]["still"] == nil && (got[2]["ms"] as? Int ?? 0) >= 4990, "\(got)")
    }
    await asyncTest("問 Mac：沒有變的不重新下載（304），變了的下一次就看得到") {
        let mac = FakeMac(), api = ServerAPI(address: mac.base)!
        let scan = try! await api.createScan(), path = "/api/scan/\(scan)"
        let long = String(repeating: "正面的結果 ", count: 400)
        mac.set(scan, ["state": "running", "step": long])
        for _ in 0..<3 { expect((try? await api.status(scan: scan))?["step"] as? String == long) }
        mac.set(scan, ["state": "done", "step": long])
        expect((try? await api.status(scan: scan))?["state"] as? String == "done")
        expect(mac.answers(path).map(\.code) == [200, 304, 304, 200], "\(mac.answers(path))")
        expect(mac.answers(path)[0].bytes < 1000, "沒有壓縮")
    }
    await asyncTest("上傳進度：一秒最多說幾次，最後一定說傳完了") {
        let mac = FakeMac(), api = ServerAPI(address: mac.base)!
        let scan = try! await api.createScan()
        mac.pace = 5000
        let file = fresh().deletingLastPathComponent().appendingPathExtension("mov")
        try! Data(count: 20 << 20).write(to: file)
        let lock = NSLock()
        var said: [Double] = []
        let start = Date()
        try! await api.upload(scan: scan, slot: "front_sweep", file: file) { p in lock.withLock { said.append(p) } }
        let seconds = Date().timeIntervalSince(start)
        let all = lock.withLock { said }
        expect(all.last == 1 && all == all.sorted(), "\(all)")
        expect(Double(all.count) <= seconds / 0.25 + 2, "\(all.count) 次，\(seconds) 秒")
        try? FileManager.default.removeItem(at: file)
    }
}
