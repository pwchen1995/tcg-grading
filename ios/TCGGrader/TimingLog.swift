import Foundation
import os

/// 手機上的計時紀錄：下次說「卡了一下」時看得出是哪裡、多久。一行一筆 JSON，在 app 的 Application Support/timing.jsonl，
/// 最多 200 kB，滿了丟最舊的。寫檔都在自己的 queue 上。只記時間、次數、在哪個畫面：沒有照片、卡名、位址、手機名稱；也不會自己傳出去。
enum TimingLog {
    static let file = URL.applicationSupportDirectory.appendingPathComponent("timing.jsonl")
    static let limit = 200_000
    private static let queue = DispatchQueue(label: "tcg.timing", qos: .utility)

    static func write(_ event: String, _ values: [String: Any], to file: URL = file) {
        let now = Date()
        queue.async {
            let line = values.merging(["event": event, "at": now.ISO8601Format(.init(includingFractionalSeconds: true))]) { $1 }
            guard JSONSerialization.isValidJSONObject(line),
                  let data = try? JSONSerialization.data(withJSONObject: line, options: [.sortedKeys, .withoutEscapingSlashes]) else { return }
            append(data + Data("\n".utf8), to: file)
        }
    }

    /// 滿了就只留最新的 150 kB（從整行開始）：不用每寫一行就重寫整個檔
    private static func append(_ line: Data, to file: URL) {
        if !FileManager.default.fileExists(atPath: file.path) {
            try? FileManager.default.createDirectory(at: file.deletingLastPathComponent(), withIntermediateDirectories: true)
            FileManager.default.createFile(atPath: file.path, contents: nil)
        }
        guard let f = try? FileHandle(forUpdating: file) else { return }        // 檔案在、這次打不開：少這一行，以前的留著
        defer { try? f.close() }
        guard let size = try? f.seekToEnd() else { return }
        if Int(size) + line.count <= limit {
            try? f.write(contentsOf: line)
        } else if let old = try? Data(contentsOf: file) {
            let tail = old.suffix(limit * 3 / 4)
            let start = tail.firstIndex(of: 0x0a).map { $0 + 1 } ?? tail.endIndex
            try? (tail[start...] + line).write(to: file, options: .atomic)
        }
    }

    /// 測試用：等前面的都寫完
    static func flush() { queue.sync {} }

    static func ms(since start: TimeInterval) -> Int { Int(((ProcessInfo.processInfo.systemUptime - start) * 1000).rounded()) }

    static var thermal: String {
        switch ProcessInfo.processInfo.thermalState {
        case .nominal: return "nominal"
        case .fair: return "fair"
        case .serious: return "serious"
        case .critical: return "critical"
        @unknown default: return "?"
        }
    }
}

/// 主執行緒卡住超過 250 毫秒就記一行（那時候是哪個畫面）。看主執行緒的 run loop 每一圈忙了多久；閒著的時候不做事。
/// 卡超過 3 秒的，還沒好就先記一行（still）：app 如果就這樣被 iOS 關掉，也看得到。
/// cpu（第 27 輪）：那一段裡主執行緒真的在算的毫秒。和 ms 差不多 = 我們或 WebKit 在主執行緒做太多；很小 = 在等別的東西，或手機忙到輪不到它。
enum StallWatch {
    static let limitMS = 250
    private static let state = OSAllocatedUnfairLock(initialState: (since: TimeInterval?.none, cpu: UInt64(0), told: false, screen: "launch"))
    private static var timer: DispatchSourceTimer?

    /// 現在是哪個畫面（只在主執行緒改）
    static var screen: String {
        get { state.withLock { $0.screen } }
        set { state.withLock { $0.screen = newValue } }
    }

    /// 開 app 時叫一次，在主執行緒
    static func start(to file: URL = TimingLog.file) {
        func observe(_ when: CFRunLoopActivity, order: CFIndex, _ body: @escaping () -> Void) {
            CFRunLoopAddObserver(CFRunLoopGetMain(), CFRunLoopObserverCreateWithHandler(nil, when.rawValue, true, order) { _, _ in body() }, .commonModes)
        }
        // 醒來、或沒有睡就接著跑下一圈：上一圈結束、新的一圈開始。要睡了：結束（排在畫面送出去的後面，那一段也算）
        observe([.afterWaiting, .beforeTimers], order: .min) { lap(to: file, busy: true) }
        observe(.beforeWaiting, order: .max) { lap(to: file, busy: false) }
        let t = DispatchSource.makeTimerSource(queue: .global(qos: .utility))
        t.schedule(deadline: .now() + 1, repeating: 1, leeway: .milliseconds(200))
        t.setEventHandler {
            let now = ProcessInfo.processInfo.systemUptime
            let stuck = state.withLock { s -> (Int, String)? in
                guard let since = s.since, now - since > 3, !s.told else { return nil }
                s.told = true
                return (TimingLog.ms(since: since), s.screen)
            }
            if let (ms, screen) = stuck { TimingLog.write("stall", ["ms": ms, "screen": screen, "still": true], to: file) }
        }
        t.resume()
        timer = t
    }

    private static func lap(to file: URL, busy: Bool) {
        let now = ProcessInfo.processInfo.systemUptime, cpu = clock_gettime_nsec_np(CLOCK_THREAD_CPUTIME_ID)     // 這個執行緒（主執行緒）自己的
        let last = state.withLock { s -> (since: TimeInterval?, cpu: UInt64, screen: String) in
            defer { (s.since, s.cpu, s.told) = (busy ? now : nil, cpu, false) }
            return (s.since, s.cpu, s.screen)
        }
        guard let since = last.since, (now - since) * 1000 > Double(limitMS) else { return }
        TimingLog.write("stall", ["ms": Int((now - since) * 1000), "cpu": Int((cpu - last.cpu) / 1_000_000), "screen": last.screen], to: file)
    }
}

/// 網頁自己卡住時（按了沒反應），app 的主執行緒是好的，StallWatch 看不到（第 27 輪）。首頁開著時每 5 秒請網頁回一句，
/// 超過 2 秒還沒回就記一行（still），回來了再記一行總共多久。沒有回就不再問，所以最多兩行。
enum WebWatch {
    /// 一直跑到這個 Task 被取消（首頁被蓋住、app 到背景）
    @MainActor static func run(every: TimeInterval = 5, limit: TimeInterval = 2, to file: URL = TimingLog.file, ask: () async -> Void) async {
        while await nap(every) {
            let since = ProcessInfo.processInfo.systemUptime
            async let _ = { if await nap(limit) { TimingLog.write("web_stuck", ["ms": TimingLog.ms(since: since), "still": true], to: file) } }()
            await ask()
            let ms = TimingLog.ms(since: since)
            if !Task.isCancelled, Double(ms) > limit * 1000 { TimingLog.write("web_stuck", ["ms": ms], to: file) }
        }
    }

    /// false = 取消了
    private static func nap(_ seconds: TimeInterval) async -> Bool { (try? await Task.sleep(nanoseconds: UInt64(seconds * 1e9))) != nil }
}
