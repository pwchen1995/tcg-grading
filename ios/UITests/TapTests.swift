import AVFoundation
import notify
import XCTest

/// 每一顆按鈕都用真的觸控事件點一次（點在按鈕的正中間，不問系統點不點得到），看畫面有沒有照做。用 ios/Tests/taps.sh 跑。
/// 相機的預覽用 -debugPreview 的替身：和手機上一樣放大、蓋得到上面那一列。沒有它的話，模擬器上看不出按鈕被蓋住（2026-12-26 的返回鍵）。
final class TapTests: XCTestCase {
    private static let mac = FakeMac(port: 18850)
    private var mac: FakeMac { TapTests.mac }
    private let app = XCUIApplication(bundleIdentifier: "com.kev7n.tcggrader")
    private let data = URL(fileURLWithPath: ProcessInfo.processInfo.environment["TAPS_DATA"] ?? "/dev/null")
    private var support: URL { data.appendingPathComponent("Library/Application Support") }
    /// 卡片佔畫面寬度的比例：照片是超廣角離卡片 7 公分、影片是裁切放大以後（LensPlan 算的）
    private static let photo = 0.45, video = 0.70
    private static let steps = ["正面照", "正面掃光", "背面照", "背面掃光", "完成"]

    override func setUp() {
        continueAfterFailure = false
        app.terminate()
        mac.forget()
        mac.pace = 0
        mac { _ in nil }
        for name in ["Draft", "Outbox"] { try? FileManager.default.removeItem(at: support.appendingPathComponent(name)) }
        try? FileManager.default.removeItem(at: data.appendingPathComponent("Documents/debugShots"))
    }

    override func tearDown() { app.terminate() }

    /// 首頁的替身：沒有說 ready，所以 app 會放自己的「掃描」鈕；有兩個連結；# 後面寫在畫面上
    private static let home = """
    <meta name=viewport content="width=device-width"><h2>假的首頁</h2><p><a href="tcggrader://capture">網頁的掃描</a></p>
    <p style="margin-top:40px"><a href="tcggrader://settings">網頁的設定</a></p><p id=h></p>
    <p style="margin-top:40px"><a href="/api/export.csv" download>匯出</a></p><p style="margin-top:40px"><a href="/">重新載入</a></p>
    <p style="margin-top:40px"><a href="#" onclick="s.textContent=confirm('真的要刪？')?'刪掉了':'沒刪';return false">網頁的刪除</a></p><p id=s></p>
    <script>setInterval(()=>{h.textContent='在 '+location.hash},200)</script>
    """

    // MARK: 小工具

    private func launch(_ args: String..., address: Bool = true) {
        app.launchArguments = (address ? ["-serverAddress", mac.base] : []) + args
        app.launch()
    }

    private func capture(_ step: String, _ share: Double, _ more: String...) {
        app.launchArguments = ["-serverAddress", mac.base, "-debugCapture", step, "-debugPreview", "\(share)"] + more
        app.launch()
        see(back)
    }

    private var back: XCUIElement { app.buttons["回我的收藏（拍好的會留著）"] }
    private func text(_ s: String) -> XCUIElement { app.staticTexts.matching(NSPredicate(format: "label CONTAINS %@", s)).firstMatch }
    private func button(_ s: String) -> XCUIElement { app.buttons.matching(NSPredicate(format: "label BEGINSWITH %@", s)).firstMatch }
    private func rail(_ s: String) -> XCUIElement { app.buttons.matching(NSPredicate(format: "label == %@ OR label BEGINSWITH %@", s, s + "，")).firstMatch }

    private func see(_ e: XCUIElement, _ seconds: Double = 10, line: UInt = #line) {
        XCTAssertTrue(e.waitForExistence(timeout: seconds), "沒看到 \(e)", line: line)
    }
    private func gone(_ e: XCUIElement, _ seconds: Double = 6, line: UInt = #line) {
        XCTAssertTrue(e.waitForNonExistence(timeout: seconds), "還在 \(e)", line: line)
    }
    /// 手指點在正中間。不用 e.tap()：它會自己找沒被蓋住的地方點
    private func tap(_ e: XCUIElement, line: UInt = #line) {
        see(e, line: line)
        e.coordinate(withNormalizedOffset: CGVector(dx: 0.5, dy: 0.5)).tap()
    }
    /// 完成頁、設定比矮的手機長：往上滑到整顆都在畫面裡（最下面 34 是手機的橫條）
    private func reveal(_ e: XCUIElement) {
        for _ in 0..<4 where !e.exists || e.frame.maxY > app.frame.maxY - 34 { app.swipeUp() }
    }
    private func at(_ step: String, line: UInt = #line) { see(app.buttons.matching(NSPredicate(format: "label BEGINSWITH %@ AND label ENDSWITH '現在這一步'", step + "，")).firstMatch, line: line) }
    /// 兩種取景（照片、影片）各跑一次
    private func eachPreview(_ body: () -> Void) {
        for (step, share) in [("front", TapTests.photo), ("front_sweep", TapTests.video)] {
            capture(step, share, "-debugShots", "NO")
            body()
        }
    }

    private func picture(_ url: URL) {
        try! FileManager.default.createDirectory(at: url.deletingLastPathComponent(), withIntermediateDirectories: true)
        try! UIGraphicsImageRenderer(size: CGSize(width: 300, height: 400)).jpegData(withCompressionQuality: 0.8) { c in
            UIColor.darkGray.setFill(); c.fill(CGRect(x: 0, y: 0, width: 300, height: 400))
            UIColor.orange.setFill(); c.fill(CGRect(x: 60, y: 74, width: 180, height: 252))
        }.write(to: url)
    }
    private func draft(_ names: [String], card: String? = nil) {
        let dir = support.appendingPathComponent("Draft")
        for n in names { n.hasSuffix(".jpg") ? picture(dir.appendingPathComponent(n)) : try! Data("x".utf8).write(to: dir.appendingPathComponent(n)) }
        if let card { try! JSONSerialization.data(withJSONObject: ["discard": [], "card": card]).write(to: dir.appendingPathComponent("upload.json")) }
        try! FileManager.default.createDirectory(at: support.appendingPathComponent("Outbox"), withIntermediateDirectories: true)   // 有寄件匣了：草稿不會自己放進去
    }
    /// 寄件匣裡放一張（record.json 照 OutboxRecord）
    private func card(_ id: String, _ more: [String: Any] = [:]) {
        let dir = support.appendingPathComponent("Outbox/" + id)
        picture(dir.appendingPathComponent("front.jpg"))
        try! Data("x".utf8).write(to: dir.appendingPathComponent("front_sweep.mov"))
        var j: [String: Any] = ["id": id, "created": Date().timeIntervalSinceReferenceDate, "files": ["front": "front.jpg", "front_sweep": "front_sweep.mov"],
                                "metaSent": false, "startAsked": false, "macStep": "", "restarted": false]
        j.merge(more) { $1 }
        try! JSONSerialization.data(withJSONObject: j).write(to: dir.appendingPathComponent("record.json"))
    }
    private func onMac(_ id: String, _ state: String, problem: String? = nil) {
        var j: [String: Any] = ["mac": state, "metaSent": true, "startAsked": true, "scan": ["base": mac.base, "id": id, "sent": ["front", "front_sweep"]]]
        if let problem { j["problem"] = ["text": problem, "rejected": false] }
        card(id, j)
    }
    /// 假的首頁照舊，其他請求照 answer
    private func mac(_ answer: @escaping (String) -> FakeMac.Answer?) {
        mac.fault { _, path in path == "/" ? .page(TapTests.home) : answer(path) }
    }
    /// 640 × 480、30fps、1 秒的影片：app 會說畫質太低，停下來問。720p 以上、60fps 的只差秒數（1 秒 = 錄到一半停掉）
    private func smallVideo(_ url: URL, width: Int = 640, height: Int = 480, fps: Int32 = 30, seconds: Int = 1) {
        try! FileManager.default.createDirectory(at: url.deletingLastPathComponent(), withIntermediateDirectories: true)
        try? FileManager.default.removeItem(at: url)
        let writer = try! AVAssetWriter(outputURL: url, fileType: .mov)
        let input = AVAssetWriterInput(mediaType: .video, outputSettings: [AVVideoCodecKey: AVVideoCodecType.h264, AVVideoWidthKey: width, AVVideoHeightKey: height])
        let frames = AVAssetWriterInputPixelBufferAdaptor(assetWriterInput: input, sourcePixelBufferAttributes: nil)
        writer.add(input)
        XCTAssertTrue(writer.startWriting())
        writer.startSession(atSourceTime: .zero)
        for i in 0..<Int(fps) * seconds {
            var pixels: CVPixelBuffer?
            CVPixelBufferCreate(nil, width, height, kCVPixelFormatType_32BGRA, nil, &pixels)
            while !input.isReadyForMoreMediaData { usleep(5000) }
            frames.append(pixels!, withPresentationTime: CMTime(value: CMTimeValue(i), timescale: fps))
        }
        input.markAsFinished()
        let done = expectation(description: "影片")
        writer.finishWriting { done.fulfill() }
        wait(for: [done], timeout: 20)
    }

    // MARK: 拍攝畫面

    /// 替身真的蓋到上面那一列（比看板大）：不然下面的測試測不到「被蓋住」
    func testStandInCoversTopBar() {
        eachPreview {
            let preview = app.descendants(matching: .any)["cameraPreview"].firstMatch
            see(preview)
            XCTAssertLessThan(preview.frame.minY, back.frame.minY)
            XCTAssertGreaterThan(preview.frame.width, app.frame.width)
        }
    }

    func testBack() {
        eachPreview {
            tap(back)
            gone(back)
            see(text("假的首頁"))
        }
    }

    func testGear() {
        eachPreview {
            tap(app.buttons["設定"])
            see(app.navigationBars["設定"])
            tap(app.navigationBars["設定"].buttons["完成"])
            gone(app.navigationBars["設定"])
            see(back)
        }
    }

    func testStepRail() {
        capture("front", TapTests.photo)
        // 每一格都從有預覽的步驟點過去，照片和影片的步驟輪流
        for i in [1, 0, 3, 2, 4] {
            tap(rail(TapTests.steps[i]))
            at(TapTests.steps[i])
        }
        see(app.buttons["上傳並分析"])
        capture("back_sweep", TapTests.video)
        for i in [2, 1, 4, 3, 0] {
            tap(rail(TapTests.steps[i]))
            at(TapTests.steps[i])
        }
    }

    func testChip() {
        card("w1")
        mac { _ in .drop }
        eachPreview {
            tap(button("連不上 Mac · 等上傳 1"))
            see(app.staticTexts["背景上傳"])
            tap(app.buttons["關閉"])
            gone(app.staticTexts["背景上傳"])
            see(back)
        }
    }

    func testLibraryAndSkip() {
        eachPreview {
            tap(app.buttons["相簿"])
            let close = app.buttons.matching(NSPredicate(format: "label IN {'Cancel', '取消', 'Close', '關閉'}")).firstMatch
            see(close)
            sleep(1)                                       // 相簿是另一個行程：剛滑上來時點了會漏掉
            tap(close)
            gone(close)
        }
        capture("front", TapTests.photo)
        for i in 0..<4 {
            tap(app.buttons["略過"])
            at(TapTests.steps[i + 1])
        }
        see(text("還缺 4 步"))
    }

    func testShutterAndSlab() {
        capture("front", TapTests.photo)
        let slab = app.buttons["卡片在評級盒裡"]
        tap(slab)
        XCTAssertEqual(slab.value as? String, "是")
        tap(app.buttons["拍照"])
        see(text("沒拍成功：相機現在沒有在跑"))              // 替身沒有相機：按得到就會說沒拍成
        capture("front_sweep", TapTests.video)
        tap(app.buttons["開始錄影"])
        see(text("沒拍成功：相機現在沒有在跑"))
    }

    /// 拍得不好停下來時的兩顆，和檔案太大時的「略過」
    func testProblemButtons() {
        let shots = data.appendingPathComponent("Documents/debugShots")
        smallVideo(shots.appendingPathComponent("1-front_sweep.mov"))
        smallVideo(shots.appendingPathComponent("2-front_sweep.mov"))
        capture("front_sweep", TapTests.video, "-debugShots", "YES")
        tap(app.buttons["重拍"])                           // 重拍 → 替身馬上又「拍」了第二段
        let taken = expectation(for: NSPredicate { _, _ in !FileManager.default.fileExists(atPath: shots.appendingPathComponent("2-front_sweep.mov").path) }, evaluatedWith: nil)
        wait(for: [taken], timeout: 10)
        tap(app.buttons["還是用這張"])
        at("背面照")
        let big = shots.appendingPathComponent("3-back_sweep.mov")
        FileManager.default.createFile(atPath: big.path, contents: nil)
        try! FileHandle(forWritingTo: big).truncate(atOffset: 401 * 1_048_576)
        tap(rail("背面掃光"))
        see(text("檔案太大"))
        tap(app.buttons["略過"])
        gone(text("檔案太大"))
    }

    /// 手指只點到最上面、最下面那一條（離邊 2 pt）；高度要有 44
    private func tapEdge(_ e: XCUIElement, bottom: Bool, line: UInt = #line) {
        see(e, line: line)
        let f = e.frame
        XCTAssertGreaterThanOrEqual(f.height, 43.9, "\(e)", line: line)
        e.coordinate(withNormalizedOffset: .zero).withOffset(CGVector(dx: f.width / 2, dy: bottom ? f.height - 2 : 2)).tap()
    }
    private func apart(_ all: [XCUIElement], line: UInt = #line) {
        let frames = all.map(\.frame)
        for i in all.indices { for j in 0..<i {
            XCTAssertFalse(frames[i].insetBy(dx: 0.1, dy: 0.1).intersects(frames[j]), "\(all[i]) 和 \(all[j]) 疊在一起", line: line)
        } }
    }

    /// 只有字的按鈕：上緣和下緣都點得到，彼此不重疊
    func testTextButtonEdges() {
        for bottom in [false, true] {
            setUp()
            capture("front", TapTests.photo)
            let slab = app.buttons["卡片在評級盒裡"]
            tapEdge(slab, bottom: bottom)
            XCTAssertEqual(slab.value as? String, "是")
            tapEdge(app.buttons["相簿"], bottom: bottom)
            let close = app.buttons.matching(NSPredicate(format: "label IN {'Cancel', '取消', 'Close', '關閉'}")).firstMatch
            see(close)
            sleep(1)
            tap(close)
            gone(close)
            tapEdge(app.buttons["略過"], bottom: bottom)
            at("正面掃光")
            tapEdge(app.buttons["略過"], bottom: bottom)
            at("背面照")

            capture("front", TapTests.photo, "-debugLive", "YES")
            let far = app.buttons["先調整距離才能拍"], anyway = app.buttons["還是要拍"]
            let shutter = app.buttons.matching(NSPredicate(format: "label IN {'拍照', '先調整距離才能拍'}")).firstMatch
            see(far)
            apart([app.buttons["相簿"], shutter, app.buttons["略過"], anyway, app.buttons["卡片在評級盒裡"]] + TapTests.steps.map(rail))
            gone(far)
            see(far)                                       // 剛變成「太遠」
            tapEdge(anyway, bottom: bottom)
            sleep(1)
            XCTAssertFalse(far.exists)
            usleep(700_000)
            XCTAssertFalse(far.exists)

            setUp()
            draft(["front.jpg", "front_fringe.mov"])
            capture("done", TapTests.photo, "-labFringeScan", "NO")
            see(app.buttons["刪掉"])
            reveal(app.buttons["刪掉"])
            apart([app.buttons["刪掉"], app.buttons["上傳並分析"], app.buttons["全部清掉"]])
            tapEdge(app.buttons["刪掉"], bottom: bottom)
            gone(app.buttons["刪掉"])
            XCTAssertEqual(have(), ["front.jpg"])
            capture("done", TapTests.photo, "-labFringeScan", "YES")
            see(app.buttons["不用了"])
            reveal(app.buttons["不用了"])
            apart([app.buttons["不用了"], app.buttons.matching(NSPredicate(format: "label == '背面'")).firstMatch, app.buttons["上傳並分析"], app.buttons["全部清掉"]])
            tapEdge(app.buttons["不用了"], bottom: bottom)
            gone(app.buttons["不用了"])
        }
    }

    // MARK: 評級盒的勾、螢幕亮著、相機被拿走

    /// 盒子一直在畫面裡（-debugSlab）：自己勾；拿掉以後這張卡不再自己勾回來；下一張從自動開始
    func testSlabTickStaysOff() {
        let slab = app.buttons["卡片在評級盒裡"]
        func becomes(_ v: String, line: UInt = #line) {
            wait(for: [expectation(for: NSPredicate(format: "value == %@", v), evaluatedWith: slab)], timeout: 5)
        }
        draft(["front.jpg", "back.jpg", "front_sweep.mov"])
        capture("front", TapTests.photo, "-debugSlab", "YES")
        becomes("是")
        tap(slab)
        sleep(2)
        XCTAssertEqual(slab.value as? String, "不是")
        tap(rail("背面照"))                                // 同一張卡的另一面
        at("背面照")
        sleep(1)
        XCTAssertEqual(slab.value as? String, "不是")
        tap(rail("背面掃光"))
        tap(app.buttons["略過"])                           // 四步都有了：放進寄件匣，換下一張
        see(text("這張已放到背景上傳"))
        at("正面照")
        becomes("是")
    }

    /// 自己勾的也只算這一張：下一張、全部清掉以後都回到沒勾
    func testSlabTickResets() {
        let slab = app.buttons["卡片在評級盒裡"]
        draft(["front.jpg", "back.jpg", "front_sweep.mov"])
        capture("front", TapTests.photo)
        tap(slab)
        XCTAssertEqual(slab.value as? String, "是")
        tap(rail("背面掃光"))
        tap(app.buttons["略過"])
        at("正面照")
        sleep(1)
        XCTAssertEqual(slab.value as? String, "不是")
        tap(slab)
        tap(back)
        gone(back)
        tap(app.buttons["掃描"])
        see(slab)
        XCTAssertEqual(slab.value as? String, "不是")
        setUp()
        draft(["front.jpg"])
        capture("front", TapTests.photo)
        tap(slab)
        tap(rail("完成"))
        reveal(app.buttons["全部清掉"])
        tap(app.buttons["全部清掉"])
        see(app.staticTexts["還沒上傳的照片和影片都會刪掉"])
        tap(app.buttons.matching(identifier: "全部清掉").allElementsBoundByIndex.last!)
        at("正面照")
        sleep(1)
        XCTAssertEqual(slab.value as? String, "不是")
    }

    private func awake(_ on: Bool, line: UInt = #line) {
        let file = data.appendingPathComponent("Documents/debugAwake.txt")
        let e = expectation(for: NSPredicate { _, _ in (try? String(contentsOf: file, encoding: .utf8)) == "\(on)" }, evaluatedWith: nil)
        XCTAssertEqual(XCTWaiter.wait(for: [e], timeout: 6), .completed, "螢幕該\(on ? "一直亮著" : "照系統的設定鎖")", line: line)
    }

    /// 拍攝畫面在前面時不自動鎖定，離開就恢復；還有卡沒傳完的那一條照舊
    func testScreenStaysOn() {
        try? FileManager.default.removeItem(at: data.appendingPathComponent("Documents/debugAwake.txt"))
        launch("-debugPreview", "\(TapTests.photo)", "-debugAwake", "YES")
        see(app.buttons["掃描"])
        awake(false)
        tap(app.buttons["掃描"])
        see(back)
        awake(true)
        tap(app.buttons["設定"].firstMatch)
        tap(app.navigationBars["設定"].buttons["完成"])
        gone(app.navigationBars["設定"])
        tap(rail("完成"))
        at("完成")
        awake(true)
        tap(back)
        gone(back)
        awake(false)
        capture("done", TapTests.photo, "-debugAwake", "YES", "-labFringeScan", "YES")
        let side = app.buttons.matching(NSPredicate(format: "label == '正面'")).firstMatch
        reveal(side)
        tap(side)                                          // 條紋掃描蓋上去再關掉，還在拍攝畫面
        tap(app.buttons["關閉"])
        gone(button("開始（3 秒倒數）"))
        awake(true)
        card("w1")
        mac { _ in .drop }
        capture("front", TapTests.photo, "-debugAwake", "YES")
        awake(true)
        tap(back)
        gone(back)
        sleep(1)
        awake(true)                                        // 還有一張在等上傳
    }

    /// iOS 把相機拿走（替身：發和 iOS 一樣的通知）：寫出來、沒有快門；結束後相機再打開
    func testCameraTakenAway() {
        let paused = text("iOS 先把相機停下來了"), preview = app.descendants(matching: .any)["cameraPreview"].firstMatch
        for (step, share, press) in [("front", TapTests.photo, "拍照"), ("front_sweep", TapTests.video, "開始錄影")] {
            capture(step, share)
            see(app.buttons[press])
            notify_post("tcg.debug.interrupt.5")
            see(paused)
            XCTAssertFalse(app.buttons[press].exists)
            tap(rail("背面照"))                            // 換一步還是停著
            at("背面照")
            see(paused)
            XCTAssertFalse(app.buttons["拍照"].exists)
            notify_post("tcg.debug.resume")
            see(app.buttons["拍照"], 25)                   // 模擬器沒有相機，空的 session 要等約 8 秒才算打開
            gone(paused)
            wait(for: [expectation(for: NSPredicate(format: "value == 'running'"), evaluatedWith: preview)], timeout: 5)
        }
        notify_post("tcg.debug.interrupt.3")
        see(text("別的 app 正在用相機"))
        tap(back)
        gone(back)
    }

    /// 相機回來時還有一張在背景上傳：app 還活著，預覽接著跑
    func testCameraBackWithCardInBackground() {
        let preview = app.descendants(matching: .any)["cameraPreview"].firstMatch
        for _ in 0..<2 {
            setUp()
            draft(["front.jpg", "back.jpg", "front_sweep.mov"])
            capture("front", TapTests.photo)
            tap(rail("背面掃光"))
            tap(app.buttons["略過"])
            see(text("這張已放到背景上傳"))
            notify_post("tcg.debug.interrupt.5")
            see(text("iOS 先把相機停下來了"))
            notify_post("tcg.debug.resume")
            sleep(24)                                      // 空的 session 要等約 8 秒才算打開，當掉也是在那之後
            XCTAssertTrue(app.buttons["拍照"].exists, "app 當掉了")      // 不看 app.state：當掉以後它還是說在前面
            XCTAssertEqual(preview.value as? String, "running")
        }
    }

    /// 停著的時候：預覽蓋住、水平儀收起來（不蓋住那句話）、框不是綠的、「還是要拍」按不到
    func testPausedBoard() {
        let paused = text("iOS 先把相機停下來了"), level = text("水平（"), far = app.buttons["先調整距離才能拍"]
        capture("front", TapTests.photo, "-debugLevel", "YES")
        see(level)
        XCTAssertTrue(frameIsGreen())
        notify_post("tcg.debug.interrupt.5")
        see(paused)
        XCTAssertFalse(level.exists)
        XCTAssertFalse(frameIsGreen())
        let label = app.staticTexts["卡片（不是盒子）四個邊貼齊這個框"].frame
        XCTAssertGreaterThan(pixel(label.midX, label.midY - 50)[2], 25, "停下來那一刻的畫面沒有蓋住")      // 框裡面：預覽是黑的，蓋住是 (29,32,37)
        capture("front", TapTests.photo, "-debugLive", "YES")
        see(far)
        gone(far)
        see(far)                                           // 剛變成「太遠」：這時候停下來
        XCTAssertTrue(anywayShows())
        notify_post("tcg.debug.interrupt.5")
        see(paused)
        sleep(1)
        XCTAssertFalse(anywayShows())
    }
    /// 「還是要拍」看不看得到（看得到才按得到）。看畫面：它看不見的時候也還在樹裡，isHittable 則一直是 false
    private func anywayShows() -> Bool {
        let f = app.buttons["還是要拍"].frame, shot = app.screenshot().image.cgImage!, scale = CGFloat(shot.width) / app.frame.width
        let cut = shot.cropping(to: CGRect(x: f.minX * scale, y: f.minY * scale, width: f.width * scale, height: 24 * scale))!
        var p = [UInt8](repeating: 0, count: cut.width * cut.height)
        CGContext(data: &p, width: cut.width, height: cut.height, bitsPerComponent: 8, bytesPerRow: cut.width, space: CGColorSpaceCreateDeviceGray(), bitmapInfo: 0)!
            .draw(cut, in: CGRect(x: 0, y: 0, width: cut.width, height: cut.height))
        return p.max()! > 120                              // 底色約 32，字約 180
    }
    /// 框下面那行字左邊的底色（和框同一個顏色）是綠的還是黃的
    private func frameIsGreen() -> Bool {
        let label = app.staticTexts["卡片（不是盒子）四個邊貼齊這個框"].frame, p = pixel(label.minX - 4, label.midY)
        XCTAssertGreaterThan(p[1], 120, "沒取到那條底色：\(p)")      // 綠 (95,199,146)、黃 (242,178,51)
        return p[0] < 170
    }
    private func pixel(_ x: CGFloat, _ y: CGFloat) -> [UInt8] {
        let shot = app.screenshot().image.cgImage!, scale = CGFloat(shot.width) / app.frame.width, one = CGRect(x: 0, y: 0, width: 1, height: 1)
        var p = [UInt8](repeating: 0, count: 4)
        CGContext(data: &p, width: 1, height: 1, bitsPerComponent: 8, bytesPerRow: 4, space: CGColorSpace(name: CGColorSpace.sRGB)!,
                  bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue)!.draw(shot.cropping(to: one.offsetBy(dx: x * scale, dy: y * scale))!, in: one)
        return p
    }

    /// 切到背景也會收到同一個通知：不說話、快門還在，回來相機接著跑
    func testBackgroundStaysSilent() {
        let preview = app.descendants(matching: .any)["cameraPreview"].firstMatch
        capture("front", TapTests.photo)
        see(app.buttons["拍照"])
        notify_post("tcg.debug.interrupt.1")
        sleep(2)
        XCTAssertFalse(text("相機停下來").exists)
        XCTAssertTrue(app.buttons["拍照"].exists)
        XCTAssertEqual(preview.value as? String, "stopped")
        notify_post("tcg.debug.resume")
        wait(for: [expectation(for: NSPredicate(format: "value == 'running'"), evaluatedWith: preview)], timeout: 5)
        XCTAssertTrue(app.buttons["拍照"].exists)
    }

    // MARK: 相機照手機上的順序開（-debugRealOrder：先跑起來才說好了），一邊有大檔案在傳

    private var starts: Int { cameraLog.filter { $0 == "start" }.count }
    private var cameraLog: [String] {
        ((try? String(contentsOf: data.appendingPathComponent("Documents/debugCamera.txt"), encoding: .utf8)) ?? "").split(separator: "\n").map(String.init)
    }
    /// 寄件匣裡放一張 60 MB 的，假 Mac 慢慢收（一兩分鐘）：進度一直在跳
    private func bigUpload() {
        card("big")
        try! FileHandle(forWritingTo: support.appendingPathComponent("Outbox/big/front_sweep.mov")).truncate(atOffset: 60 * 1_048_576)
        mac.pace = 60_000
    }
    private func realOrder(_ step: String, _ more: String...) {
        try? FileManager.default.removeItem(at: data.appendingPathComponent("Documents/debugCamera.txt"))
        app.launchArguments = ["-serverAddress", mac.base, "-debugCapture", step, "-debugPreview", "\(TapTests.photo)", "-debugRealOrder", "YES"] + more
        app.launch()
        see(back)
    }
    /// 快門出來了、預覽接著跑的 session（空的 session 一次要約 8 秒；當掉的話這裡就看不到）
    private func cameraOn(_ seconds: Double = 40, line: UInt = #line) {
        see(app.buttons.matching(NSPredicate(format: "label IN {'拍照', '開始錄影'}")).firstMatch, seconds, line: line)
        let preview = app.descendants(matching: .any)["cameraPreview"].firstMatch
        see(preview, 3, line: line)
        XCTAssertEqual(preview.value as? String, "running", line: line)
        XCTAssertGreaterThan(preview.frame.width, app.frame.width, line: line)
    }

    /// 打開拍攝畫面、等相機好、返回
    func testOpenCloseWhileUploading() {
        bigUpload()
        realOrder("front")
        for i in 0..<5 {
            if i > 0 { tap(app.buttons["掃描"]) }
            cameraOn()
            tap(back)
            gone(back)
        }
    }

    /// 步驟列連著點，不等相機好
    func testQuickStepsWhileUploading() {
        bigUpload()
        realOrder("front")
        cameraOn()
        for burst in [[1, 0, 3], [2, 1, 0, 3], [0, 1, 2]] {
            for i in burst { rail(TapTests.steps[i]).coordinate(withNormalizedOffset: CGVector(dx: 0.5, dy: 0.5)).tap() }
            at(TapTests.steps[burst.last!])
            cameraOn(90)
        }
    }

    /// 連點幾步，快門一出來就按：中間那幾步不用一個一個開完，馬上拍得到
    func testShutterAfterQuickSteps() {
        picture(data.appendingPathComponent("Documents/debugTake.jpg"))
        realOrder("front", "-debugTake", "1")
        cameraOn()
        for i in [1, 0, 1, 0, 1, 2] { rail(TapTests.steps[i]).coordinate(withNormalizedOffset: CGVector(dx: 0.5, dy: 0.5)).tap() }
        at("背面照")
        see(app.buttons["拍照"], 100)
        tap(app.buttons["拍照"])
        let kept = expectation(for: NSPredicate { _, _ in self.have() == ["back.jpg"] }, evaluatedWith: nil)
        wait(for: [kept], timeout: 15)
    }

    /// 相機一直沒有反應（-debugStuck）：說怎麼辦，不是一直轉；後來好了就把那句話收掉
    func testStuckCameraSaysSo() {
        let stuck = text("相機一直沒有反應")
        realOrder("front", "-debugStuck", "25")
        see(stuck, 22)
        cameraOn(60)
        XCTAssertFalse(stuck.exists)
    }

    /// 四步拍完一張再一張，前面的還在傳；最後每一張都到 Mac
    func testCardsWhileUploading() {
        bigUpload()
        picture(data.appendingPathComponent("Documents/debugTake.jpg"))
        smallVideo(data.appendingPathComponent("Documents/debugTake.mov"), width: 1080, height: 1920, fps: 60, seconds: 5)
        realOrder("front", "-debugTake", "1")
        for _ in 0..<2 {
            for (i, press) in ["拍照", "開始錄影", "拍照", "開始錄影"].enumerated() {
                at(TapTests.steps[i])
                cameraOn()
                tap(app.buttons[press])
                at(TapTests.steps[(i + 1) % 4])
            }
        }
        cameraOn()
        let all = expectation(for: NSPredicate { _, _ in self.mac.count("POST scan/start") >= 3 }, evaluatedWith: nil)
        wait(for: [all], timeout: 180)
    }

    /// 手機沒認出卡片（第 30 輪）：說一句，照樣走到下一步、照樣傳；認得的不說
    func testUnseenCardHint() {
        let hint = text("手機沒認出卡片，Mac 會再找一次")
        picture(data.appendingPathComponent("Documents/debugTake.jpg"))
        capture("front", TapTests.photo, "-debugTake", "1", "-debugUnseen", "YES")
        tap(app.buttons["拍照"])
        see(hint)
        add(XCTAttachment(screenshot: app.screenshot()))
        at("正面掃光")
        gone(hint)
        app.terminate()
        draft(["front_sweep.mov", "back_sweep.mov"])
        capture("back", TapTests.photo, "-debugTake", "1", "-debugUnseen", "YES")         // 最後拍的是照片：馬上換下一張，那一句接在一起說
        tap(app.buttons["拍照"])
        see(text("手機沒認出卡片，Mac 會再找一次\n這張已放到背景上傳"))
        at("正面照")
        tap(app.buttons["拍照"])
        see(hint)
        capture("front", TapTests.photo, "-debugTake", "1")
        tap(app.buttons["拍照"])
        at("正面掃光")
        XCTAssertFalse(hint.exists)
    }

    /// 一張剛放到背景，相機馬上為下一張重開：每次換卡都是這樣，「已放到背景」那一行、上傳的進度都在變
    func testNextCardAsCameraRestarts() {
        for _ in 0..<2 {
            setUp()
            draft(["front.jpg", "back.jpg", "front_sweep.mov"])
            realOrder("back_sweep")
            tap(app.buttons["略過"])                       // 不等相機好
            see(text("這張已放到背景上傳"))
            sleep(24)                                      // 前一步和這一步各要約 8 秒才跑起來，當掉是在那之後
            cameraOn()
        }
    }

    /// 前一張 Mac 正在算（每 3 秒回報一次，上面那一條一直在更新），這一張放到背景、相機為下一張重開。
    /// 預覽等相機跑起來才接的那一版，在這裡會當掉（SwiftUI 更新到一半又重排：AttributeGraph precondition failure）
    func testNextCardWhileMacWorks() {
        for _ in 0..<2 {
            setUp()
            onMac("q1", "queued")
            var n = 0
            mac { path in
                guard path.contains("/api/scan/q1") else { return nil }
                n += 1
                return .json(200, ["state": "running", "phase": "running", "step": "第 \(n) 步"])
            }
            draft(["front.jpg", "back.jpg", "front_sweep.mov"])
            realOrder("back_sweep")
            cameraOn(60)
            tap(app.buttons["略過"])
            see(text("這張已放到背景上傳"), 60)
            sleep(24)
            cameraOn()
        }
    }

    /// 傳到一半打開設定再關掉
    func testSettingsWhileUploading() {
        bigUpload()
        realOrder("front")
        cameraOn()
        for _ in 0..<5 {
            tap(app.buttons.matching(identifier: "設定").allElementsBoundByIndex.first { $0.frame.maxY < self.back.frame.maxY + 5 }!)
            tap(app.navigationBars["設定"].buttons["完成"])
            gone(app.navigationBars["設定"])
            cameraOn()
        }
    }

    /// 相機回來的同時換一步：預覽還是接在同一個 session 上
    func testStepChangeAsCameraComesBack() {
        bigUpload()
        realOrder("front")
        cameraOn()
        for i in [2, 1] {
            notify_post("tcg.debug.interrupt.5")
            see(text("iOS 先把相機停下來了"))
            rail(TapTests.steps[i]).coordinate(withNormalizedOffset: CGVector(dx: 0.5, dy: 0.5)).tap()
            notify_post("tcg.debug.resume")
            at(TapTests.steps[i])
            cameraOn()
        }
    }

    /// 返回以後馬上再打開：相機照樣打開（舊畫面比較晚才關，不能把新的關掉）；上一次按的那一張拍好了才決定從哪一步開始
    func testReopenAtOnce() {
        picture(data.appendingPathComponent("Documents/debugTake.jpg"))
        realOrder("front", "-debugTake", "4")
        for _ in 0..<3 {
            tap(back)
            tap(app.buttons["掃描"])
            cameraOn()
        }
        tap(app.buttons["拍照"])
        tap(back)
        tap(app.buttons["掃描"])
        see(text("還缺 3 步"), 20)
        XCTAssertEqual(have(), ["front.jpg"])
        setUp()
        draft(["front.jpg", "front_sweep.mov", "back_sweep.mov"])
        let sent = mac.count("POST scan/start")
        realOrder("back", "-debugTake", "4")
        cameraOn()
        tap(app.buttons["拍照"])
        tap(back)
        tap(app.buttons["掃描"])
        let all = expectation(for: NSPredicate { _, _ in self.mac.count("POST scan/start") == sent + 1 }, evaluatedWith: nil)
        wait(for: [all], timeout: 20)
        at("正面照")
        cameraOn()
    }

    /// 按了快門就返回：那一張照樣存起來、最後一張照樣送出去，相機不會在沒有畫面的時候又打開
    func testBackWhileTakingPhoto() {
        picture(data.appendingPathComponent("Documents/debugTake.jpg"))
        for (i, wait) in [0.2, 1, 2].enumerated() {
            setUp()
            if i == 2 { draft(["front.jpg", "front_sweep.mov", "back_sweep.mov"]) }          // 剩最後一張
            let sent = mac.count("POST scan/start")
            realOrder(i == 2 ? "back" : "front", "-debugTake", "5")
            cameraOn()
            tap(app.buttons["拍照"])
            usleep(useconds_t(wait * 1e6))
            tap(back)
            gone(back)
            let off = expectation(for: NSPredicate { _, _ in self.cameraLog.last == "stop" }, evaluatedWith: nil)
            self.wait(for: [off], timeout: 30)               // 拍完才輪到關；空的 session 關掉也要等
            sleep(8)
            XCTAssertEqual(starts, 1, "畫面關了以後相機又打開")
            XCTAssertEqual(cameraLog.last, "stop")
            XCTAssertEqual(have(), i == 2 ? [] : ["front.jpg"])
            if i == 2 { XCTAssertEqual(mac.count("POST scan/start"), sent + 1) }
        }
    }

    /// 正在跑的相機就是要的那一種：重拍、關掉設定、點同一步都不停、不重設，畫面也不蓋住
    func testSameStepKeepsCamera() {
        realOrder("front")
        cameraOn()
        for _ in 0..<2 {
            tap(app.buttons.matching(identifier: "設定").allElementsBoundByIndex.first { $0.frame.maxY < self.back.frame.maxY + 5 }!)
            tap(app.navigationBars["設定"].buttons["完成"])
            gone(app.navigationBars["設定"])
            cameraOn(2)
        }
        tap(rail("正面照"))
        cameraOn(1)
        tap(rail("背面照"))                                // 都是照片
        at("背面照")
        cameraOn(1)
        XCTAssertEqual(cameraLog, ["start", "reuse", "reuse", "reuse", "reuse"])
    }

    /// 拍好一張：停在看板上的時候就先開下一步的相機，中間不多關一次；最後一張也是。拍得不好要重拍的，相機一直開著
    func testNextCameraOpensEarly() {
        picture(data.appendingPathComponent("Documents/debugTake.jpg"))
        smallVideo(data.appendingPathComponent("Documents/debugTake.mov"), width: 1080, height: 1920, fps: 60, seconds: 5)
        draft(["back.jpg"])
        realOrder("front", "-debugTake", "1")
        cameraOn()
        tap(app.buttons["拍照"])
        at("正面掃光")
        cameraOn()
        XCTAssertEqual(cameraLog, ["start", "start", "reuse"])     // 換到這一步的時候已經在開了，沒有先關一次
        tap(app.buttons["開始錄影"])
        at("背面掃光")                                     // 下一個還沒有的也是影片：接著用
        cameraOn(3)
        XCTAssertEqual(cameraLog, ["start", "start", "reuse", "reuse", "reuse"])
        tap(rail("完成"))
        at("完成")
        let off = expectation(for: NSPredicate { _, _ in self.cameraLog.last == "stop" }, evaluatedWith: nil)
        wait(for: [off], timeout: 15)
    }

    /// 完成頁把相機停了再回來拍：還沒跑起來以前蓋住、沒有快門（不能照停以前的樣子說好了）
    func testStoppedCameraIsNotReady() {
        realOrder("front")
        cameraOn()
        tap(rail("完成"))
        let off = expectation(for: NSPredicate { _, _ in self.cameraLog.last == "stop" }, evaluatedWith: nil)
        wait(for: [off], timeout: 15)
        tap(rail("正面照"))
        see(text("相機啟動中"), 3)
        XCTAssertFalse(app.buttons["拍照"].exists)
        cameraOn()
        XCTAssertEqual(cameraLog, ["start", "stop", "start"])
    }

    /// 相機還在開第一步，就換一步、返回：排在後面的那一次不開了，直接關
    func testQueuedStartIsDroppedOnClose() {
        realOrder("front")
        tap(rail("正面掃光"))
        at("正面掃光")
        tap(back)
        gone(back)
        let off = expectation(for: NSPredicate { _, _ in self.cameraLog.last == "stop" }, evaluatedWith: nil)
        wait(for: [off], timeout: 40)
        XCTAssertEqual(starts, 1, "\(cameraLog)")
    }

    // MARK: 拍到一半（-debugTake：按下去幾秒以後才拿到檔案，和真的一樣）

    private func have(_ dir: String = "Draft") -> [String] {
        ((try? FileManager.default.subpathsOfDirectory(atPath: support.appendingPathComponent(dir).path)) ?? []).filter { $0.hasSuffix(".jpg") || $0.hasSuffix(".mov") }.sorted()
    }

    /// 還在拍的時候點別的步驟：不會換過去，檔案放在拍的那一格
    func testRailWhileTaking() {
        picture(data.appendingPathComponent("Documents/debugTake.jpg"))
        smallVideo(data.appendingPathComponent("Documents/debugTake.mov"))
        for other in ["背面照", "完成"] {
            setUp()
            capture("front", TapTests.photo, "-debugTake", "4")
            tap(app.buttons["拍照"])
            tap(rail(other))
            at("正面掃光")
            XCTAssertEqual(have(), ["front.jpg"])
        }
        setUp()
        capture("front_sweep", TapTests.video, "-debugTake", "4")
        tap(app.buttons["開始錄影"])
        see(app.buttons["停止錄影"])
        XCTAssertFalse(app.buttons["設定"].isEnabled)          // 關掉設定時相機會重開，錄到一半會斷
        tap(rail("背面照"))
        see(app.buttons["重拍"])
        at("正面掃光")
        XCTAssertEqual(have(), ["front_sweep.mov"])
        XCTAssertTrue(app.buttons["設定"].isEnabled)
    }

    /// 開始錄以後相機一直沒有回報：10 秒後說沒錄成，按鈕都回來
    func testRecordingNeverEnds() {
        capture("front_sweep", TapTests.video, "-debugLostMovie", "YES")
        tap(app.buttons["開始錄影"])
        sleep(1)
        XCTAssertFalse(app.buttons["設定"].isEnabled)
        see(text("沒拍成功：相機沒有交出影片"), 15)
        XCTAssertTrue(app.buttons["開始錄影"].isEnabled)
        XCTAssertTrue(app.buttons["設定"].isEnabled)
    }

    /// 錄到一半相機的系統服務重開（替身）：馬上說沒錄成，不用等 10 秒
    func testRecordingWhenCameraResets() {
        capture("front_sweep", TapTests.video, "-debugLostMovie", "YES")
        tap(app.buttons["開始錄影"])
        sleep(1)
        notify_post("tcg.debug.error")
        see(text("沒拍成功：錄到一半相機出錯了"), 5)
        XCTAssertTrue(app.buttons["開始錄影"].isEnabled)
        XCTAssertTrue(app.buttons["設定"].isEnabled)
    }

    /// 已經說沒錄成了，「開始錄了」的回報才到：不能留一顆按了沒反應的「停止錄影」
    func testRecordingStartsLate() {
        realOrder("front_sweep", "-debugLostMovie", "YES")
        cameraOn()                                         // 先真的跑起來：不然出錯以後重開要約 8 秒，回報排在後面
        tap(app.buttons["開始錄影"])
        sleep(1)
        notify_post("tcg.debug.error")
        see(text("沒拍成功：錄到一半相機出錯了"), 5)
        notify_post("tcg.debug.latestart")
        sleep(2)
        XCTAssertFalse(app.buttons["停止錄影"].exists)
        XCTAssertTrue(app.buttons["開始錄影"].isEnabled)
    }

    /// 首頁多一個「再掃」收藏裡 abc 的連結；連不上別的
    private func homeWithCard() {
        mac.fault { _, path in path == "/" ? .page(TapTests.home + "<p style='margin-top:40px'><a href='tcggrader://capture?card=abc'>再掃那張</a></p>") : .drop }
    }

    /// 新的一張按了快門就返回，再從收藏裡的 abc 打開：先問。那一張照片只會是新的那一張的，不會變成 abc 的正面
    func testOtherCardWhileTaking() {
        picture(data.appendingPathComponent("Documents/debugTake.jpg"))
        for clear in [true, false] {
            setUp()
            homeWithCard()
            launch("-debugPreview", "\(TapTests.photo)", "-debugTake", "8")
            tap(app.links["網頁的掃描"])
            tap(app.buttons["拍照"])
            tap(back)
            gone(back)
            tap(app.links["再掃那張"])
            see(text("還有一張沒傳完的"))
            tap(app.buttons[clear ? "清掉重來" : "先傳那張"])
            see(back)
            see(text(clear ? "再掃一次這張卡" : "掃描一張卡"))
            sleep(10)
            at(clear ? "正面照" : "完成")
            XCTAssertEqual(have(), clear ? [] : ["front.jpg"])
            XCTAssertEqual(leftInTemp(), [])
        }
    }

    /// 四格都有、重拍正面就返回再打開：重拍的還沒好以前不能上傳、不能清掉。傳出去的是新的那一張，下一張卡是空的
    func testUploadWhileTaking() {
        let new = data.appendingPathComponent("Documents/debugTake.jpg")
        homeWithCard()
        draft(["front.jpg", "back.jpg"])
        let v = support.appendingPathComponent("Draft/front_sweep.mov")
        smallVideo(v, width: 1080, height: 1920, fps: 60, seconds: 5)
        try! FileManager.default.copyItem(at: v, to: support.appendingPathComponent("Draft/back_sweep.mov"))
        try! UIGraphicsImageRenderer(size: CGSize(width: 300, height: 400)).jpegData(withCompressionQuality: 0.8) { c in
            UIColor.blue.setFill(); c.fill(CGRect(x: 0, y: 0, width: 300, height: 400))
        }.write(to: new)
        capture("done", TapTests.photo, "-debugTake", "10")
        tap(rail("正面照"))
        tap(app.buttons["拍照"])
        tap(back)
        gone(back)
        tap(app.links["網頁的掃描"])
        let upload = app.buttons["上傳並分析"]
        see(upload)
        XCTAssertFalse(upload.isEnabled)
        XCTAssertFalse(app.buttons["全部清掉"].isEnabled)
        tap(upload)
        XCTAssertEqual(have("Outbox"), [])
        let sent = expectation(for: NSPredicate { _, _ in self.have("Outbox").count == 4 }, evaluatedWith: nil)
        wait(for: [sent], timeout: 20)
        at("正面照")
        XCTAssertEqual(have(), [])
        let front = have("Outbox").first { $0.hasSuffix("/front.jpg") }!
        XCTAssertEqual(try! Data(contentsOf: support.appendingPathComponent("Outbox/" + front)), try! Data(contentsOf: new))
    }

    /// 上一次按的還在拍就再打開：完成頁的四格先不能點（拍好以後會跳走），好了就能點
    func testTilesWhileTaking() {
        picture(data.appendingPathComponent("Documents/debugTake.jpg"))
        homeWithCard()
        draft(["front.jpg"])
        capture("done", TapTests.photo, "-debugTake", "8")
        tap(rail("正面照"))
        tap(app.buttons["拍照"])
        tap(back)
        gone(back)
        tap(app.links["網頁的掃描"])
        see(app.buttons["上傳並分析"])
        let spot = button("背面照片").coordinate(withNormalizedOffset: CGVector(dx: 0.5, dy: 0.5))
        spot.tap()
        sleep(1)
        XCTAssertTrue(app.buttons["上傳並分析"].exists)
        sleep(9)
        at("完成")
        spot.tap()
        at("背面照")
    }

    /// 相簿的檔案一直讀不完（-debugSlowAlbum）：可以取消、可以返回；晚到的檔案不放進草稿、也不留在暫存資料夾
    func testSlowAlbumCanBeCancelled() {
        capture("front", TapTests.photo, "-debugSlowAlbum", "8")
        let stop = app.buttons["取消讀取"], album = app.buttons["相簿"]
        pickPhoto()
        see(stop)
        XCTAssertFalse(app.buttons["拍照"].isEnabled)
        tap(stop)
        see(album)
        XCTAssertTrue(app.buttons["拍照"].isEnabled)
        tap(rail("背面照"))
        at("背面照")
        sleep(10)
        at("背面照")
        XCTAssertEqual(draftPhotos(), [])
        XCTAssertEqual(leftInTemp(), [])
        pickPhoto()                                        // 不取消：照樣收得到
        see(stop)
        let kept = expectation(for: NSPredicate { _, _ in self.draftPhotos().count == 1 }, evaluatedWith: nil)
        wait(for: [kept], timeout: 20)
        see(album, 20)
        try? FileManager.default.removeItem(at: support.appendingPathComponent("Draft"))
        capture("front", TapTests.photo, "-debugSlowAlbum", "8")
        pickPhoto()
        see(stop)
        tap(back)                                          // 讀到一半返回
        gone(back)
        sleep(10)
        XCTAssertEqual(draftPhotos(), [])
        XCTAssertEqual(leftInTemp(), [])
    }
    private func pickPhoto() {
        tap(app.buttons["相簿"])
        let photo = app.images.matching(NSPredicate(format: "identifier BEGINSWITH 'PXGGridLayout'")).firstMatch
        see(photo, 20)
        sleep(1)                                           // 相簿是另一個行程：剛滑上來時點了會漏掉
        photo.tap()
    }
    private func draftPhotos() -> [String] {
        ((try? FileManager.default.contentsOfDirectory(atPath: support.appendingPathComponent("Draft").path)) ?? []).filter { !$0.hasSuffix(".json") }
    }
    private var temp: URL { data.appendingPathComponent("tmp") }
    private func leftInTemp() -> [String] {
        ((try? FileManager.default.contentsOfDirectory(atPath: temp.path)) ?? []).filter { UUID(uuidString: ($0 as NSString).deletingPathExtension) != nil }
    }

    /// 拍到一半被關掉留下的暫存檔：下次打開就清掉；別的檔案、草稿、等著傳的那一張都還在
    func testLaunchClearsLeftovers() {
        draft(["front.jpg"])
        card("w1")
        mac { _ in .drop }
        let other = temp.appendingPathComponent("keep.txt")
        for url in [other, temp.appendingPathComponent(UUID().uuidString + ".heic"), temp.appendingPathComponent(UUID().uuidString + ".mov")] { try! Data("x".utf8).write(to: url) }
        launch()
        see(button("連不上 Mac · 等上傳 1"))
        XCTAssertEqual(leftInTemp(), [])
        XCTAssertTrue(FileManager.default.fileExists(atPath: other.path))
        XCTAssertEqual(have(), ["front.jpg"])
        XCTAssertEqual(have("Outbox"), ["w1/front.jpg", "w1/front_sweep.mov"])
        try? FileManager.default.removeItem(at: other)
    }

    /// 最後一段錄到一半就返回：只有 1 秒的影片不會自己傳出去，留在草稿
    func testBackWhileRecordingLast() {
        draft(["front.jpg", "back.jpg", "front_sweep.mov"])
        smallVideo(data.appendingPathComponent("Documents/debugTake.mov"), width: 1080, height: 1920, fps: 60)
        capture("back_sweep", TapTests.video, "-debugTake", "4")
        tap(app.buttons["開始錄影"])
        see(app.buttons["停止錄影"])
        tap(back)
        gone(back)
        sleep(6)
        XCTAssertEqual(have(), ["back.jpg", "back_sweep.mov", "front.jpg", "front_sweep.mov"])
        XCTAssertEqual(have("Outbox"), [])
    }

    /// 距離的判斷在邊界上跳、按下快門：框和快門都不動；「還是要拍」按得到
    func testNothingMovesWhileLiningUp() {
        picture(data.appendingPathComponent("Documents/debugTake.jpg"))
        capture("front", TapTests.photo, "-debugLive", "YES", "-debugTake", "3")
        let shutter = app.buttons.matching(NSPredicate(format: "label IN {'拍照', '先調整距離才能拍'}")).firstMatch
        let frame = app.staticTexts["卡片（不是盒子）四個邊貼齊這個框"], anyway = app.buttons["還是要拍"], far = app.buttons["先調整距離才能拍"]
        see(frame)
        var places: Set<String> = [], shown: Set<Bool> = []
        func look() { places.insert("\(shutter.frame.minY) \(frame.frame.minY)") }
        for _ in 0..<12 {
            shown.insert(far.exists)
            look()
            usleep(300_000)
        }
        XCTAssertEqual(shown, [true, false])                // 真的有在跳
        gone(far)
        see(far)                                           // 剛變成「太遠」：按「還是要拍」
        tap(anyway)
        sleep(1)
        XCTAssertFalse(far.exists)
        usleep(700_000)
        XCTAssertFalse(far.exists)
        tap(app.buttons["拍照"])
        see(text("對焦中"))
        look()
        XCTAssertEqual(places.count, 1, "\(places)")
    }

    /// 上面那一條出現時，返回鍵靠右邊的地方還是返回
    func testBackBesideChip() {
        card("w1")
        mac { _ in .drop }
        for dx in [0.8, 0.9] {
            capture("front", TapTests.photo)
            see(button("連不上 Mac · 等上傳 1"))
            back.coordinate(withNormalizedOffset: CGVector(dx: dx, dy: 0.5)).tap()
            gone(back)
        }
    }

    // MARK: 完成頁

    /// 有掃光影片、沒有那一面的照片：刪掉那一段就可以傳
    func testSweepWithoutPhoto() {
        draft(["back.jpg", "front_sweep.mov"])
        capture("done", TapTests.photo)
        XCTAssertFalse(app.buttons["上傳並分析"].isEnabled)
        tap(app.buttons["刪掉正面掃光影片"])
        gone(app.buttons["刪掉正面掃光影片"])
        XCTAssertTrue(app.buttons["上傳並分析"].isEnabled)
        XCTAssertEqual(have(), ["back.jpg"])
    }

    func testDonePage() {
        draft(["front.jpg", "back.jpg", "front_sweep.mov", "back_sweep.mov", "front_fringe.mov"])
        capture("done", TapTests.photo, "-labFringeScan", "NO")
        for (tile, step) in [("正面照片", "正面照"), ("正面掃光影片", "正面掃光"), ("背面照片", "背面照"), ("背面掃光影片", "背面掃光")] {
            tap(button(tile))
            at(step)
            tap(rail("完成"))
            at("完成")
        }
        tap(app.buttons["刪掉"])                           // 上一版留下的條紋影片那一行
        gone(app.buttons["刪掉"])
        tap(app.buttons["設定"])
        tap(app.navigationBars["設定"].buttons["完成"])
        gone(app.navigationBars["設定"])
        tap(app.buttons["上傳並分析"])
        at("正面照")
        tap(back)
        gone(back)
    }

    func testDoneClear() {
        draft(["front.jpg"])
        capture("done", TapTests.photo)
        see(app.buttons["全部清掉"])
        reveal(app.buttons["全部清掉"])
        tap(app.buttons["全部清掉"])
        let sure = app.staticTexts["還沒上傳的照片和影片都會刪掉"]
        see(sure)
        let no = app.buttons["先不要"]
        if no.exists { tap(no) } else { app.coordinate(withNormalizedOffset: CGVector(dx: 0.5, dy: 0.2)).tap() }   // 新的 iOS 不畫「取消」那一顆，點外面就是取消
        gone(sure)
        at("完成")
        tap(app.buttons["全部清掉"])
        see(sure)
        tap(app.buttons.matching(identifier: "全部清掉").allElementsBoundByIndex.last!)
        at("正面照")
    }

    func testFringe() {
        draft(["front.jpg"])
        capture("done", TapTests.photo, "-labFringeScan", "YES")
        for side in ["正面", "背面"] {
            let b = app.buttons.matching(NSPredicate(format: "label == %@", side)).firstMatch
            reveal(b)
            tap(b)
            see(button("開始（3 秒倒數）"))
            tap(app.buttons["關閉"])
            gone(button("開始（3 秒倒數）"))
        }
        reveal(app.buttons["不用了"])
        tap(app.buttons["不用了"])
        gone(app.buttons["不用了"])
        capture("done", TapTests.photo, "-labFringeScan", "YES", "-debugFringeStage", "flow")
        let front = app.buttons.matching(NSPredicate(format: "label == '正面'")).firstMatch
        reveal(front)
        tap(front)
        see(text("手機橫拿、螢幕朝下"))                    // 倒數
        sleep(2)
        app.coordinate(withNormalizedOffset: CGVector(dx: 0.5, dy: 0.5)).doubleTap()
        see(text("中止了"))
        tap(app.buttons["重拍"])
        tap(button("開始（3 秒倒數）"))
        gone(button("開始（3 秒倒數）"))
        see(app.buttons["保留"], 25)
        tap(app.buttons["重拍"])
        see(button("開始（3 秒倒數）"))
    }

    /// 錄的時候主執行緒一直很忙：條紋照樣每一格都畫，不會叫他重拍
    func testFringeWhileBusy() {
        try? FileManager.default.removeItem(at: timing)
        draft(["front.jpg"])
        capture("done", TapTests.photo, "-labFringeScan", "YES", "-debugFringeStage", "flow", "-debugBusyMain", "YES")
        let front = app.buttons.matching(NSPredicate(format: "label == '正面'")).firstMatch
        reveal(front)
        tap(front)
        see(app.buttons["保留"], 40)
        let line = log("fringe").last
        XCTAssertEqual(line?["outcome"] as? String, "ok")
        XCTAssertGreaterThan(line?["stripe_frames"] as? Int ?? 0, 450)      // 60 Hz × 8 秒 = 480
        XCTAssertLessThan(line?["stripe_missed"] as? Int ?? 999, 10)
        XCTAssertTrue(log("stall").contains { $0["screen"] as? String == "fringe:recording" })      // 主執行緒真的卡住過
    }

    /// 條紋有畫、影片卻掉格太多：叫他重拍，不會當成好的
    func testFringeLosesFrames() {
        draft(["front.jpg"])
        capture("done", TapTests.photo, "-labFringeScan", "YES", "-debugFringeStage", "flow", "-debugFringeFrames", "200")
        let front = app.buttons.matching(NSPredicate(format: "label == '正面'")).firstMatch
        reveal(front)
        tap(front)
        see(text("8 秒只存到 200 格"), 25)
        XCTAssertFalse(app.buttons["保留"].exists)
    }

    /// 系統字級開到輔助大字：兩顆按鈕還在畫面裡
    func testFringeLargeText() {
        draft(["front.jpg"])
        capture("done", TapTests.photo, "-labFringeScan", "YES", "-UIPreferredContentSizeCategoryName", "UICTContentSizeCategoryAccessibilityXL")
        let front = app.buttons.matching(NSPredicate(format: "label == '正面'")).firstMatch
        reveal(front)
        tap(front)
        see(button("開始（3 秒倒數）"))
        XCTAssertTrue(app.frame.contains(button("開始（3 秒倒數）").frame))
        tap(app.buttons["關閉"])
        gone(button("開始（3 秒倒數）"))
    }

    // MARK: 背景上傳的清單

    /// 還沒傳成的（Mac 關著、Mac 出錯）也可以不要了
    func testListDeletesWaitingCard() {
        card("w1")
        mac { _ in .drop }
        launch()
        tap(button("連不上 Mac · 等上傳 1"))
        tap(app.buttons["刪掉"])
        see(app.staticTexts["刪掉這張卡的照片和影片？"])
        tap(app.buttons.matching(identifier: "刪掉").allElementsBoundByIndex.last!)
        gone(app.staticTexts["背景上傳"])
        XCTAssertEqual(have("Outbox"), [])
    }

    func testListOpensFinishedCard() {
        onMac("d1", "done")
        onMac("f1", "failed", problem: "找不到卡片")
        eachPreview {
            tap(button("沒成功 1"))
            tap(app.buttons.matching(NSPredicate(format: "label CONTAINS '拍的卡' AND label CONTAINS '好了'")).firstMatch)
            gone(app.staticTexts["背景上傳"])
            gone(back)
            see(text("在 #/scan/d1"))
        }
    }

    func testListOnMacCards() {
        onMac("d1", "done")
        onMac("f1", "failed", problem: "找不到卡片")
        onMac("f2", "failed", problem: "沒有算完")
        mac { path in path.contains("/api/scan/f") ? .json(200, ["state": "queued"]) : nil }
        capture("front", TapTests.photo)
        tap(button("沒成功 2"))
        tap(app.buttons.matching(identifier: "拿掉").firstMatch)
        XCTAssertTrue(app.buttons.matching(identifier: "拿掉").element(boundBy: 1).waitForNonExistence(timeout: 5))
        see(app.buttons["拿掉"])
        tap(app.buttons["再試一次"])
        see(text("排隊中"))
        tap(app.buttons["關閉"])
        gone(app.staticTexts["背景上傳"])
    }

    /// 編號（第 30 輪）：每一列都寫幾號，算的那一列只寫一次；關掉 app 再開還在
    func testListShowsNumbers() {
        onMac("q1", "queued")
        onMac("f1", "failed", problem: "找不到卡片")
        card("n1")
        mac { path in
            if path.contains("/api/scan/q1") { return .json(200, ["state": "running", "step": "Nº 66・正面：找傷痕", "doing": "正面：找傷痕", "card": ["id": "c66", "no": 66]]) }
            if path.contains("/api/scan/f1/start") { return .json(200, ["state": "queued", "card": ["id": "c65", "no": 65]]) }
            if path.contains("/api/scan/f1") { return .json(200, ["state": "failed", "error": "又找不到卡片", "card": ["id": "c65", "no": 65]]) }
            if path.hasSuffix("/start") { return .json(200, ["state": "queued", "card": ["id": "c67", "no": 67]]) }
            return nil
        }
        launch("-debugOutboxList", "YES")
        func row(_ no: String, _ state: String) -> XCUIElement { app.buttons.matching(NSPredicate(format: "label CONTAINS %@ AND label CONTAINS %@", no, state)).firstMatch }
        see(row("No 66", "計算中 · 正面：找傷痕"), 20)
        XCTAssertFalse(text("Nº").exists)
        see(row("No 67", "排隊中"), 20)
        tap(app.buttons["再試一次"])
        see(row("No 65", "排隊中"))
        add(XCTAttachment(screenshot: app.screenshot()))
        mac { _ in .drop }
        launch("-debugOutboxList", "YES")
        for no in ["No 65", "No 66", "No 67"] { see(row(no, "拍的卡")) }
    }

    /// 等著傳的那一張，手機裡的檔案不見了：說清楚，螢幕可以鎖
    func testListMissingFile() {
        card("m1")
        try! FileManager.default.removeItem(at: support.appendingPathComponent("Outbox/m1/front.jpg"))
        launch("-debugAwake", "YES")
        tap(button("沒成功 1"))
        see(text("正面照片：手機裡的檔案不見了"))
        awake(false)
        tap(app.buttons["刪掉"])
        see(app.staticTexts["刪掉這張卡的照片和影片？"])
        tap(app.buttons.matching(identifier: "刪掉").allElementsBoundByIndex.last!)
        gone(app.staticTexts["背景上傳"])
    }

    func testListRejectedCards() {
        card("r1")
        mac { $0.hasSuffix("file/front_sweep") ? .json(413, ["error": "影片太大"]) : nil }
        launch()
        tap(button("沒成功 1"))
        tap(app.buttons["不傳這段影片"])
        see(text("排隊中"))
        setUp()
        card("r2")
        mac { $0.hasSuffix("file/front") ? .json(400, ["error": "照片打不開"]) : nil }
        launch()
        tap(button("沒成功 1"))
        let sent = mac.count("POST scan/file/front")
        tap(app.buttons["再試一次"])
        let again = expectation(for: NSPredicate { _, _ in self.mac.count("POST scan/file/front") > sent }, evaluatedWith: nil)
        wait(for: [again], timeout: 10)
        tap(app.buttons["刪掉"])
        see(app.staticTexts["刪掉這張卡的照片和影片？"])
        tap(app.buttons.matching(identifier: "刪掉").allElementsBoundByIndex.last!)
        gone(app.staticTexts["背景上傳"])                  // 刪掉最後一張：沒有東西列了，清單自己關
        tap(app.buttons["掃描"])                           // 後面的畫面還按得動
        see(back)
    }

    // MARK: 首頁

    /// 網頁的 confirm() 會問
    func testWebQuestion() {
        launch()
        for (answer, after) in [("取消", "沒刪"), ("確定", "刪掉了")] {
            tap(app.links["網頁的刪除"])
            see(app.alerts.staticTexts["真的要刪？"])
            tap(app.alerts.buttons[answer])
            see(app.staticTexts[after])
        }
    }

    /// 設定正在滑上來的時候網頁一直問：每一次都有回答，app 不會當掉
    func testWebQuestionWhileSheetMoves() {
        mac.fault { _, path in path == "/" ? .page("""
        <meta name=viewport content="width=device-width"><h2>假的首頁</h2><p><a href="#" onclick="go();return false">問二十次</a></p><p id=n>還沒問</p>
        <script>var k=0,no=0;function go(){location.href='tcggrader://settings';
        for(let i=0;i<20;i++)setTimeout(()=>{if(!confirm('問 '+i))no++;n.textContent='答了 '+(++k)+' 次，取消 '+no},120+30*i)}</script>
        """) : nil }
        launch()
        tap(app.links["問二十次"])
        let bar = app.navigationBars["設定"], all = app.staticTexts["答了 20 次，取消 20"]
        see(bar)
        for _ in 0..<40 where !all.exists {                // 設定停好以後問的會跳出來：一個一個取消
            let no = app.alerts.buttons["取消"]
            if no.waitForExistence(timeout: 1) { no.tap() }
        }
        tap(bar.buttons["完成"])
        gone(bar)
        see(all)
    }

    /// iOS 沒讓問題跳出來（替身 -debugNoAlert）：當成取消，app 不會當掉，網頁還能用
    func testWebQuestionNotShown() {
        launch("-debugNoAlert", "YES")
        tap(app.links["網頁的刪除"])
        see(app.staticTexts["沒刪"])
        tap(app.links["網頁的設定"])
        see(app.navigationBars["設定"])
    }

    /// 長按網頁的圖存到照片：app 不會被 iOS 關掉
    func testSaveWebPicture() {
        let picture = UIGraphicsImageRenderer(size: CGSize(width: 300, height: 400)).pngData { c in
            UIColor.orange.setFill(); c.fill(CGRect(x: 0, y: 0, width: 300, height: 400))
        }.base64EncodedString()
        mac.fault { _, path in path == "/" ? .page("""
        <meta name=viewport content="width=device-width"><h2>假的首頁</h2><img width=250 alt="卡片圖" src="data:image/png;base64,\(picture)">
        <p><a href="#" onclick="n.textContent='還活著';return false">點我</a></p><p id=n></p>
        """) : nil }
        app.resetAuthorizationStatus(for: .photos)
        launch()
        let card = app.images["卡片圖"]
        see(card)
        card.coordinate(withNormalizedOffset: CGVector(dx: 0.5, dy: 0.5)).press(forDuration: 1.5)
        tap(app.buttons["儲存到照片"])
        let ask = XCUIApplication(bundleIdentifier: "com.apple.springboard").alerts.firstMatch      // iOS 問能不能加進照片
        see(ask)
        ask.buttons.element(boundBy: ask.buttons.count - 1).tap()
        tap(app.links["點我"])
        see(text("還活著"))
    }

    /// 匯出 CSV 交給 Safari，首頁還在
    func testWebDownload() {
        mac { $0 == "/api/export.csv" ? .csv("a,b\n1,2\n") : nil }
        launch()
        tap(app.links["匯出"])
        let safari = XCUIApplication(bundleIdentifier: "com.apple.mobilesafari")
        XCTAssertTrue(safari.wait(for: .runningForeground, timeout: 20))
        safari.terminate()
        app.activate()
        see(text("假的首頁"))
    }

    /// Mac 一直不回答：等兩秒就有「掃描」和「設定」可以按
    func testSlowMac() {
        mac.fault { _, _ in Thread.sleep(forTimeInterval: 30); return .drop }
        launch()
        see(text("連線到 Mac"))
        see(app.buttons["掃描"], 5)                        // 還沒放棄（10 秒）以前就有
        XCTAssertTrue(text("連線到 Mac").exists)
        tap(app.buttons["設定"])
        tap(app.navigationBars["設定"].buttons["完成"])
        gone(app.navigationBars["設定"])
        tap(app.buttons["掃描"])
        see(back)
    }

    /// 在拍攝畫面的設定裡改位址：回首頁就用新的
    func testAddressChangedWhileScanning() {
        app.launchArguments = ["-debugPreview", "\(TapTests.photo)"]
        XCTAssertTrue(typeAddress("http://127.0.0.1:18899", from: { self.app.launch(); self.tap(self.app.links["網頁的設定"]) }))
        see(app.staticTexts["連不上 Mac"], 20)
        tap(app.buttons["掃描"])
        see(back)
        XCTAssertTrue(typeAddress(mac.base, from: { self.tap(self.app.buttons.matching(identifier: "設定").allElementsBoundByIndex.first { $0.frame.maxY < self.back.frame.maxY + 5 }!) }))      // 後面的首頁也有一顆「設定」
        tap(back)
        gone(back)
        gone(app.staticTexts["連不上 Mac"])                  // 不看「假的首頁」：舊的那一頁一直在它後面
    }

    private func typeAddress(_ address: String, from open: () -> Void) -> Bool {
        open()
        let field = app.textFields.firstMatch
        see(field)
        field.coordinate(withNormalizedOffset: CGVector(dx: 0.95, dy: 0.5)).tap()
        see(app.keyboards.firstMatch)
        app.typeText(String(repeating: XCUIKeyboardKey.delete.rawValue, count: 40) + address)
        let ok = field.value as? String == address
        tap(app.navigationBars["設定"].buttons["完成"])
        gone(app.navigationBars["設定"])
        return ok
    }

    func testHome() {
        card("w1")
        mac { _ in .drop }
        launch()
        tap(button("連不上 Mac · 等上傳 1"))
        see(app.staticTexts["背景上傳"])
        tap(app.buttons["關閉"])
        gone(app.staticTexts["背景上傳"])
        tap(app.links["網頁的設定"])
        tap(app.navigationBars["設定"].buttons["完成"])
        gone(app.navigationBars["設定"])
        tap(app.links["網頁的掃描"])
        tap(back)
        gone(back)
        tap(app.buttons["掃描"])
        see(back)
    }

    func testUnreachable() {
        mac.fault { _, _ in .drop }
        launch()
        see(app.staticTexts["連不上 Mac"], 20)
        tap(app.buttons["設定"])
        tap(app.navigationBars["設定"].buttons["完成"])
        gone(app.navigationBars["設定"])
        see(app.staticTexts["連不上 Mac"], 20)
        tap(app.buttons["掃描"])
        tap(back)
        gone(back)
        mac { _ in nil }
        tap(app.buttons["重試"])
        see(text("假的首頁"))
    }

    /// 首頁打開過以後 Mac 連不上：按重試看得到「連線到 Mac」，等久了也可以先去拍
    func testRetryShowsLoading() {
        launch()
        see(app.links["重新載入"])
        mac.fault { _, _ in .drop }
        tap(app.links["重新載入"])
        see(app.staticTexts["連不上 Mac"], 20)
        mac.fault { _, _ in Thread.sleep(forTimeInterval: 6); return .page(TapTests.home) }
        tap(app.buttons["重試"])
        see(text("連線到 Mac"), 3)
        see(app.buttons["掃描"], 4)
        XCTAssertTrue(text("連線到 Mac").exists)
        gone(text("連線到 Mac"), 15)
        see(text("假的首頁"))
    }

    /// 網頁的檔案沒有變就不重新下載（關掉 app 再開也一樣），Mac 上改了的，下一次就看得到
    func testHomeCached() {
        var version = "第一版"
        let filler = String(repeating: "/* 很長的程式 */", count: 400)
        mac.fault { _, path in
            switch path {
            case "/": return .page("<meta name=viewport content='width=device-width'><h2>假的首頁</h2><p id=v></p><script src='/static/app.js'></script>")
            case "/static/app.js": return .page("\(filler) v.textContent='\(version)'")
            default: return nil
            }
        }
        launch()
        see(text("第一版"))
        let first = mac.answers("/static/app.js").count
        for _ in 0..<2 {
            app.terminate()
            launch()
            see(text("第一版"))
        }
        let again = mac.answers("/static/app.js").dropFirst(first)
        XCTAssertEqual(again.map(\.code), [304, 304])
        XCTAssertEqual(mac.answers("/").suffix(2).map(\.code), [304, 304])
        version = "第二版"
        app.terminate()
        launch()
        see(text("第二版"))
        app.terminate()
        launch("-webCacheBuild", "上一版")                   // 換了一版 app 的第一次：以前留的不用
        see(text("第二版"))
        XCTAssertEqual(mac.answers("/static/app.js").last?.code, 200)
    }

    /// 打開拍攝畫面時寄件匣是空的，拍的那張在蓋著的時候就算好、收掉了：回來時首頁照樣要更新
    func testHomeShowsCardFinishedWhileScanning() {
        mac.fault { method, path in
            path == "/" ? .page(TapTests.home + "<p id=r></p><script>let n=0;window.TCGRefresh=()=>{r.textContent='更新 '+(++n)+' 次';return true}</script>")
                : method == "GET" && path.hasPrefix("/api/scan/") ? .json(200, ["state": "done"]) : nil
        }
        draft(["front.jpg", "back.jpg", "front_sweep.mov"])
        launch("-debugPreview", "\(TapTests.photo)")
        tap(app.buttons["掃描"])
        let loads = mac.answers("/").count
        tap(rail("背面掃光"))
        tap(app.buttons["略過"])
        let chip = button("1 張都算好了")
        see(chip, 40)
        gone(chip, 20)
        tap(back)
        gone(back)
        see(text("更新 1 次"))
        sleep(1)
        XCTAssertTrue(text("更新 1 次").exists)
        XCTAssertEqual(mac.answers("/").count, loads)
    }

    /// 拍攝畫面蓋著的時候 iOS 把網頁的程序收掉了：先不載入，回來時重新載入，不是一片白
    func testHomeComesBackAfterPageDied() {
        launch("-debugPreview", "\(TapTests.photo)")
        see(text("假的首頁"))
        tap(app.buttons["掃描"])
        see(back)
        let loads = mac.answers("/").count
        notify_post("tcg.debug.webdied")
        sleep(3)
        XCTAssertEqual(mac.answers("/").count, loads, "蓋著的時候重新載入了")
        tap(back)
        gone(back)
        see(text("假的首頁"))
        XCTAssertEqual(mac.answers("/").count, loads + 1)
    }

    /// 背景的卡算好了：拍攝畫面蓋著的時候首頁不重新載入；回來時請網頁自己更新，不整頁重來。網頁不會的話才重新載入
    func testHomeUpdatesInPlace() {
        for (page, reloads) in [(TapTests.home + "<p id=r></p><script>let n=0;window.TCGRefresh=()=>{r.textContent='更新 '+(++n)+' 次';return true}</script>", 0), (TapTests.home, 1)] {
            setUp()
            onMac("q1", "queued")
            var state = "running"
            mac.fault { _, path in path == "/" ? .page(page) : path.contains("/api/scan/q1") ? .json(200, ["state": state]) : nil }
            launch("-debugPreview", "\(TapTests.photo)")
            tap(app.buttons["掃描"])
            see(back)
            let loads = mac.answers("/").count
            state = "done"
            see(button("1 張都算好了"))
            sleep(2)
            XCTAssertEqual(mac.answers("/").count, loads, "蓋著的時候重新載入了")
            tap(back)
            gone(back)
            if reloads == 0 { see(text("更新 1 次")) } else { sleep(2) }
            XCTAssertEqual(mac.answers("/").count, loads + reloads)
        }
    }

    /// 首頁往下拉：請網頁再問一次 Mac，轉圈轉到它好了，不整頁重來；Mac 一直沒回答最多轉幾秒；不在最上面的時候照常捲
    func testPullToRefresh() {
        // 第一次馬上回答，第二次一直不回答（ok 要有人記著，不然 WebKit 會把這個 Promise 收掉）
        let page = TapTests.home + "<p id=r></p><div style='height:2000px'></div><script>let n=0;window.TCGSync=()=>{r.textContent='問了 '+(++n)+' 次';"
            + "return new Promise((ok)=>{window['w'+n]=ok;if(n<2)ok()})}</script>"
        mac.fault { _, path in path == "/" ? .page(page) : nil }
        launch()
        let title = text("假的首頁")
        see(title)
        let top = title.frame.minY, loads = mac.answers("/").count
        /// 拉一次，回傳到畫面不動為止幾秒：轉圈在轉的時候 XCUITest 會等它停
        func pull() -> Double {
            let t = Date(), from = title.coordinate(withNormalizedOffset: CGVector(dx: 0.5, dy: 0.5))
            from.press(forDuration: 0.05, thenDragTo: from.withOffset(CGVector(dx: 0, dy: 420)))
            XCTAssertEqual(title.frame.minY, top, accuracy: 4, "停了以後沒有回到原位")
            return Date().timeIntervalSince(t)
        }
        let quick = pull()
        see(text("問了 1 次"))
        let stuck = pull()
        see(text("問了 2 次"))
        // XCUITest 等畫面停的時間有下限：馬上收起來也量到 4.8 秒。轉滿五秒是 6.1～6.3 秒，提早收起來的話兩次會一樣
        XCTAssertGreaterThan(stuck, quick + 0.75, "沒有等 Mac 回答就收起來了")
        XCTAssertLessThan(stuck, 15, "一直在轉")
        app.swipeUp()
        app.swipeUp(velocity: .slow)
        app.swipeDown(velocity: .slow)                            // 還沒到最上面
        sleep(1)
        XCTAssertFalse(text("問了 3 次").exists)
        XCTAssertEqual(mac.answers("/").count, loads, "整頁重新載入了")
    }

    /// 網頁還沒載入就開了拍攝畫面：載入好了要告訴它被蓋著（不然它在相機下面一直問 Mac）；關掉時也說一聲
    func testPageIsToldWhenCovered() {
        let page = TapTests.home + "<script>window.TCGCover=(on)=>{fetch('/cover/'+on)}</script>"
        mac.fault { _, path in path == "/" ? .page(page) : nil }
        capture("front", TapTests.photo)
        func told(_ on: Bool) { wait(for: [expectation(for: NSPredicate { _, _ in !self.mac.answers("/cover/\(on)").isEmpty }, evaluatedWith: nil)], timeout: 15) }
        told(true)
        XCTAssertTrue(mac.answers("/cover/false").isEmpty)
        tap(back)
        told(false)
    }

    /// 計時紀錄：開 app、首頁、相機、條紋各有一行；沒有位址
    func testTimingLog() {
        try? FileManager.default.removeItem(at: timing)
        launch("-debugPreview", "\(TapTests.photo)", "-debugRealOrder", "YES")
        see(app.buttons["掃描"])
        sleep(1)
        XCTAssertGreaterThan(log("app_start").first?["ms"] as? Int ?? 0, 0)
        let home = log("home_load").first
        XCTAssertEqual(home?["why"] as? String, "launch")
        XCTAssertGreaterThan(home?["ms"] as? Int ?? 0, 0)
        XCTAssertGreaterThan(home?["requests"] as? Int ?? 0, 0)
        tap(app.buttons["掃描"])
        cameraOn()
        tap(back)
        gone(back)
        tap(app.buttons["掃描"])
        cameraOn()
        XCTAssertEqual(log("camera").map { $0["how"] as? String }, ["configured", "restarted"])
        XCTAssertEqual(log("camera").map { $0["mode"] as? String }, ["photo", "photo"])
        let all = (try? String(contentsOf: timing, encoding: .utf8)) ?? ""
        XCTAssertFalse(all.contains("http") || all.contains("127.0.0.1"), all)
    }
    private var timing: URL { support.appendingPathComponent("timing.jsonl") }
    private func log(_ event: String) -> [[String: Any]] {
        ((try? String(contentsOf: timing, encoding: .utf8)) ?? "").split(separator: "\n")
            .compactMap { try? JSONSerialization.jsonObject(with: Data($0.utf8)) as? [String: Any] }.filter { $0["event"] as? String == event }
    }

    /// 手機裡還有別張卡拍到一半的：三個選擇
    func testDraftQuestion() {
        let ask = text("還有一張沒傳完的")
        draft(["front.jpg"], card: "c1")
        launch("-debugCaptureCard", "c2")
        see(ask)
        tap(app.buttons["先傳那張"])
        see(back)
        at("完成")
        launch("-debugCaptureCard", "c2")
        see(ask)
        tap(app.buttons["清掉重來"])
        see(back)
        at("正面照")
    }

    // MARK: 設定

    /// 位址存在 app 的設定裡：先打成假 Mac 的，不管前一個測試留下什麼。不會連到真的 Mac（「自己找 Mac」是 taps.sh 關的）。
    func testSettings() {
        XCTAssertTrue(typeAddress(mac.base, from: { self.launch("-debugSettings", "YES", address: false) }))
        launch("-debugSettings", "YES", address: false)
        tap(app.buttons["測試連線"])
        see(text("連線正常"))
        for lens in ["主鏡頭", "自動"] {
            let b = app.segmentedControls.buttons.matching(NSPredicate(format: "label BEGINSWITH %@", lens)).firstMatch
            tap(b)
            XCTAssertTrue(b.isSelected)
        }
        let field = app.textFields.firstMatch
        launch("-debugSettings", "YES", address: false)      // 鍵盤還開著：矮的手機往上滑會滑在鍵盤上
        XCTAssertEqual(field.value as? String, mac.base)
        let lab = app.switches["條紋掃描"].switches.firstMatch
        reveal(lab)
        let before = lab.value as? String
        tap(lab)
        XCTAssertNotEqual(lab.value as? String, before)
        tap(lab)
        XCTAssertEqual(lab.value as? String, before)
        tap(app.navigationBars["設定"].buttons["完成"])
        gone(app.navigationBars["設定"])
        see(text("假的首頁"))
    }

    /// 自己找 Mac：存的位址連不到、看到兩台 → 說要選；選了就用那一台，首頁自己載入；下次打開直接用。Mac 關著時說正在找，回來了自己載入
    func testFindsMac() {
        mac { _ in nil }
        XCTAssertTrue(typeAddress("http://127.0.0.1:18899", from: { self.launch("-debugSettings", "YES", address: false) }))
        launch("-findMac", "YES", "-debugMacs", "A|TCG Grader|http://127.0.0.1:18898,B|TCG Grader (2)|\(mac.base)", address: false)
        see(app.staticTexts["連不上 Mac"], 20)
        see(text("看到好幾台 Mac"))
        tap(app.buttons["設定"])
        XCTAssertFalse(app.textFields.firstMatch.exists)          // 不用填
        tap(button("用「TCG Grader (2)」"))
        see(text("找到了：TCG Grader (2)"))
        see(app.staticTexts[mac.base])
        tap(app.buttons["測試連線"])
        see(text("連線正常"))
        tap(app.navigationBars["設定"].buttons["完成"])
        see(text("假的首頁"))
        mac.fault { _, _ in .drop }
        launch("-findMac", "YES", "-debugMacs", "", address: false)
        see(app.staticTexts["連不上 Mac"], 20)
        see(text("正在找 Mac"))
        XCTAssertFalse(text("位址對不對").exists)
        mac { _ in nil }
        see(text("假的首頁"), 15)                                 // 沒有按重試
    }

    /// 第一次看到一台 Mac：先問，說是以前什麼都不傳、位址不換，可是可以先拍；說不是就不用它；說是就用、馬上傳，以後不再問（QA Q-060）
    func testAsksBeforeFirstMac() {
        XCTAssertTrue(typeAddress("http://127.0.0.1:18899", from: { self.launch("-debugSettings", "YES", address: false) }))
        launch("-findMac", "YES", "-debugMacs", "", "-debugSettings", "YES", address: false)
        see(text("正在找 Mac"))
        if app.buttons["忘記這台 Mac"].exists { tap(app.buttons["忘記這台 Mac"]) }          // 前面的測試可能用過一台
        card("w1")
        let asked = mac.requests.count, started = mac.count("POST scan/start"), macs = ["-findMac", "YES", "-debugMacs", "FIRST|我的 Mac|\(mac.base)"]
        func again() { app.launchArguments = macs; app.launch() }
        again()
        see(text("用這台 Mac？"))
        see(app.staticTexts["我的 Mac"])
        see(app.staticTexts["127.0.0.1:18850"])
        see(app.staticTexts["連不上 Mac"], 20)
        tap(app.buttons["掃描"])                                  // 還沒回答也可以先拍
        tap(back)
        gone(back)
        tap(app.buttons["不是這台"])
        gone(text("用這台 Mac？"))
        see(text("你說不是"))
        sleep(3)
        XCTAssertFalse(text("用這台 Mac？").exists)
        tap(app.buttons["設定"])                                  // 按錯了還選得到
        see(button("用「我的 Mac」"))
        XCTAssertEqual(mac.requests.count, asked, "還沒說是就連過去了")
        again()
        tap(app.buttons["用這台"])
        see(text("假的首頁"))
        gone(text("用這台 Mac？"))
        wait(for: [expectation(for: NSPredicate { _, _ in self.mac.count("POST scan/start") == started + 1 }, evaluatedWith: nil)], timeout: 20)
        again()
        see(text("假的首頁"))
        sleep(2)
        XCTAssertFalse(text("用這台 Mac？").exists, "又問了")
        launch("-debugSettings", "YES", address: false)
        tap(app.switches["自己找 Mac"].switches.firstMatch)
        tap(app.buttons["忘記這台 Mac"])                          // 不留給別的測試
        tap(app.switches["自己找 Mac"].switches.firstMatch)
        see(app.textFields.firstMatch)
    }

    /// 正在問的時候（還沒有位址）中間不能還說在找 Mac、找了十秒也不說沒找到（第 30 輪 L1）；說不是才再找
    func testAskingIsNotLooking() {
        launch("-findMac", "YES", "-debugMacs", "FIRST|我的 Mac|\(mac.base)", "-serverAddress", "", address: false)
        see(text("用這台 Mac？"))
        add(XCTAttachment(screenshot: app.screenshot()))
        see(text("找到一台 Mac 了"))
        XCTAssertFalse(text("正在找 Mac").exists)
        see(app.buttons["掃描"])
        sleep(11)
        XCTAssertTrue(text("找到一台 Mac 了").exists)
        XCTAssertFalse(text("正在找 Mac").exists || text("還沒找到 Mac").exists || text("連不上 Mac").exists)
        tap(app.buttons["不是這台"])
        gone(text("找到一台 Mac 了"))
        see(text("你說不是"))
    }

    /// 系統字級開到最大：問「用這台 Mac？」的兩顆按鈕上下排，字不會被切掉，都在畫面裡
    func testAskLargeText() {
        launch("-findMac", "YES", "-debugMacs", "FIRST|TCG Grader|\(mac.base)", "-UIPreferredContentSizeCategoryName", "UICTContentSizeCategoryAccessibilityXXXL", address: false)
        let yes = app.buttons["用這台"], no = app.buttons["不是這台"]
        see(yes)
        add(XCTAttachment(screenshot: app.screenshot()))
        XCTAssertGreaterThanOrEqual(no.frame.minY, yes.frame.maxY, "還是並排：字會被切掉")
        XCTAssertTrue(app.frame.contains(yes.frame) && app.frame.contains(no.frame), "\(yes.frame) \(no.frame)")
    }

    /// 存的位址是壞的、也還沒找到 Mac：找了十秒就說連不上，不會一直轉
    func testBadAddressWhileFinding() {
        launch("-findMac", "YES", "-debugMacs", "", "-serverAddress", "http://127.0.0.1:18850/x", address: false)
        see(app.staticTexts["連不上 Mac"], 20)
        see(text("還沒找到 Mac"))
    }

    /// Mac 回來了、Bonjour 沒有再說一次（剛睡醒）：首頁自己載入，等著傳的那張也馬上傳，不等下一輪（那時要等 20 秒）
    func testWaitingCardGoesWhenMacIsBack() {
        card("w1")
        mac.fault { _, _ in .drop }
        let (asked, started) = (mac.count("POST scan"), mac.count("POST scan/start"))      // 假 Mac 記得前面的測試
        launch("-findMac", "YES", "-debugMacs", "")
        see(app.staticTexts["連不上 Mac"], 20)
        wait(for: [expectation(for: NSPredicate { _, _ in self.mac.count("POST scan") >= asked + 6 }, evaluatedWith: nil)], timeout: 40)      // 三輪，一輪兩次
        mac { _ in nil }
        wait(for: [expectation(for: NSPredicate { _, _ in self.mac.count("POST scan/start") == started + 1 }, evaluatedWith: nil)], timeout: 12)
        see(text("假的首頁"))
    }

    /// 「自己找 Mac」的開關：打開就不用填位址，關掉又可以填，填過的還在
    func testFindSwitch() {
        XCTAssertTrue(typeAddress(mac.base, from: { self.launch("-debugSettings", "YES", address: false) }))
        launch("-debugSettings", "YES", "-debugMacs", "", address: false)
        let auto = app.switches["自己找 Mac"].switches.firstMatch
        tap(auto)
        gone(app.textFields.firstMatch)
        see(text("正在找 Mac"))
        tap(auto)
        see(app.textFields.firstMatch)
        XCTAssertEqual(app.textFields.firstMatch.value as? String, mac.base)
    }
}
