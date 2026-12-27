import AVFoundation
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
        mac { _ in nil }
        for name in ["Draft", "Outbox"] { try? FileManager.default.removeItem(at: support.appendingPathComponent(name)) }
        try? FileManager.default.removeItem(at: data.appendingPathComponent("Documents/debugShots"))
    }

    override func tearDown() { app.terminate() }

    /// 首頁的替身：沒有說 ready，所以 app 會放自己的「掃描」鈕；有兩個連結；# 後面寫在畫面上
    private static let home = """
    <meta name=viewport content="width=device-width"><h2>假的首頁</h2><p><a href="tcggrader://capture">網頁的掃描</a></p>
    <p style="margin-top:40px"><a href="tcggrader://settings">網頁的設定</a></p><p id=h></p>
    <p style="margin-top:40px"><a href="/api/export.csv" download>匯出</a></p>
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
        see(text("沒拍成功"))                              // 替身沒有相機：按得到就會說沒拍成
        capture("front_sweep", TapTests.video)
        tap(app.buttons["開始錄影"])
        see(text("沒拍成功"))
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
            tap(app.buttons.matching(NSPredicate(format: "label == %@", side)).firstMatch)
            see(button("開始（3 秒倒數）"))
            tap(app.buttons["關閉"])
            gone(button("開始（3 秒倒數）"))
        }
        tap(app.buttons["不用了"])
        gone(app.buttons["不用了"])
        capture("done", TapTests.photo, "-labFringeScan", "YES", "-debugFringeStage", "flow")
        tap(app.buttons.matching(NSPredicate(format: "label == '正面'")).firstMatch)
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

    /// 系統字級開到輔助大字：兩顆按鈕還在畫面裡
    func testFringeLargeText() {
        draft(["front.jpg"])
        capture("done", TapTests.photo, "-labFringeScan", "YES", "-UIPreferredContentSizeCategoryName", "UICTContentSizeCategoryAccessibilityXL")
        tap(app.buttons.matching(NSPredicate(format: "label == '正面'")).firstMatch)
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

    /// 位址存在 app 的設定裡（taps.sh 先寫好假 Mac 的）。寄件匣是空的，改回預設以後不關設定、直接打回來，不會連到真的 Mac。
    func testSettings() {
        launch("-debugSettings", "YES", address: false)
        tap(app.buttons["測試連線"])
        see(text("連線正常"))
        for lens in ["主鏡頭", "自動"] {
            let b = app.segmentedControls.buttons.matching(NSPredicate(format: "label BEGINSWITH %@", lens)).firstMatch
            tap(b)
            XCTAssertTrue(b.isSelected)
        }
        let reset = button("改回預設")
        tap(reset)
        gone(reset)
        let field = app.textFields.firstMatch
        field.coordinate(withNormalizedOffset: CGVector(dx: 0.95, dy: 0.5)).tap()
        see(app.keyboards.firstMatch)
        app.typeText(String(repeating: XCUIKeyboardKey.delete.rawValue, count: 40) + mac.base)
        see(reset)
        XCTAssertEqual(field.value as? String, mac.base)
        app.swipeUp()
        app.swipeUp()
        let lab = app.switches["條紋掃描"].switches.firstMatch
        let before = lab.value as? String
        tap(lab)
        XCTAssertNotEqual(lab.value as? String, before)
        tap(lab)
        XCTAssertEqual(lab.value as? String, before)
        tap(app.navigationBars["設定"].buttons["完成"])
        gone(app.navigationBars["設定"])
        see(text("假的首頁"))
    }
}
