import Foundation

// 最小的測試工具：xcodeproj 沒有測試 target（也不能改 project.pbxproj），所以把要測的檔案和這幾個測試一起用 swiftc 編成
// 模擬器上的執行檔、用 simctl spawn 跑（ios/Tests/run.sh）。

var failures = 0
var current = ""

func test(_ name: String, _ body: () -> Void) {
    current = name
    let before = failures
    body()
    print(failures == before ? "PASS  \(name)" : "FAIL  \(name)")
}

func expect(_ ok: Bool, _ message: @autoclosure () -> String = "", line: Int = #line) {
    if !ok {
        failures += 1
        print("   ✗ line \(line): \(message())")
    }
}

func expectNear(_ a: Double, _ b: Double, _ tol: Double, line: Int = #line) {
    expect(abs(a - b) <= tol, "\(a) ≠ \(b) ± \(tol)", line: line)
}
