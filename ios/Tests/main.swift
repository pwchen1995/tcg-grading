import Foundation
@MainActor func finish() -> Never {
    print(failures == 0 ? "ALL PASSED" : "\(failures) FAILED")
    exit(failures == 0 ? 0 : 1)
}
lensPickTests()
#if !BEFORE
planTests()
flowTests()
labTests()
strayFringeTests()
outboxTests()
MainActor.assumeIsolated { outboxDiskTests() }
timingLogTests()
Task { @MainActor in
    await engineTests()
    await timingTests()
    finish()
}
RunLoop.main.run()
#endif
MainActor.assumeIsolated { finish() }
