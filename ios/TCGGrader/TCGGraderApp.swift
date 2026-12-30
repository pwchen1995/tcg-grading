import SwiftUI

@main
struct TCGGraderApp: App {
    @StateObject private var draft: Draft
    @StateObject private var outbox: Outbox
    /// 不用 @StateObject：相機一秒變好幾次，這裡不用跟著重算
    @State private var camera = CameraController()
    @Environment(\.scenePhase) private var phase

    init() {
        HomeShell.appStart = ProcessInfo.processInfo.systemUptime
        StallWatch.start()
        Draft.clearTemp()
        let draft = Draft()
        _draft = StateObject(wrappedValue: draft)
        _outbox = StateObject(wrappedValue: Outbox(draft: draft))
    }

    var body: some Scene {
        WindowGroup {
            HomeShell().environmentObject(draft).environmentObject(outbox).environmentObject(camera)
        }
        .onChange(of: phase, initial: true) { _, phase in outbox.setFront(phase != .background) }
        .onChange(of: OutboxRecord.keepsAwake(outbox.cards), initial: true) { _, on in ScreenAwake.sending = on }
    }
}
