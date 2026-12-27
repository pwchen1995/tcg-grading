import SwiftUI

@main
struct TCGGraderApp: App {
    @StateObject private var draft: Draft
    @StateObject private var outbox: Outbox
    @Environment(\.scenePhase) private var phase

    init() {
        let draft = Draft()
        _draft = StateObject(wrappedValue: draft)
        _outbox = StateObject(wrappedValue: Outbox(draft: draft))
    }

    var body: some Scene {
        WindowGroup {
            HomeShell().environmentObject(draft).environmentObject(outbox)
        }
        .onChange(of: phase, initial: true) { _, phase in outbox.setFront(phase != .background) }
        .onChange(of: OutboxRecord.keepsAwake(outbox.cards), initial: true) { _, on in ScreenAwake.sending = on }
    }
}
