import SwiftUI

@main
struct TCGGraderApp: App {
    @StateObject private var draft = Draft()

    var body: some Scene {
        WindowGroup {
            HomeShell().environmentObject(draft)
        }
    }
}
