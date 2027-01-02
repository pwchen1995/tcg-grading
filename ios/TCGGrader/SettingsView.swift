import SwiftUI

struct SettingsView: View {
    @AppStorage(ServerAPI.addressKey) private var address = ""
    @AppStorage(MacFinder.autoKey) private var auto = true
    @AppStorage(MacFinder.idKey) private var macID: String?
    @ObservedObject private var finder = MacFinder.shared
    @Environment(\.dismiss) private var dismiss
    @State private var testing = false
    @State private var ok = false
    @State private var result: String?
    @AppStorage(LensChoice.key) private var lensChoice = LensChoice.auto.rawValue
    @State private var lenses: [LensReport]?
    @State private var front: FrontCameraReport?
    @State private var frontLoaded = false
    @AppStorage(Lab.fringeKey) private var labFringe = Lab.fringeDefault
    @State private var under = ""                    // 計時紀錄：設定底下是哪個畫面

    var body: some View {
        NavigationStack {
            ScrollViewReader { scroller in
            Form {
                Section {
                    Toggle("自己找 Mac", isOn: $auto)
                        .onChange(of: auto) { _, on in on ? finder.start() : finder.stop() }
                    if auto {
                        Text(finder.text)
                        if !address.isEmpty { Text(address).font(.footnote.monospaced()).foregroundStyle(.secondary) }
                        if macID == nil {                                  // 還沒有說好用哪一台
                            ForEach(finder.macs) { mac in Button("用「\(mac.name)」") { finder.choose(mac) } }
                        }
                        if macID != nil { Button("忘記這台 Mac") { finder.forget() } }
                    } else {
                        TextField(ServerAPI.exampleAddress, text: $address)
                            .keyboardType(.asciiCapable)          // .URL 鍵盤在注音輸入法下還是注音（模擬器上看到的）；這個一定是英數
                            .textContentType(.URL)
                            .textInputAutocapitalization(.never)
                            .autocorrectionDisabled()
                        if ServerAPI(address: address) == nil {
                            Text("位址格式不對（要是英文和數字，像 \(ServerAPI.exampleAddress)）。如果打出注音或中文，先切到英文鍵盤。")
                                .font(.footnote).foregroundStyle(.red)
                        }
                    }
                } header: {
                    Text("Mac 的位址")
                } footer: {
                    Text(auto ? "Mac 開著、預評程式（phone_server.py）在跑，手機和 Mac 連同一個 Wi-Fi，就會自己找到。Mac 換了位址也會跟著換，不用填。"
                         : "Mac 上要先打開預評程式（phone_server.py）。Mac 的位址：在 Mac 的「終端機」輸入 ipconfig getifaddr en0 就會顯示。手機和 Mac 要連同一個 Wi-Fi。")
                }
                Section {
                    Button(testing ? "測試中…" : "測試連線") { Task { await test() } }
                        .disabled(testing)
                    if let result {
                        Label(result, systemImage: ok ? "checkmark.circle.fill" : "xmark.octagon.fill")
                            .foregroundStyle(ok ? Color.green : Color.red)
                    }
                }
                Section {
                    Picker("用哪顆鏡頭", selection: $lensChoice) {
                        ForEach(LensChoice.allCases) { Text($0.title).tag($0.rawValue) }
                    }
                    .pickerStyle(.segmented)
                    if let lenses {
                        if lenses.isEmpty {
                            Text("這台裝置沒有後鏡頭（模擬器沒有相機）").foregroundStyle(.secondary)
                        } else {
                            Grid(alignment: .leading, horizontalSpacing: 12, verticalSpacing: 6) {
                                GridRow {
                                    Text("鏡頭"); Text("最近對焦"); Text("手機離卡片"); Text("預期 px/mm")
                                }
                                .font(.caption.bold())
                                ForEach(lenses) { r in
                                    GridRow {
                                        Text(r.kind.title + (r.kind == picked ? " ✓" : ""))
                                        Text(r.minFocusMM > 0 ? String(format: "%.1f 公分", Double(r.minFocusMM) / 10) : "沒回報")
                                        Text(r.workingMM.map { String(format: "%.0f 公分", $0 / 10) } ?? "—")
                                        Text(r.pxPerMM.map { String(format: "%.0f", $0) } ?? "—")
                                    }
                                    .font(.caption.monospacedDigit())
                                }
                            }
                            Text(LensSurvey.pick(lenses, choice: LensChoice(rawValue: lensChoice) ?? .auto).1)
                                .font(.footnote).foregroundStyle(.secondary)
                        }
                    } else {
                        ProgressView("量鏡頭中…")
                    }
                } header: {
                    Text("鏡頭")
                } footer: {
                    Text("✓ = 拍照時會用的那顆。「手機離卡片」= 這顆鏡頭能拿多近：對得到焦、至少 7 公分（不擋光）、卡片和四周留邊放得進畫面、卡片在畫面中間清楚的範圍，四個裡面最遠的那一個。「預期 px/mm」= 拿在那個距離、卡片貼齊框時，照片上 1 公釐有幾個像素。自動：挑最高的那顆（目標 \(Int(LensPlan.targetPhotoPxPerMM)) 以上）。每次上傳都會把這張表一起傳到 Mac。")
                }
                Section {
                    Text(BuildStamp.text).font(.footnote.monospaced())
                    Text("手機型號代碼 \(BuildStamp.deviceModel)").font(.footnote).foregroundStyle(.secondary)
                } header: {
                    Text("這一版")
                }
                Section {
                    Toggle("條紋掃描", isOn: $labFringe)
                    Text(Lab.fringeNote).font(.footnote).foregroundStyle(.secondary)
                    if labFringe {
                        if !frontLoaded {
                            ProgressView("量前鏡頭中…")
                        } else if let f = front {
                            Text("前鏡頭").font(.subheadline.bold())
                            Grid(alignment: .leading, horizontalSpacing: 12, verticalSpacing: 6) {
                                GridRow { Text("最近對焦"); Text("視角"); Text("最好的影片格式") }
                                    .font(.caption.bold())
                                GridRow {
                                    Text(f.minFocusMM > 0 ? String(format: "%.1f 公分", Double(f.minFocusMM) / 10) : "沒回報")
                                    Text(String(format: "%.0f°", f.fov))
                                    Text("\(f.format.width) × \(f.format.height) · \(f.fps)fps")
                                }
                                .font(.caption.monospacedDigit())
                            }
                            Text("條紋掃描用前鏡頭錄「最好的影片格式」。手機要拿得比「最近對焦」遠，卡片才會清楚。")
                                .font(.footnote).foregroundStyle(.secondary)
                        } else {
                            Text("這台裝置沒有前鏡頭（模擬器沒有相機）").foregroundStyle(.secondary)
                        }
                    }
                } header: {
                    Text("實驗室")
                }
                .id("lab")
            }
            #if DEBUG
            .task {
                // 模擬器截圖用：-debugSettingsLab YES（打開設定後捲到「實驗室」）
                guard UserDefaults.standard.bool(forKey: "debugSettingsLab") else { return }
                try? await Task.sleep(nanoseconds: 800_000_000)
                scroller.scrollTo("lab", anchor: .top)
            }
            #endif
            .onAppear { (under, StallWatch.screen) = (StallWatch.screen, "settings") }
            .onDisappear { StallWatch.screen = under }
            .task {
                if lenses == nil { lenses = await Task.detached { LensSurvey.back }.value }
            }
            .task(id: labFringe) {
                // 前鏡頭只有條紋掃描用：實驗室開著才量
                if labFringe && !frontLoaded {
                    front = await Task.detached { LensSurvey.frontReport }.value
                    frontLoaded = true
                }
            }
            .navigationTitle("設定")
            .navigationBarTitleDisplayMode(.inline)
            .toolbar {
                ToolbarItem(placement: .confirmationAction) { Button("完成") { dismiss() } }
            }
            }
        }
    }

    private var picked: LensChoice? {
        lenses.flatMap { LensSurvey.pick($0, choice: LensChoice(rawValue: lensChoice) ?? .auto).0?.kind }
    }

    private func test() async {
        testing = true
        result = nil
        do {
            let n = try await finder.ask { try await $0.history() }
            ok = true
            result = "連線正常。Mac 上有 \(n) 筆紀錄。"
        } catch let e as APIError {
            ok = false
            result = e.message + "。" + e.advice
        } catch {
            ok = false
            result = error.localizedDescription
        }
        testing = false
    }
}
