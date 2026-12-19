import SwiftUI

struct SettingsView: View {
    @AppStorage(ServerAPI.addressKey) private var address = ServerAPI.defaultAddress
    @Environment(\.dismiss) private var dismiss
    @State private var testing = false
    @State private var ok = false
    @State private var result: String?

    var body: some View {
        NavigationStack {
            Form {
                Section {
                    TextField(ServerAPI.defaultAddress, text: $address)
                        .keyboardType(.asciiCapable)          // .URL 鍵盤在注音輸入法下還是注音（模擬器上看到的）；這個一定是英數
                        .textContentType(.URL)
                        .textInputAutocapitalization(.never)
                        .autocorrectionDisabled()
                    if ServerAPI(address: address) == nil {
                        Text("位址格式不對（要是英文和數字，像 \(ServerAPI.defaultAddress)）。如果打出注音或中文，先切到英文鍵盤。")
                            .font(.footnote).foregroundStyle(.red)
                    }
                    if address != ServerAPI.defaultAddress {
                        Button("改回預設（\(ServerAPI.defaultAddress)）") { address = ServerAPI.defaultAddress }
                    }
                } header: {
                    Text("Mac 的位址")
                } footer: {
                    Text("Mac 上要先跑 phone_server.py（預設埠 8790）。Mac 的位址在 Mac 的終端機打 ipconfig getifaddr en0 查。手機和 Mac 要在同一個 Wi-Fi。")
                }
                Section {
                    Button(testing ? "測試中…" : "測試連線") { Task { await test() } }
                        .disabled(testing)
                    if let result {
                        Label(result, systemImage: ok ? "checkmark.circle.fill" : "xmark.octagon.fill")
                            .foregroundStyle(ok ? Color.green : Color.red)
                    }
                }
            }
            .navigationTitle("設定")
            .navigationBarTitleDisplayMode(.inline)
            .toolbar {
                ToolbarItem(placement: .confirmationAction) { Button("完成") { dismiss() } }
            }
        }
    }

    private func test() async {
        guard let api = ServerAPI(address: address) else {
            ok = false
            result = "位址格式不對。要像 \(ServerAPI.defaultAddress) 這樣。"
            return
        }
        testing = true
        result = nil
        do {
            let n = try await api.history()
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
