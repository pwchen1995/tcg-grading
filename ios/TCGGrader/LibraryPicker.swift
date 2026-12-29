import PhotosUI
import SwiftUI
import UniformTypeIdentifiers

/// 給使用者看的一句話（不是系統的英文錯誤）。
struct PlainError: LocalizedError {
    let text: String
    var errorDescription: String? { text }
}

/// 系統的相簿選擇器（PHPicker）：在另一個行程裡跑，app 只拿得到使用者選的那一個檔案，所以不需要相簿權限。
/// 掃光那一步可以選影片，也可以選第二張照片（和網頁版一樣）。
struct LibraryPicker: UIViewControllerRepresentable {
    let video: Bool
    /// 選好了、開始複製檔案（大檔要好幾秒，只在 iCloud 的可能很久）：選擇器先關掉，畫面顯示讀取中。取消 Progress 就不等了
    let started: (Progress) -> Void
    /// nil = 沒選就關掉了；成功時是複製到暫存資料夾的原檔。取消以後不會再呼叫
    let done: (Result<URL, Error>?) -> Void

    func makeUIViewController(context: Context) -> PHPickerViewController {
        var config = PHPickerConfiguration()
        config.filter = video ? .any(of: [.videos, .images]) : .images
        config.selectionLimit = 1
        config.preferredAssetRepresentationMode = .current   // 要原檔，不要系統轉檔縮小
        let picker = PHPickerViewController(configuration: config)
        picker.delegate = context.coordinator
        return picker
    }

    func updateUIViewController(_ picker: PHPickerViewController, context: Context) {}

    func makeCoordinator() -> Coordinator { Coordinator(self) }

    /// Mac 只收 JPEG、HEIC、PNG 照片和 MOV、MP4 影片
    static let photoTypes: [UTType] = [.heic, .jpeg, .png]

    final class Coordinator: PHPickerViewControllerDelegate {
        let parent: LibraryPicker
        init(_ parent: LibraryPicker) { self.parent = parent }

        func picker(_ picker: PHPickerViewController, didFinishPicking results: [PHPickerResult]) {
            guard let provider = results.first?.itemProvider else { return parent.done(nil) }
            let loading = Progress(totalUnitCount: 1)
            parent.started(loading)
            let done = parent.done
            let type: UTType
            if parent.video && provider.hasItemConformingToTypeIdentifier(UTType.movie.identifier) {
                type = .movie
            } else if let photo = LibraryPicker.photoTypes.first(where: { provider.hasRepresentationConforming(toTypeIdentifier: $0.identifier, fileOptions: []) }) {
                type = photo
            } else {
                let raw = provider.hasItemConformingToTypeIdentifier(UTType.rawImage.identifier)
                return done(.failure(PlainError(text: raw
                    ? "這張是 RAW（ProRAW／DNG）檔，Mac 不收。請選一般的照片，或在相機設定把 ProRAW 關掉再拍。"
                    : "Mac 只收 JPEG、HEIC、PNG 照片，這張是別的格式。")))
            }
            let load = provider.loadFileRepresentation(forTypeIdentifier: type.identifier) { url, error in
                #if DEBUG
                Thread.sleep(forTimeInterval: UserDefaults.standard.double(forKey: "debugSlowAlbum"))      // -debugSlowAlbum 6：相簿 6 秒才交出檔案
                #endif
                // 系統給的檔案在這個 closure 結束後就會被刪掉，要先複製出來
                let result: Result<URL, Error>
                do {
                    guard let url else { throw error ?? CocoaError(.fileReadUnknown) }
                    let ext = url.pathExtension.isEmpty ? (type.preferredFilenameExtension ?? "bin") : url.pathExtension
                    let copy = CameraController.temp(ext)
                    try FileManager.default.copyItem(at: url, to: copy)
                    result = .success(copy)
                } catch {
                    result = .failure(error)
                }
                DispatchQueue.main.async {
                    guard !loading.isCancelled else {        // 晚到的不要放進現在這一格
                        if case .success(let copy) = result { try? FileManager.default.removeItem(at: copy) }
                        return
                    }
                    done(result)
                }
            }
            loading.addChild(load, withPendingUnitCount: 1)
        }
    }
}
