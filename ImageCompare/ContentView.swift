import SwiftUI
import PhotosUI
import CoreML

struct ContentView: View {
    @State private var image1: UIImage?
    @State private var image2: UIImage?
    @State private var pickerItem1: PhotosPickerItem?
    @State private var pickerItem2: PhotosPickerItem?
    @State private var isBusy = false
    @State private var similarity: Float?
    @State private var errorMessage: String?
    @State private var encoder: OpenCLIPMobileEncoder?

    // Change this to your exported model base name (without extension)
    private let modelBaseName = "ViT-B-32_laion2b_s34b_b79k_ImageEncoder"

    var body: some View {
        NavigationView {
            VStack(spacing: 16) {
                HStack {
                    VStack {
                        PhotosPicker(selection: $pickerItem1, matching: .images, photoLibrary: .shared()) {
                            ZStack {
                                Rectangle().fill(Color(UIColor.secondarySystemFill)).cornerRadius(8)
                                if let img = image1 { Image(uiImage: img).resizable().scaledToFit() }
                                else { Text("Pick Image 1").foregroundColor(.secondary) }
                            }.frame(height: 160)
                        }
                    }
                    VStack {
                        PhotosPicker(selection: $pickerItem2, matching: .images, photoLibrary: .shared()) {
                            ZStack {
                                Rectangle().fill(Color(UIColor.secondarySystemFill)).cornerRadius(8)
                                if let img = image2 { Image(uiImage: img).resizable().scaledToFit() }
                                else { Text("Pick Image 2").foregroundColor(.secondary) }
                            }.frame(height: 160)
                        }
                    }
                }

                Button(action: computeSimilarity) {
                    if isBusy { ProgressView() } else { Text("Compute Similarity") }
                }
                .buttonStyle(.borderedProminent)
                .disabled(isBusy || image1 == nil || image2 == nil || encoder == nil)

                if let sim = similarity {
                    Text(String(format: "Similarity: %.4f", sim)).font(.headline)
                }
                if let err = errorMessage {
                    Text(err).foregroundColor(.red)
                }

                Spacer()
            }
            .padding()
            .navigationTitle("OpenCLIP Similarity")
            .onChangeCompat(of: pickerItem1) { newValue in
                loadImage(from: newValue, into: $image1)
            }
            .onChangeCompat(of: pickerItem2) { newValue in
                loadImage(from: newValue, into: $image2)
            }
            .task {
                await loadModel()
            }
        }
    }

    private func loadImage(from item: PhotosPickerItem?, into binding: Binding<UIImage?>) {
        guard let item else { return }
        Task {
            if let data = try? await item.loadTransferable(type: Data.self), let ui = UIImage(data: data) {
                binding.wrappedValue = ui
            }
        }
    }

    private func loadModel() async {
        if encoder != nil { return }
        do {
            // Prefer compiled .mlmodelc in the app bundle
            if let compiledURL = Bundle.main.url(forResource: modelBaseName, withExtension: "mlmodelc") {
                encoder = try OpenCLIPMobileEncoder(modelURL: compiledURL, isCompiled: true)
                return
            }
            // Fallback to source .mlpackage in the app bundle (will compile on first launch)
            if let packageURL = Bundle.main.url(forResource: modelBaseName, withExtension: "mlpackage") {
                encoder = try OpenCLIPMobileEncoder(modelURL: packageURL)
                return
            }
            errorMessage = "Model not found in bundle: \(modelBaseName).mlmodelc or .mlpackage"
        } catch {
            errorMessage = "Failed to load model: \(error.localizedDescription)"
        }
    }

    private func computeSimilarity() {
        guard let img1 = image1, let img2 = image2, let encoder else { return }
        isBusy = true
        errorMessage = nil
        similarity = nil
        Task {
            do {
                let sim = try encoder.similarity(imageA: img1, imageB: img2)
                await MainActor.run { similarity = sim }
            } catch {
                await MainActor.run { errorMessage = error.localizedDescription }
            }
            await MainActor.run { isBusy = false }
        }
    }
}

extension View {
    @ViewBuilder
    func onChangeCompat<V: Equatable>(of value: V, perform action: @escaping (V) -> Void) -> some View {
        if #available(iOS 17.0, *) {
            self.onChange(of: value) { _, newValue in
                action(newValue)
            }
        } else {
            self.onChange(of: value, perform: action)
        }
    }
}

