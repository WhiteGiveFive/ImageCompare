import CoreML
import UIKit
import Vision

private func toFloatArray(_ a: MLMultiArray) -> [Float] {
    let n = a.count
    switch a.dataType {
    case .float32:
        let p = a.dataPointer.bindMemory(to: Float.self, capacity: n)
        return Array(UnsafeBufferPointer(start: p, count: n))
    case .float16:
        let p = a.dataPointer.bindMemory(to: UInt16.self, capacity: n)
        var out = [Float](repeating: 0, count: n)
        for i in 0..<n { out[i] = Float(Float16(bitPattern: p[i])) }
        return out
    case .double:
        let p = a.dataPointer.bindMemory(to: Double.self, capacity: n)
        return Array(UnsafeBufferPointer(start: p, count: n)).map { Float($0) }
    default:
        // Safe (but slower) fallback
        return (0..<n).map { a[$0].floatValue }
    }
}

private func l2norm(_ v: [Float]) -> [Float] {
    var sum: Float = 0
    v.forEach { sum += $0 * $0 }
    let d = max(sqrt(sum), 1e-6)
    return v.map { $0 / d }
}

private func cosine(_ a: [Float], _ b: [Float]) -> Float {
    var dot: Float = 0
    var na: Float = 0
    var nb: Float = 0
    for i in 0..<min(a.count, b.count) {
        dot += a[i] * b[i]
        na += a[i] * a[i]
        nb += b[i] * b[i]
    }
    let denom = max(sqrt(na) * sqrt(nb), 1e-6)
    return dot / denom
}

// MARK: - Public API (simplified)
// The exported Core ML model accepts an image input and applies 1/255 scaling.
// CLIP mean/std normalization is baked into the model graph, so you can pass UIImage directly.
public final class OpenCLIPMobileEncoder {
    private let mlmodel: MLModel
    private let inputName: String
    private let outputName: String
    private let imageSize: Int

    public init(modelURL: URL, inputName: String = "input", outputName: String = "features", imageSize: Int = 224, isCompiled: Bool? = nil) throws {
        // Accept either a source .mlpackage (uncompiled) or compiled .mlmodelc URL.
        let useCompiled = isCompiled ?? (modelURL.pathExtension == "mlmodelc")
        let config = MLModelConfiguration()
        #if targetEnvironment(simulator)
        config.computeUnits = .cpuOnly
        #else
        config.computeUnits = .all
        #endif
        if useCompiled {
            self.mlmodel = try MLModel(contentsOf: modelURL, configuration: config)
        } else {
            let compiled = try MLModel.compileModel(at: modelURL)
            self.mlmodel = try MLModel(contentsOf: compiled, configuration: config)
        }
        let md = self.mlmodel.modelDescription
        // Resolve input name
        var resolvedInput = inputName
        if md.inputDescriptionsByName[resolvedInput] == nil {
            if md.inputDescriptionsByName.count == 1, let k = md.inputDescriptionsByName.keys.first {
                resolvedInput = k
                #if DEBUG
                print("[OpenCLIPMobile] input name '\(inputName)' not found; using detected '\(resolvedInput)'")
                #endif
            } else {
                fatalError("Input name '\(inputName)' not found and multiple inputs present: \(Array(md.inputDescriptionsByName.keys))")
            }
        }

        // Resolve output name
        var resolvedOutput = outputName
        if md.outputDescriptionsByName[resolvedOutput] == nil {
            if md.outputDescriptionsByName.count == 1, let k = md.outputDescriptionsByName.keys.first {
                resolvedOutput = k
                #if DEBUG
                print("[OpenCLIPMobile] output name '\(outputName)' not found; using detected '\(resolvedOutput)'")
                #endif
            } else {
                fatalError("Output name '\(outputName)' not found and multiple outputs present: \(Array(md.outputDescriptionsByName.keys))")
            }
        }

        self.inputName = resolvedInput
        self.outputName = resolvedOutput
        self.imageSize = imageSize
        #if DEBUG
        let ins = md.inputDescriptionsByName.keys.joined(separator: ", ")
        let outs = md.outputDescriptionsByName.keys.joined(separator: ", ")
        print("[OpenCLIPMobile] inputs: \(ins)")
        print("[OpenCLIPMobile] outputs: \(outs)")
        print("[OpenCLIPMobile] using input='\(self.inputName)' output='\(self.outputName)'")
        #endif
    }

    // Center-crop style embedding via Core ML image input
    public func embed(image: UIImage) throws -> [Float] {
        guard let inputDesc = mlmodel.modelDescription.inputDescriptionsByName[inputName],
              let constraint = inputDesc.imageConstraint else { return [] }
        // Manually center-crop + resize to model's expected size to avoid simulator option issues
        let targetSize = CGSize(width: constraint.pixelsWide, height: constraint.pixelsHigh)
        guard let pre = centerCropAndResize(image: image, target: targetSize), let cg = pre.cgImage else { return [] }
        let feature = try MLFeatureValue(cgImage: cg, constraint: constraint)
        let input = try MLDictionaryFeatureProvider(dictionary: [inputName: feature])
        let out = try mlmodel.prediction(from: input)
        guard let vec = out.featureValue(for: outputName)?.multiArrayValue else { return [] }
        #if DEBUG
        print("[OpenCLIPMobile] output dtype=\(vec.dataType) count=\(vec.count)")
        #endif
        let tmp = toFloatArray(vec)
        #if DEBUG
        let norm = sqrt(tmp.reduce(0) { $0 + $1*$1 })
        print("[OpenCLIPMobile] norm=\(norm) first5=\(tmp.prefix(5))")
        #endif
        return l2norm(tmp)
    }

    public func similarity(imageA: UIImage, imageB: UIImage) throws -> Float {
        let fa = try embed(image: imageA)
        let fb = try embed(image: imageB)
        return cosine(fa, fb)
    }
}

// MARK: - Image utils
private func centerCropAndResize(image: UIImage, target: CGSize) -> UIImage? {
    guard let cg = image.cgImage else { return nil }
    let srcW = CGFloat(cg.width)
    let srcH = CGFloat(cg.height)
    let dstW = target.width
    let dstH = target.height
    let srcAspect = srcW / srcH
    let dstAspect = dstW / dstH
    var cropRect = CGRect.zero
    if srcAspect > dstAspect {
        // Wider than target: crop width
        let newW = srcH * dstAspect
        cropRect = CGRect(x: (srcW - newW) * 0.5, y: 0, width: newW, height: srcH)
    } else {
        // Taller than target: crop height
        let newH = srcW / dstAspect
        cropRect = CGRect(x: 0, y: (srcH - newH) * 0.5, width: srcW, height: newH)
    }
    guard let cropped = cg.cropping(to: cropRect.integral) else { return nil }
    let format = UIGraphicsImageRendererFormat.default()
    format.scale = 1
    let renderer = UIGraphicsImageRenderer(size: target, format: format)
    let out = renderer.image { _ in
        UIImage(cgImage: cropped).draw(in: CGRect(origin: .zero, size: target))
    }
    return out
}
