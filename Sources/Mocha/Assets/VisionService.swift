import CoreGraphics
import CoreML
import Foundation

struct VisionArtifact: Sendable {
    let reference: String
    let modelURL: URL
    let computeUnits: MLComputeUnits
}

final class VisionFeatureBank {
    enum Error: Swift.Error {
        case featureIndexOutOfRange(Int)
    }

    static let imageTokenID: Int32 = 258880
    static let imageTokenCount = 256

    let hiddenSize: Int
    let injectionCount: Int

    private let features: MLMultiArray

    init(features: MLMultiArray, hiddenSize: Int) {
        self.features = features
        self.hiddenSize = hiddenSize
        self.injectionCount = min(Self.imageTokenCount, features.count / max(hiddenSize, 1))
    }

    func copyFeature(
        at index: Int,
        into destination: UnsafeMutableBufferPointer<UInt16>
    ) throws {
        guard index >= 0 && index < injectionCount else {
            throw Error.featureIndexOutOfRange(index)
        }
        precondition(destination.count >= hiddenSize)

        let source = features.dataPointer.bindMemory(to: UInt16.self, capacity: features.count)
        memcpy(
            destination.baseAddress!,
            source.advanced(by: index * hiddenSize),
            hiddenSize * MemoryLayout<UInt16>.stride
        )
    }
}

final class VisionService {
    private let artifact: VisionArtifact
    private let hiddenSize: Int

    private var visionModel: MLModel?

    init(artifact: VisionArtifact, hiddenSize: Int) {
        self.artifact = artifact
        self.hiddenSize = hiddenSize
    }

    func process(_ image: CGImage) throws -> VisionFeatureBank {
        let model = try loadModel()
        let features = try processImage(image, with: model)
        return VisionFeatureBank(features: features, hiddenSize: hiddenSize)
    }

    private func loadModel() throws -> MLModel {
        if let visionModel {
            return visionModel
        }

        let configuration = MLModelConfiguration()
        configuration.computeUnits = artifact.computeUnits
        let model = try MLModel(contentsOf: artifact.modelURL, configuration: configuration)
        visionModel = model
        return model
    }

    private func processImage(_ image: CGImage, with visionModel: MLModel) throws -> MLMultiArray {
        let patchSize = 16
        let totalPatchCount = 2520
        let patchDim = patchSize * patchSize * 3

        let originalHeight = Double(image.height)
        let originalWidth = Double(image.width)
        let targetPixels = Double(totalPatchCount * patchSize * patchSize)
        let scaleFactor = sqrt(targetPixels / (originalHeight * originalWidth))
        let sideMultiple = 48

        var targetHeight = Int(floor(scaleFactor * originalHeight / Double(sideMultiple))) * sideMultiple
        var targetWidth = Int(floor(scaleFactor * originalWidth / Double(sideMultiple))) * sideMultiple
        if targetHeight < sideMultiple { targetHeight = sideMultiple }
        if targetWidth < sideMultiple { targetWidth = sideMultiple }

        let heightPatches = targetHeight / patchSize
        let widthPatches = targetWidth / patchSize
        let realPatchCount = heightPatches * widthPatches

        var pixels = [UInt8](repeating: 0, count: targetWidth * targetHeight * 4)
        let bitmapInfo = CGBitmapInfo(rawValue: CGImageAlphaInfo.premultipliedLast.rawValue)
        let context = CGContext(
            data: &pixels,
            width: targetWidth,
            height: targetHeight,
            bitsPerComponent: 8,
            bytesPerRow: targetWidth * 4,
            space: CGColorSpaceCreateDeviceRGB(),
            bitmapInfo: bitmapInfo.rawValue
        )!
        context.interpolationQuality = .high
        context.draw(image, in: CGRect(x: 0, y: 0, width: targetWidth, height: targetHeight))

        let pixelValues = try MLMultiArray(
            shape: [1, NSNumber(value: totalPatchCount), NSNumber(value: patchDim)],
            dataType: .float32
        )
        let pixelPositionIDs = try MLMultiArray(
            shape: [1, NSNumber(value: totalPatchCount), 2],
            dataType: .int32
        )
        let pixelValuePointer = pixelValues.dataPointer.bindMemory(to: Float.self, capacity: totalPatchCount * patchDim)
        let pixelPositionPointer = pixelPositionIDs.dataPointer.bindMemory(to: Int32.self, capacity: totalPatchCount * 2)
        memset(pixelValuePointer, 0, totalPatchCount * patchDim * MemoryLayout<Float>.stride)

        var patchIndex = 0
        for patchY in 0..<heightPatches {
            for patchX in 0..<widthPatches {
                var outputOffset = patchIndex * patchDim
                for deltaY in 0..<patchSize {
                    for deltaX in 0..<patchSize {
                        let sourceIndex = ((patchY * patchSize + deltaY) * targetWidth + (patchX * patchSize + deltaX)) * 4
                        pixelValuePointer[outputOffset] = Float(pixels[sourceIndex]) / 255
                        pixelValuePointer[outputOffset + 1] = Float(pixels[sourceIndex + 1]) / 255
                        pixelValuePointer[outputOffset + 2] = Float(pixels[sourceIndex + 2]) / 255
                        outputOffset += 3
                    }
                }
                pixelPositionPointer[patchIndex * 2] = Int32(patchX)
                pixelPositionPointer[patchIndex * 2 + 1] = Int32(patchY)
                patchIndex += 1
            }
        }

        for paddingIndex in realPatchCount..<totalPatchCount {
            pixelPositionPointer[paddingIndex * 2] = -1
            pixelPositionPointer[paddingIndex * 2 + 1] = -1
        }

        let input = try MLDictionaryFeatureProvider(dictionary: [
            "pixel_values": MLFeatureValue(multiArray: pixelValues),
            "pixel_position_ids": MLFeatureValue(multiArray: pixelPositionIDs),
        ])
        guard let output = try visionModel.prediction(from: input).featureValue(for: "image_features")?.multiArrayValue else {
            throw MochaRuntimeError.visionNotAvailable
        }
        return output
    }
}
