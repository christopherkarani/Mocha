import CoreML
import Foundation

/// Session-local CoreML driver for monolithic MLState-backed inference.
final class MonolithicModelSessionDriver {
    private final class MutableFeatureProvider: MLFeatureProvider {
        private var storage: [String: MLFeatureValue]

        init(storage: [String: MLFeatureValue]) {
            self.storage = storage
        }

        var featureNames: Set<String> {
            Set(storage.keys)
        }

        func featureValue(for featureName: String) -> MLFeatureValue? {
            storage[featureName]
        }

        func set(_ featureName: String, value: MLFeatureValue) {
            storage[featureName] = value
        }
    }

    private let model: MLModel
    private let contextLength: Int
    private let inputIDs: MLMultiArray
    private let positionIDs: MLMultiArray
    private let causalMask: MLMultiArray
    private let updateMask: MLMultiArray
    private let provider: MutableFeatureProvider
    private let zeroImageEmbedding: MLMultiArray?
    private let expectsImageEmbedding: Bool
    private var state: MLState
    private var lastPreparedPosition: Int?
    private var decodeCallCount = 0

    init(bundle: ModelBundle) throws {
        let start = CFAbsoluteTimeGetCurrent()
        print("[Mocha] [MonolithicModelSessionDriver.init] +0.00s begin")
        let configuration = MLModelConfiguration()
        configuration.computeUnits = bundle.defaultComputeUnits
        guard let contract = bundle.manifest.monolithic else {
            throw MochaRuntimeError.monolithicModelNotFound
        }
        let reference = contract.model
        guard let artifactURL = ModelBundle.artifactURL(named: reference, in: bundle.directory) else {
            throw MochaRuntimeError.monolithicModelNotFound
        }

        let modelURL: URL
        if artifactURL.pathExtension == "mlpackage" {
            modelURL = try MLModel.compileModel(at: artifactURL)
        } else {
            modelURL = artifactURL
        }
        print(
            "[Mocha] [MonolithicModelSessionDriver.init] +\(String(format: "%.2f", CFAbsoluteTimeGetCurrent() - start))s resolved model url ext=\(modelURL.pathExtension)"
        )
        self.model = try MLModel(contentsOf: modelURL, configuration: configuration)
        print(
            "[Mocha] [MonolithicModelSessionDriver.init] +\(String(format: "%.2f", CFAbsoluteTimeGetCurrent() - start))s MLModel loaded"
        )
        self.state = model.makeState()
        print(
            "[Mocha] [MonolithicModelSessionDriver.init] +\(String(format: "%.2f", CFAbsoluteTimeGetCurrent() - start))s MLState created"
        )
        self.contextLength = bundle.descriptor.contextLength

        let requiredInputs = Set(contract.inputs)
        let requiredOutputs = Set(contract.outputs)
        let descriptions = model.modelDescription.inputDescriptionsByName
        let outputDescriptions = model.modelDescription.outputDescriptionsByName
        guard requiredInputs.isSubset(of: Set(descriptions.keys)) else {
            throw MochaRuntimeError.invalidModelDescription("monolithic.inputs")
        }
        guard requiredOutputs.isSubset(of: Set(outputDescriptions.keys)) else {
            throw MochaRuntimeError.invalidModelDescription("monolithic.outputs")
        }

        self.inputIDs = try MLMultiArray(shape: [1, 1], dataType: .int32)
        self.positionIDs = try MLMultiArray(shape: [1], dataType: .int32)
        self.causalMask = try MLMultiArray(
            shape: [1, 1, 1, NSNumber(value: bundle.descriptor.contextLength)],
            dataType: .float16
        )
        self.updateMask = try MLMultiArray(
            shape: [1, 1, NSNumber(value: bundle.descriptor.contextLength), 1],
            dataType: .float16
        )

        self.expectsImageEmbedding = descriptions["image_embedding"] != nil
        if let description = descriptions["image_embedding"],
           let constraint = description.multiArrayConstraint {
            let array = try MLMultiArray(shape: constraint.shape, dataType: constraint.dataType)
            memset(array.dataPointer, 0, array.count * MemoryLayout<UInt16>.stride)
            self.zeroImageEmbedding = array
        } else {
            self.zeroImageEmbedding = nil
        }

        var storage: [String: MLFeatureValue] = [
            "input_ids": MLFeatureValue(multiArray: inputIDs),
            "position_ids": MLFeatureValue(multiArray: positionIDs),
            "causal_mask": MLFeatureValue(multiArray: causalMask),
            "update_mask": MLFeatureValue(multiArray: updateMask),
        ]
        if let zeroImageEmbedding {
            storage["image_embedding"] = MLFeatureValue(multiArray: zeroImageEmbedding)
        }
        self.provider = MutableFeatureProvider(storage: storage)
        resetMasks()
        print(
            "[Mocha] [MonolithicModelSessionDriver.init] +\(String(format: "%.2f", CFAbsoluteTimeGetCurrent() - start))s complete context=\(contextLength)"
        )
    }

    func reset() {
        state = model.makeState()
        decodeCallCount = 0
        resetMasks()
    }

    func decode(
        tokenID: Int32,
        position: Int,
        imageEmbedding: MLMultiArray? = nil
    ) throws -> Int32 {
        guard position >= 0 && position < contextLength else {
            throw DecodePreparationError.positionOutOfRange(position)
        }

        let start = CFAbsoluteTimeGetCurrent()
        let callIndex = decodeCallCount + 1
        if callIndex <= 3 {
            print(
                "[Mocha] [MonolithicModelSessionDriver.decode] +0.00s begin call=\(callIndex) position=\(position) token_id=\(tokenID)"
            )
        }

        inputIDs[[0, 0] as [NSNumber]] = NSNumber(value: tokenID)
        positionIDs[0] = NSNumber(value: Int32(position))

        prepareMasks(position: position)

        if expectsImageEmbedding {
            if let imageEmbedding {
                provider.set("image_embedding", value: MLFeatureValue(multiArray: imageEmbedding))
            } else if let zeroImageEmbedding {
                provider.set("image_embedding", value: MLFeatureValue(multiArray: zeroImageEmbedding))
            }
        }

        if callIndex <= 3 {
            print(
                "[Mocha] [MonolithicModelSessionDriver.decode] +\(String(format: "%.2f", CFAbsoluteTimeGetCurrent() - start))s prediction begin call=\(callIndex)"
            )
        }
        let output = try model.prediction(from: provider, using: state)
        if callIndex <= 3 {
            print(
                "[Mocha] [MonolithicModelSessionDriver.decode] +\(String(format: "%.2f", CFAbsoluteTimeGetCurrent() - start))s prediction complete call=\(callIndex)"
            )
        }
        guard let tokenArray = output.featureValue(for: "token_id")?.multiArrayValue else {
            throw MochaRuntimeError.invalidModelDescription("token_id")
        }
        decodeCallCount = callIndex
        return Int32(tokenArray[0].intValue)
    }

    func runtimeDiagnostics() -> RuntimeDiagnostics {
        RuntimeDiagnostics()
    }

    private func resetMasks() {
        let causal = causalMask.dataPointer.bindMemory(to: UInt16.self, capacity: contextLength)
        for index in 0..<contextLength {
            causal[index] = 0xFC00
        }
        let update = updateMask.dataPointer.bindMemory(to: UInt16.self, capacity: contextLength)
        memset(update, 0, contextLength * MemoryLayout<UInt16>.stride)
        lastPreparedPosition = nil
    }

    private func prepareMasks(position: Int) {
        if let lastPreparedPosition, position == lastPreparedPosition + 1 {
            advanceMasks(position: position, previousPosition: lastPreparedPosition)
        } else {
            rebuildMasks(position: position)
        }
        lastPreparedPosition = position
    }

    private func advanceMasks(position: Int, previousPosition: Int) {
        let causal = causalMask.dataPointer.bindMemory(to: UInt16.self, capacity: contextLength)
        causal[position] = 0

        let update = updateMask.dataPointer.bindMemory(to: UInt16.self, capacity: contextLength)
        update[previousPosition] = 0
        update[position] = 0x3C00
    }

    private func rebuildMasks(position: Int) {
        let causal = causalMask.dataPointer.bindMemory(to: UInt16.self, capacity: contextLength)
        for index in 0..<contextLength {
            causal[index] = index <= position ? 0 : 0xFC00
        }

        let update = updateMask.dataPointer.bindMemory(to: UInt16.self, capacity: contextLength)
        memset(update, 0, contextLength * MemoryLayout<UInt16>.stride)
        update[position] = 0x3C00
    }
}
