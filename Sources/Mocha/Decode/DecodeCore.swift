import Foundation

public enum DecodePreparationError: Error {
    case embeddingServiceUnavailable
    case positionOutOfRange(Int)
    case imageFeatureOutOfRange(Int)
}

/// Hot-path decode preparation.
///
/// This type owns the deterministic host-side work that should happen before a
/// decode token is handed to CoreML. In the next phase, the actual CoreML model
/// invocation will be attached here.
public struct DecodeCore: Sendable {
    private let descriptor: ModelDescriptor
    private let ropeTables: RopeTableStore?
    private let embeddingService: EmbeddingService?

    public init(bundle: ModelBundle) {
        self.descriptor = bundle.descriptor
        self.ropeTables = bundle.ropeTables
        self.embeddingService = bundle.embeddingService
    }

    @discardableResult
    public func prepareStep(
        tokenID: Int32,
        position: Int,
        workspace: inout DecodeWorkspace
    ) throws -> DecodeWorkspace.Snapshot {
        guard position >= 0 && position < descriptor.contextLength else {
            throw DecodePreparationError.positionOutOfRange(position)
        }
        guard let embeddingService else {
            throw DecodePreparationError.embeddingServiceUnavailable
        }

        // No pre-zeroing: `writeTokenEmbeddingFP16` and
        // `writePerLayerEmbeddingFP16` each overwrite the full destination
        // (hiddenSize / perLayerDim*numLayers). The previous
        // `workspace.resetStepBuffers()` call was redundant work on the
        // decode hot path.
        workspace.tokenEmbedding.withUnsafeMutableBufferPointer {
            embeddingService.writeTokenEmbeddingFP16(tokenID: Int(tokenID), into: $0)
        }

        if workspace.perLayerSize > 0 {
            workspace.perLayerEmbedding.withUnsafeMutableBufferPointer {
                embeddingService.writePerLayerEmbeddingFP16(tokenID: Int(tokenID), into: $0)
            }
        }

        prepareMasks(position: position, workspace: &workspace)

        return workspace.snapshot(position: position, tokenID: tokenID)
    }

    @discardableResult
    func prepareImageStep(
        featureIndex: Int,
        features: VisionFeatureBank,
        position: Int,
        workspace: inout DecodeWorkspace
    ) throws -> DecodeWorkspace.Snapshot {
        guard position >= 0 && position < descriptor.contextLength else {
            throw DecodePreparationError.positionOutOfRange(position)
        }

        // `copyFeature` writes `hiddenSize` entries; no pre-zero needed.
        do {
            try workspace.tokenEmbedding.withUnsafeMutableBufferPointer {
                try features.copyFeature(at: featureIndex, into: $0)
            }
        } catch VisionFeatureBank.Error.featureIndexOutOfRange(let index) {
            throw DecodePreparationError.imageFeatureOutOfRange(index)
        }

        prepareMasks(position: position, workspace: &workspace)

        return workspace.snapshot(position: position, tokenID: VisionFeatureBank.imageTokenID)
    }

    private func prepareMasks(position: Int, workspace: inout DecodeWorkspace) {
        if canAdvanceMasksIncrementally(to: position, workspace: workspace) {
            applyIncrementalMaskAdvance(to: position, workspace: &workspace)
        } else {
            rebuildMasks(position: position, workspace: &workspace)
        }
        workspace.lastPreparedPosition = position
    }

    private func canAdvanceMasksIncrementally(to position: Int, workspace: DecodeWorkspace) -> Bool {
        guard let lastPreparedPosition = workspace.lastPreparedPosition else { return false }
        return position == lastPreparedPosition + 1
    }

    private func applyIncrementalMaskAdvance(to position: Int, workspace: inout DecodeWorkspace) {
        workspace.causalMaskFull[position] = 0

        if position < workspace.slidingWindow {
            let nextVisibleIndex = workspace.slidingWindow - (position + 1)
            workspace.causalMaskSliding[nextVisibleIndex] = 0
        }

        let previousPosition = position - 1
        if previousPosition >= 0 {
            workspace.updateMask[previousPosition] = 0
        }
        workspace.updateMask[position] = 0x3C00
    }

    private func rebuildMasks(position: Int, workspace: inout DecodeWorkspace) {
        for index in 0..<workspace.contextLength {
            workspace.causalMaskFull[index] = index <= position ? 0 : 0xFC00
        }

        let valid = min(position + 1, workspace.slidingWindow)
        let start = workspace.slidingWindow - valid
        for index in 0..<workspace.slidingWindow {
            workspace.causalMaskSliding[index] = index >= start ? 0 : 0xFC00
        }

        workspace.updateMask.withUnsafeMutableBufferPointer { buffer in
            buffer.initialize(repeating: 0)
            buffer[min(position, workspace.contextLength - 1)] = 0x3C00
        }
    }
}
