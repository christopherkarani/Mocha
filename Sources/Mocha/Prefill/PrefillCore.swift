import Foundation

public enum PrefillPreparationError: Error {
    case embeddingServiceUnavailable
    case promptTooLong(actual: Int, max: Int)
}

/// Batched prompt preparation for prefill.
///
/// This performs the host-side assembly that must become batch-oriented in the
/// rewrite: embedding writes and deterministic mask construction.
public struct PrefillCore: Sendable {
    private let descriptor: ModelDescriptor
    private let embeddingService: EmbeddingService?

    public init(bundle: ModelBundle) {
        self.descriptor = bundle.descriptor
        self.embeddingService = bundle.embeddingService
    }

    @discardableResult
    func preparePrompt(
        tokenIDs: [Int32],
        imageFeatures: VisionFeatureBank? = nil,
        workspace: inout PrefillWorkspace
    ) throws -> PrefillWorkspace.Snapshot {
        guard tokenIDs.count < descriptor.contextLength else {
            throw PrefillPreparationError.promptTooLong(
                actual: tokenIDs.count,
                max: descriptor.contextLength
            )
        }
        guard let embeddingService else {
            throw PrefillPreparationError.embeddingServiceUnavailable
        }

        workspace.reset(sequenceLength: tokenIDs.count)

        tokenIDs.withUnsafeBufferPointer { ids in
            workspace.hiddenStates.withUnsafeMutableBufferPointer { hidden in
                embeddingService.writeTokenEmbeddingsFP16(
                    tokenIDs: ids,
                    into: hidden,
                    stride: descriptor.hiddenSize
                )
            }
        }

        if let imageFeatures {
            var imageFeatureIndex = 0
            try workspace.hiddenStates.withUnsafeMutableBufferPointer { hidden in
                for (index, tokenID) in tokenIDs.enumerated() where tokenID == VisionFeatureBank.imageTokenID {
                    let start = index * descriptor.hiddenSize
                    let slice = UnsafeMutableBufferPointer(
                        start: hidden.baseAddress!.advanced(by: start),
                        count: descriptor.hiddenSize
                    )
                    try imageFeatures.copyFeature(at: imageFeatureIndex, into: slice)
                    imageFeatureIndex += 1
                }
            }
        }

        if workspace.perLayerSize > 0 {
            for (index, tokenID) in tokenIDs.enumerated() {
                if imageFeatures != nil && tokenID == VisionFeatureBank.imageTokenID {
                    continue
                }
                workspace.perLayerRaw.withUnsafeMutableBufferPointer { raw in
                    let start = index * workspace.perLayerSize
                    let slice = UnsafeMutableBufferPointer(
                        start: raw.baseAddress!.advanced(by: start),
                        count: workspace.perLayerSize
                    )
                    embeddingService.writePerLayerEmbeddingFP16(tokenID: Int(tokenID), into: slice)
                }
            }
        }

        prepareMasks(sequenceLength: tokenIDs.count, workspace: &workspace)
        return workspace.snapshot(sequenceLength: tokenIDs.count)
    }

    private func prepareMasks(sequenceLength: Int, workspace: inout PrefillWorkspace) {
        // Build the NxN causal mask over the mask capacity, which may be
        // smaller than the token capacity when the driver has opted into a
        // windowed prefill (mask clipped to `prefillSequenceLength`).
        let capacity = workspace.allocatedMaskCapacity
        for row in 0..<capacity {
            for column in 0..<capacity {
                workspace.causalMask[row * capacity + column] = column <= row ? 0 : 0xFC00
            }
        }
        workspace.lastPositionMask[sequenceLength - 1] = 0x3C00
    }
}
