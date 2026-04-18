import Foundation

/// Preallocated decode buffers owned by an inference session.
///
/// Arrays are used in the rewrite foundation because they give explicit
/// ownership and capacity management without tying the workspace to the legacy
/// `MLMultiArray` implementation yet.
public struct DecodeWorkspace: Sendable {
    public struct Snapshot: Sendable {
        public let position: Int
        public let tokenID: Int32
        public let hiddenSize: Int
        public let perLayerSize: Int
        public let contextLength: Int
        public let slidingWindow: Int
    }

    public let hiddenSize: Int
    public let perLayerSize: Int
    public let contextLength: Int
    public let slidingWindow: Int

    public internal(set) var tokenEmbedding: [UInt16]
    public internal(set) var perLayerEmbedding: [UInt16]
    public internal(set) var causalMaskFull: [UInt16]
    public internal(set) var causalMaskSliding: [UInt16]
    public internal(set) var updateMask: [UInt16]
    public internal(set) var ropeSlidingCos: [UInt16]
    public internal(set) var ropeSlidingSin: [UInt16]
    public internal(set) var ropeFullCos: [UInt16]
    public internal(set) var ropeFullSin: [UInt16]
    public internal(set) var lastPreparedPosition: Int?

    public init(descriptor: ModelDescriptor) {
        let perLayerSize = max(descriptor.perLayerDim * descriptor.numLayers, 0)
        self.hiddenSize = descriptor.hiddenSize
        self.perLayerSize = perLayerSize
        self.contextLength = descriptor.contextLength
        self.slidingWindow = max(descriptor.slidingWindow, 1)
        self.tokenEmbedding = [UInt16](repeating: 0, count: descriptor.hiddenSize)
        self.perLayerEmbedding = [UInt16](repeating: 0, count: perLayerSize)
        self.causalMaskFull = [UInt16](repeating: 0, count: descriptor.contextLength)
        self.causalMaskSliding = [UInt16](repeating: 0, count: max(descriptor.slidingWindow, 1))
        self.updateMask = [UInt16](repeating: 0, count: descriptor.contextLength)
        self.ropeSlidingCos = [UInt16](repeating: 0, count: 256)
        self.ropeSlidingSin = [UInt16](repeating: 0, count: 256)
        self.ropeFullCos = [UInt16](repeating: 0, count: 512)
        self.ropeFullSin = [UInt16](repeating: 0, count: 512)
        self.lastPreparedPosition = nil
    }

    public mutating func resetStepBuffers() {
        tokenEmbedding.withUnsafeMutableBufferPointer { $0.initialize(repeating: 0) }
        perLayerEmbedding.withUnsafeMutableBufferPointer { $0.initialize(repeating: 0) }
    }

    public mutating func resetSequenceState() {
        causalMaskFull.withUnsafeMutableBufferPointer { $0.initialize(repeating: 0) }
        causalMaskSliding.withUnsafeMutableBufferPointer { $0.initialize(repeating: 0) }
        updateMask.withUnsafeMutableBufferPointer { $0.initialize(repeating: 0) }
        lastPreparedPosition = nil
    }

    public func snapshot(position: Int, tokenID: Int32) -> Snapshot {
        Snapshot(
            position: position,
            tokenID: tokenID,
            hiddenSize: hiddenSize,
            perLayerSize: perLayerSize,
            contextLength: contextLength,
            slidingWindow: slidingWindow
        )
    }
}
