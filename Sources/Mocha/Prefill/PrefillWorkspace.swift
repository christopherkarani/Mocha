import Foundation

/// Batched prompt-ingestion buffers owned by a session.
///
/// Token-sized buffers (`hiddenStates`, `perLayerRaw`, `lastPositionMask`)
/// scale linearly with prompt length. The `causalMask` scales quadratically,
/// so it has its own capacity axis. At 4k context this separation keeps the
/// mask at `prefillSequenceLength²` (≈0.5 MB for N=512) instead of
/// `contextLength²` (≈32 MB for 4096).
public struct PrefillWorkspace: Sendable {
    public struct Snapshot: Sendable {
        public let sequenceLength: Int
        public let hiddenSize: Int
        public let perLayerSize: Int
        public let allocatedTokenCapacity: Int
        public let allocatedMaskCapacity: Int
    }

    public let hiddenSize: Int
    public let perLayerSize: Int

    public internal(set) var allocatedTokenCapacity: Int
    public internal(set) var allocatedMaskCapacity: Int
    public internal(set) var hiddenStates: [UInt16]
    public internal(set) var perLayerRaw: [UInt16]
    public internal(set) var causalMask: [UInt16]
    public internal(set) var lastPositionMask: [UInt16]

    public init(descriptor: ModelDescriptor, initialTokenCapacity: Int = 512) {
        let perLayerSize = max(descriptor.perLayerDim * descriptor.numLayers, 0)
        self.hiddenSize = descriptor.hiddenSize
        self.perLayerSize = perLayerSize
        self.allocatedTokenCapacity = max(initialTokenCapacity, 1)
        self.allocatedMaskCapacity = self.allocatedTokenCapacity
        self.hiddenStates = [UInt16](repeating: 0, count: self.allocatedTokenCapacity * descriptor.hiddenSize)
        self.perLayerRaw = [UInt16](repeating: 0, count: self.allocatedTokenCapacity * perLayerSize)
        self.causalMask = [UInt16](repeating: 0, count: self.allocatedMaskCapacity * self.allocatedMaskCapacity)
        self.lastPositionMask = [UInt16](repeating: 0, count: self.allocatedTokenCapacity)
    }

    public mutating func ensureTokenCapacity(_ required: Int) {
        guard required > allocatedTokenCapacity else { return }
        allocatedTokenCapacity = required
        hiddenStates = [UInt16](repeating: 0, count: allocatedTokenCapacity * hiddenSize)
        perLayerRaw = [UInt16](repeating: 0, count: allocatedTokenCapacity * perLayerSize)
        lastPositionMask = [UInt16](repeating: 0, count: allocatedTokenCapacity)
        // Grow the mask in lockstep by default so callers that only resize
        // tokens do not end up with a causal mask smaller than the prompt.
        ensureMaskCapacity(required)
    }

    public mutating func ensureMaskCapacity(_ required: Int) {
        guard required > allocatedMaskCapacity else { return }
        allocatedMaskCapacity = required
        causalMask = [UInt16](repeating: 0, count: allocatedMaskCapacity * allocatedMaskCapacity)
    }

    public mutating func reset(sequenceLength: Int) {
        ensureTokenCapacity(sequenceLength)
        hiddenStates.withUnsafeMutableBufferPointer { $0.initialize(repeating: 0) }
        perLayerRaw.withUnsafeMutableBufferPointer { $0.initialize(repeating: 0) }
        causalMask.withUnsafeMutableBufferPointer { $0.initialize(repeating: 0) }
        lastPositionMask.withUnsafeMutableBufferPointer { $0.initialize(repeating: 0) }
    }

    public func snapshot(sequenceLength: Int) -> Snapshot {
        Snapshot(
            sequenceLength: sequenceLength,
            hiddenSize: hiddenSize,
            perLayerSize: perLayerSize,
            allocatedTokenCapacity: allocatedTokenCapacity,
            allocatedMaskCapacity: allocatedMaskCapacity
        )
    }
}
