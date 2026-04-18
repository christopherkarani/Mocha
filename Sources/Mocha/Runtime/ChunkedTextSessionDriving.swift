import Foundation

struct ChunkDecodeRound: Sendable, Equatable {
    let tokenIDs: [Int32]
    let consumedTokenCount: Int
    let draftedTokenCount: Int
    let acceptedDraftTokenCount: Int
    let usedSpeculative: Bool

    init(
        tokenIDs: [Int32],
        consumedTokenCount: Int,
        draftedTokenCount: Int = 0,
        acceptedDraftTokenCount: Int = 0,
        usedSpeculative: Bool = false
    ) {
        precondition(!tokenIDs.isEmpty, "ChunkDecodeRound must produce at least one token")
        precondition(consumedTokenCount > 0, "ChunkDecodeRound must consume at least one token")
        precondition(
            consumedTokenCount <= tokenIDs.count,
            "ChunkDecodeRound cannot consume more tokens than it returns"
        )
        precondition(draftedTokenCount >= acceptedDraftTokenCount)
        self.tokenIDs = tokenIDs
        self.consumedTokenCount = consumedTokenCount
        self.draftedTokenCount = draftedTokenCount
        self.acceptedDraftTokenCount = acceptedDraftTokenCount
        self.usedSpeculative = usedSpeculative
    }

    static func single(_ tokenID: Int32) -> ChunkDecodeRound {
        ChunkDecodeRound(tokenIDs: [tokenID], consumedTokenCount: 1)
    }
}

protocol ChunkedTextSessionDriving: AnyObject {
    var hasPrefill: Bool { get }
    var prefillSequenceLength: Int { get }
    var hasSpeculative: Bool { get }

    func runtimeDiagnostics() -> RuntimeDiagnostics
    func reset()
    func decode(snapshot: DecodeWorkspace.Snapshot, workspace: DecodeWorkspace) throws -> Int32
    func decodeRound(
        snapshot: DecodeWorkspace.Snapshot,
        workspace: DecodeWorkspace,
        maxOutputTokens: Int
    ) throws -> ChunkDecodeRound
    func prefill(tokenCount: Int, workspace: PrefillWorkspace) throws -> Int32

    /// Run one throwaway prediction per decode chunk and per prefill chunk
    /// (where available) to force ANE kernel compilation. The `progress`
    /// closure is called once per chunk, with `currentArtifact` set to the
    /// chunk filename while the prediction is running, then once more at the
    /// end with `currentArtifact == nil` and `completedArtifacts == totalArtifacts`.
    ///
    /// Implementations must not mutate persistent KV-cache state that would
    /// affect subsequent inference. Stateless (zero-initialised) inputs that
    /// were already bound at driver init are sufficient — the ANE kernel cache
    /// is stored by Core ML outside the process and persists across sessions.
    func warmupChunks(progress: (@Sendable (WarmupChunkProgress) -> Void)?) throws
}

extension ChunkedTextSessionDriving {
    var hasSpeculative: Bool { false }

    func decodeRound(
        snapshot: DecodeWorkspace.Snapshot,
        workspace: DecodeWorkspace,
        maxOutputTokens: Int
    ) throws -> ChunkDecodeRound {
        precondition(maxOutputTokens > 0, "decodeRound requires a positive token budget")
        return .single(try decode(snapshot: snapshot, workspace: workspace))
    }
}

/// Lightweight progress token passed from driver warmup to the public API layer.
struct WarmupChunkProgress: Sendable {
    let completedArtifacts: Int
    let totalArtifacts: Int
    let currentArtifact: String?
}
