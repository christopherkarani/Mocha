import Foundation

public struct RuntimeArtifactContract: Sendable, Codable, Equatable {
    public let label: String
    public let reference: String

    public init(label: String, reference: String) {
        self.label = label
        self.reference = reference
    }
}

public enum KVCacheContractMode: String, Sendable, Codable, Equatable {
    case explicitIO = "explicit_io"
    case stateful = "stateful"
}

public struct RuntimeContract: Sendable, Codable, Equatable {
    public let runtimeMode: String
    public let supportsDynamicContext: Bool
    public let decodeStepTokens: Int
    public let contextLength: Int
    public let prefillSequenceLength: Int?
    public let slidingWindow: Int?
    public let kvCacheMode: KVCacheContractMode
    public let decodeArtifacts: [RuntimeArtifactContract]
    public let prefillArtifacts: [RuntimeArtifactContract]

    public init(
        runtimeMode: String,
        supportsDynamicContext: Bool,
        decodeStepTokens: Int,
        contextLength: Int,
        prefillSequenceLength: Int?,
        slidingWindow: Int?,
        kvCacheMode: KVCacheContractMode,
        decodeArtifacts: [RuntimeArtifactContract],
        prefillArtifacts: [RuntimeArtifactContract]
    ) {
        self.runtimeMode = runtimeMode
        self.supportsDynamicContext = supportsDynamicContext
        self.decodeStepTokens = decodeStepTokens
        self.contextLength = contextLength
        self.prefillSequenceLength = prefillSequenceLength
        self.slidingWindow = slidingWindow
        self.kvCacheMode = kvCacheMode
        self.decodeArtifacts = decodeArtifacts
        self.prefillArtifacts = prefillArtifacts
    }
}
