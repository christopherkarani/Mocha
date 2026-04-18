import Foundation

public enum MochaRuntimeError: LocalizedError {
    case chunkedModelsNotFound
    case monolithicModelNotFound
    case invalidModelDescription(String)
    case prefillNotAvailable
    case generationNotPrepared
    case visionNotImplemented
    case visionNotAvailable
    case imagePromptMissingTokens
    case imageFeatureMismatch(expected: Int, available: Int)
    case promptTooLong(actual: Int, max: Int)

    public var errorDescription: String? {
        switch self {
        case .chunkedModelsNotFound:
            return "Chunked model artifacts were not found"
        case .monolithicModelNotFound:
            return "Monolithic model artifact was not found"
        case .invalidModelDescription(let feature):
            return "Model description missing required feature metadata for \(feature)"
        case .prefillNotAvailable:
            return "Prefill models are not available"
        case .generationNotPrepared:
            return "Generation request has not been prepared"
        case .visionNotImplemented:
            return "Mocha does not support vision input yet"
        case .visionNotAvailable:
            return "Vision model artifacts are not available for this bundle"
        case .imagePromptMissingTokens:
            return "The prompt does not contain any image placeholder tokens"
        case .imageFeatureMismatch(let expected, let available):
            return "Prompt expects \(expected) image feature tokens, but the vision encoder produced \(available)"
        case .promptTooLong(let actual, let max):
            return "Prompt too long: \(actual) tokens for context limit \(max)"
        }
    }
}
