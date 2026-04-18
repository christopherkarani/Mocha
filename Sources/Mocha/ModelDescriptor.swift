import Foundation

/// Minimal model metadata for the `Mocha` rewrite package.
public struct ModelDescriptor: Sendable {
    public let modelName: String
    public let architecture: String
    public let hiddenSize: Int
    public let contextLength: Int
    public let vocabSize: Int
    public let bosTokenID: Int
    public let eosTokenID: Int
    public let perLayerDim: Int
    public let numLayers: Int
    public let slidingWindow: Int

    public static func load(
        from directory: URL,
        manifest: RuntimeManifest
    ) throws -> ModelDescriptor {
        func requiredInt(_ value: Int?, _ key: String) throws -> Int {
            if let value {
                return value
            }
            throw CocoaError(.coderValueNotFound, userInfo: [
                NSDebugDescriptionErrorKey: "Missing required model descriptor key '\(key)'",
            ])
        }

        return ModelDescriptor(
            modelName: manifest.modelName,
            architecture: manifest.architecture ?? "unknown",
            hiddenSize: try requiredInt(manifest.hiddenSize, "hidden_size"),
            contextLength: manifest.contextLength,
            vocabSize: try requiredInt(manifest.vocabSize, "vocab_size"),
            bosTokenID: manifest.bosTokenID ?? manifest.eosTokenID ?? 0,
            eosTokenID: try requiredInt(manifest.eosTokenID, "eos_token_id"),
            perLayerDim: try requiredInt(manifest.perLayerDim, "per_layer_dim"),
            numLayers: try requiredInt(manifest.numLayers, "num_layers"),
            slidingWindow: manifest.slidingWindow ?? 0
        )
    }
}
