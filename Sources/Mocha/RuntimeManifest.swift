import Foundation

/// Manifest describing the runtime artifact contract for a converted model bundle.
///
/// The rewrite package should converge on this manifest as the single source of
/// truth for loading, download, validation, and runtime capability checks.
public struct RuntimeManifest: Decodable, Sendable {
    public enum RuntimeMode: String, Decodable, Sendable {
        case chunkedSWA = "chunked_swa"
        case chunkedText = "chunked_text"
        case chunkedSWAMultimodal = "chunked_swa_multimodal"
        case chunkedSWASpeculative = "chunked_swa_speculative"
        case monolithic
    }

    public struct Tokenizer: Decodable, Sendable {
        public let path: String
    }

    public struct ChunkSet: Decodable, Sendable {
        public let chunks: [String]
        public let sequenceLength: Int?

        enum CodingKeys: String, CodingKey {
            case chunks
            case sequenceLength = "sequence_length"
        }
    }

    public struct Monolithic: Decodable, Sendable {
        public let model: String
        public let inputs: [String]
        public let outputs: [String]
        public let states: [String]?
    }

    public struct Embeddings: Decodable, Sendable {
        public let tokenTable: String
        public let tokenScales: String
        public let perLayerTable: String?
        public let perLayerScales: String?
        public let tokenScale: Float?
        public let perLayerScale: Float?

        enum CodingKeys: String, CodingKey {
            case tokenTable = "token_table"
            case tokenScales = "token_scales"
            case perLayerTable = "per_layer_table"
            case perLayerScales = "per_layer_scales"
            case tokenScale = "token_scale"
            case perLayerScale = "per_layer_scale"
        }
    }

    public struct Rope: Decodable, Sendable {
        public let slidingCos: String?
        public let slidingSin: String?
        public let fullCos: String?
        public let fullSin: String?

        enum CodingKeys: String, CodingKey {
            case slidingCos = "sliding_cos"
            case slidingSin = "sliding_sin"
            case fullCos = "full_cos"
            case fullSin = "full_sin"
        }
    }

    public struct Vision: Decodable, Sendable {
        public let enabled: Bool
        public let model: String?
    }

    public struct Validation: Decodable, Sendable {
        public let goldenPromptSHA256: String?
        public let goldenFirstToken: Int?
        public let goldenTextPrefix: String?

        enum CodingKeys: String, CodingKey {
            case goldenPromptSHA256 = "golden_prompt_sha256"
            case goldenFirstToken = "golden_first_token"
            case goldenTextPrefix = "golden_text_prefix"
        }
    }

    public struct TurboQuantConfig: Decodable, Sendable {
        public let enabled: Bool
        public let bits: Int?
        public let keyBits: Int?
        public let valueBits: Int?
        public let keyOutlierBits: Int?
        public let keyOutlierThreshold: Float?
        public let keyMaxOutlierRatio: Float?
        public let skipLayers: [Int]?
        public let rotation: String?

        public var resolvedKeyBits: Int? {
            keyBits ?? bits
        }

        public var resolvedValueBits: Int? {
            valueBits ?? bits
        }

        public init(
            enabled: Bool,
            bits: Int? = nil,
            keyBits: Int? = nil,
            valueBits: Int? = nil,
            keyOutlierBits: Int? = nil,
            keyOutlierThreshold: Float? = nil,
            keyMaxOutlierRatio: Float? = nil,
            skipLayers: [Int]? = nil,
            rotation: String? = nil
        ) {
            self.enabled = enabled
            self.bits = bits
            self.keyBits = keyBits
            self.valueBits = valueBits
            self.keyOutlierBits = keyOutlierBits
            self.keyOutlierThreshold = keyOutlierThreshold
            self.keyMaxOutlierRatio = keyMaxOutlierRatio
            self.skipLayers = skipLayers
            self.rotation = rotation
        }

        enum CodingKeys: String, CodingKey {
            case enabled, bits, rotation
            case keyBits = "key_bits"
            case valueBits = "value_bits"
            case keyOutlierBits = "key_outlier_bits"
            case keyOutlierThreshold = "key_outlier_threshold"
            case keyMaxOutlierRatio = "key_max_outlier_ratio"
            case skipLayers = "skip_layers"
        }
    }

    public struct SpeculativeConfig: Decodable, Sendable {
        public let verifyChunks: [String]
        public let medusaModel: String
        public let medusaHeads: Int
        public let nVerify: Int

        enum CodingKeys: String, CodingKey {
            case verifyChunks = "verify_chunks"
            case medusaModel = "medusa_model"
            case medusaHeads = "medusa_heads"
            case nVerify = "n_verify"
        }
    }

    public struct HybridAttentionConfig: Decodable, Sendable {
        public let windowSize: Int
        public let fullAttentionLayers: [Int]

        enum CodingKeys: String, CodingKey {
            case windowSize = "window_size"
            case fullAttentionLayers = "full_attention_layers"
        }
    }

    public struct ChunkTopology: Decodable, Sendable, Equatable {
        public struct ChunkSpec: Decodable, Sendable, Equatable {
            public let name: String
            public let slidingLayers: [Int]
            public let globalLayers: [Int]

            public init(name: String, slidingLayers: [Int], globalLayers: [Int]) {
                self.name = name
                self.slidingLayers = slidingLayers
                self.globalLayers = globalLayers
            }

            enum CodingKeys: String, CodingKey {
                case name
                case slidingLayers = "sliding_layers"
                case globalLayers = "global_layers"
            }
        }

        public let formatVersion: Int
        public let chunks: [ChunkSpec]

        public init(formatVersion: Int, chunks: [ChunkSpec]) {
            self.formatVersion = formatVersion
            self.chunks = chunks
        }

        public var allLayerIndices: [Int] {
            chunks.flatMap { $0.slidingLayers + $0.globalLayers }
        }

        public var allGlobalLayerIndices: [Int] {
            chunks.flatMap(\.globalLayers)
        }

        public var allSlidingLayerIndices: [Int] {
            chunks.flatMap(\.slidingLayers)
        }

        enum CodingKeys: String, CodingKey {
            case formatVersion = "format_version"
            case chunks
        }
    }

    public let formatVersion: Int
    public let modelName: String
    public let architecture: String?
    public let runtimeMode: RuntimeMode
    public let contextLength: Int
    public let slidingWindow: Int?
    public let hiddenSize: Int?
    public let numLayers: Int?
    public let perLayerDim: Int?
    public let headDim: Int?
    public let numKVHeads: Int?
    public let ropeDim: Int?
    public let vocabSize: Int?
    public let bosTokenID: Int?
    public let eosTokenID: Int?
    public let tokenizer: Tokenizer
    public let monolithic: Monolithic?
    public let decode: ChunkSet?
    public let prefill: ChunkSet?
    public let embeddings: Embeddings?
    public let rope: Rope?
    public let vision: Vision?
    public let validation: Validation?
    public let turboQuant: TurboQuantConfig?
    public let statefulKV: Bool?
    public let speculative: SpeculativeConfig?
    public let hybridAttention: HybridAttentionConfig?
    public let chunkTopology: ChunkTopology?

    enum CodingKeys: String, CodingKey {
        case formatVersion = "format_version"
        case modelName = "model_name"
        case architecture
        case runtimeMode = "runtime_mode"
        case contextLength = "context_length"
        case slidingWindow = "sliding_window"
        case hiddenSize = "hidden_size"
        case numLayers = "num_layers"
        case perLayerDim = "per_layer_dim"
        case headDim = "head_dim"
        case numKVHeads = "num_kv_heads"
        case ropeDim = "rope_dim"
        case vocabSize = "vocab_size"
        case bosTokenID = "bos_token_id"
        case eosTokenID = "eos_token_id"
        case tokenizer
        case monolithic
        case decode
        case prefill
        case embeddings
        case rope
        case vision
        case validation
        case turboQuant = "turbo_quant"
        case statefulKV = "stateful_kv"
        case speculative
        case hybridAttention = "hybrid_attention"
        case chunkTopology = "chunk_topology"
    }

    public init(
        formatVersion: Int,
        modelName: String,
        architecture: String?,
        runtimeMode: RuntimeMode,
        contextLength: Int,
        slidingWindow: Int?,
        hiddenSize: Int?,
        numLayers: Int?,
        perLayerDim: Int?,
        headDim: Int? = nil,
        numKVHeads: Int? = nil,
        ropeDim: Int? = nil,
        vocabSize: Int?,
        bosTokenID: Int?,
        eosTokenID: Int?,
        tokenizer: Tokenizer,
        monolithic: Monolithic? = nil,
        decode: ChunkSet? = nil,
        prefill: ChunkSet? = nil,
        embeddings: Embeddings? = nil,
        rope: Rope? = nil,
        vision: Vision? = nil,
        validation: Validation? = nil,
        turboQuant: TurboQuantConfig? = nil,
        statefulKV: Bool? = nil,
        speculative: SpeculativeConfig? = nil,
        hybridAttention: HybridAttentionConfig? = nil,
        chunkTopology: ChunkTopology? = nil
    ) {
        self.formatVersion = formatVersion
        self.modelName = modelName
        self.architecture = architecture
        self.runtimeMode = runtimeMode
        self.contextLength = contextLength
        self.slidingWindow = slidingWindow
        self.hiddenSize = hiddenSize
        self.numLayers = numLayers
        self.perLayerDim = perLayerDim
        self.headDim = headDim
        self.numKVHeads = numKVHeads
        self.ropeDim = ropeDim
        self.vocabSize = vocabSize
        self.bosTokenID = bosTokenID
        self.eosTokenID = eosTokenID
        self.tokenizer = tokenizer
        self.monolithic = monolithic
        self.decode = decode
        self.prefill = prefill
        self.embeddings = embeddings
        self.rope = rope
        self.vision = vision
        self.validation = validation
        self.turboQuant = turboQuant
        self.statefulKV = statefulKV
        self.speculative = speculative
        self.hybridAttention = hybridAttention
        self.chunkTopology = chunkTopology
    }

    public static func load(from directory: URL) throws -> RuntimeManifest {
        let decoder = JSONDecoder()
        let url = directory.appendingPathComponent("runtime_manifest.json")
        let data = try Data(contentsOf: url)
        return try decoder.decode(RuntimeManifest.self, from: data)
    }
}

// MARK: - Derived Shape Properties

public extension RuntimeManifest {
    /// Effective per-head dimension used by K/V tensor allocation.
    ///
    /// Returns the explicit `head_dim` field when set. Falls back to `512` —
    /// the value baked into `gemma4-e2b`'s K_full_in / K_sliding_in trailing
    /// dimension (which fuses head count into one trailing axis). New Gemma 3
    /// bundles set `head_dim=256`.
    var derivedHeadDim: Int {
        headDim ?? 512
    }

    /// Effective number of KV heads used by K/V tensor allocation.
    ///
    /// Returns the explicit `num_kv_heads` field when set. Falls back to `1`
    /// to match `gemma4-e2b`'s fused-head shape. New Gemma 3 bundles set
    /// `num_kv_heads=4`.
    var derivedNumKVHeads: Int {
        numKVHeads ?? 1
    }

    /// Width of the full-attention RoPE table.
    ///
    /// Resolution order:
    /// 1. Explicit `rope_dim` field.
    /// 2. Explicit `head_dim` field (when set, the bundle is not gemma4-e2b-
    ///    shaped, so per-head RoPE width equals head dim).
    /// 3. Legacy gemma4-e2b default of `512` for `chunked_swa` runtime modes.
    /// 4. `derivedHeadDim` for any other runtime mode.
    var derivedRopeDimFull: Int {
        if let ropeDim {
            return ropeDim
        }
        if headDim != nil {
            return derivedHeadDim
        }
        if runtimeMode == .chunkedSWA || runtimeMode == .chunkedSWAMultimodal || runtimeMode == .chunkedSWASpeculative {
            return 512
        }
        return derivedHeadDim
    }

    /// Width of the sliding-window RoPE table.
    ///
    /// Resolution order:
    /// 1. Explicit `rope_dim` field.
    /// 2. Explicit `head_dim` field.
    /// 3. Legacy gemma4-e2b default of `256` for `chunked_swa` runtime modes.
    /// 4. `derivedHeadDim` for any other runtime mode.
    var derivedRopeDimSliding: Int {
        if let ropeDim {
            return ropeDim
        }
        if headDim != nil {
            return derivedHeadDim
        }
        if runtimeMode == .chunkedSWA || runtimeMode == .chunkedSWAMultimodal || runtimeMode == .chunkedSWASpeculative {
            return 256
        }
        return derivedHeadDim
    }

    /// Number of sliding-window-attention layers in the chunk at `index`.
    ///
    /// Reads from `chunkTopology` when present. Falls back to `gemma4-e2b`'s
    /// hardcoded counts: chunk 0 has 7 sliding, chunks 1-3 each have 5
    /// sliding. Returns `0` for chunk indices outside the legacy 4-chunk
    /// range when `chunkTopology` is absent.
    func slidingLayerCount(forChunkIndex index: Int) -> Int {
        if let topology = chunkTopology {
            guard index >= 0 && index < topology.chunks.count else { return 0 }
            return topology.chunks[index].slidingLayers.count
        }
        switch index {
        case 0: return 7
        case 1, 2, 3: return 5
        default: return 0
        }
    }

    /// Number of full-attention layers in the chunk at `index`.
    ///
    /// Reads from `chunkTopology` when present. Falls back to `gemma4-e2b`'s
    /// hardcoded counts: chunk 0 has 1 global, chunks 1-3 each have 2 global.
    /// Returns `0` for chunk indices outside the legacy 4-chunk range when
    /// `chunkTopology` is absent.
    func globalLayerCount(forChunkIndex index: Int) -> Int {
        if let topology = chunkTopology {
            guard index >= 0 && index < topology.chunks.count else { return 0 }
            return topology.chunks[index].globalLayers.count
        }
        switch index {
        case 0: return 1
        case 1, 2, 3: return 2
        default: return 0
        }
    }
}
