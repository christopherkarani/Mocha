import Foundation

public enum RuntimeValidationError: Error {
    case missingManifest(URL)
    case tokenizerMissing(URL)
    case decodeArtifactsMissing
    case requiredArtifactMissing(URL)
    case unsupportedRuntimeMode(RuntimeManifest.RuntimeMode)
    case invalidDecodeChunkCount(actual: Int)
    case invalidPrefillChunkCount(actual: Int)
    case invalidPrefillSequenceLength
    case invalidMonolithicContract
    case invalidChunkTopology(String)
}

/// Static validation for runtime bundle shape before inference begins.
public enum RuntimeValidator {
    public static func validate(bundle: ModelBundle) throws {
        let manifest = bundle.manifest
        let tokenizerPath = bundle.directory.appendingPathComponent(manifest.tokenizer.path)
        guard FileManager.default.fileExists(atPath: tokenizerPath.path) else {
            throw RuntimeValidationError.tokenizerMissing(tokenizerPath)
        }

        switch manifest.runtimeMode {
        case .chunkedSWA, .chunkedText, .chunkedSWAMultimodal:
            try validateChunkedManifest(manifest, in: bundle.directory, runtimeMode: manifest.runtimeMode)
        case .monolithic:
            try validateMonolithicManifest(manifest, in: bundle.directory)
        default:
            throw RuntimeValidationError.unsupportedRuntimeMode(manifest.runtimeMode)
        }

        if manifest.vision?.enabled == true {
            guard let reference = manifest.vision?.model,
                  artifactURL(named: reference, in: bundle.directory) != nil else {
                throw RuntimeValidationError.requiredArtifactMissing(
                    bundle.directory.appendingPathComponent(manifest.vision?.model ?? "vision")
                )
            }
        }
    }

    private static func validateChunkedManifest(
        _ manifest: RuntimeManifest,
        in directory: URL,
        runtimeMode: RuntimeManifest.RuntimeMode
    ) throws {
        guard let decode = manifest.decode, !decode.chunks.isEmpty else {
            throw RuntimeValidationError.decodeArtifactsMissing
        }
        let expectedChunkCount: Int
        if let topology = manifest.chunkTopology {
            expectedChunkCount = topology.chunks.count
        } else {
            expectedChunkCount = 4
        }
        guard decode.chunks.count == expectedChunkCount else {
            throw RuntimeValidationError.invalidDecodeChunkCount(actual: decode.chunks.count)
        }

        if let topology = manifest.chunkTopology, let numLayers = manifest.numLayers {
            if let issue = validateChunkTopologyConsistency(
                topology: topology,
                decodeChunkCount: decode.chunks.count,
                numLayers: numLayers
            ) {
                throw RuntimeValidationError.invalidChunkTopology(issue)
            }
        }

        try validateArtifacts(named: decode.chunks, in: directory)

        if let prefill = manifest.prefill {
            guard prefill.chunks.count == expectedChunkCount else {
                throw RuntimeValidationError.invalidPrefillChunkCount(actual: prefill.chunks.count)
            }
            guard let sequenceLength = prefill.sequenceLength, sequenceLength > 0 else {
                throw RuntimeValidationError.invalidPrefillSequenceLength
            }
            try validateArtifacts(named: prefill.chunks, in: directory)
        }

        if let embeddings = manifest.embeddings {
            try validateArtifacts(
                named: [
                    embeddings.tokenTable,
                    embeddings.tokenScales,
                ] + [embeddings.perLayerTable, embeddings.perLayerScales].compactMap { $0 },
                in: directory,
                allowModelArtifacts: false
            )
        }

        if let rope = manifest.rope {
            let ropeArtifacts: [String]
            switch runtimeMode {
            case .chunkedText:
                ropeArtifacts = [rope.fullCos, rope.fullSin].compactMap { $0 }
            default:
                ropeArtifacts = [rope.slidingCos, rope.slidingSin, rope.fullCos, rope.fullSin].compactMap { $0 }
            }
            try validateArtifacts(
                named: ropeArtifacts,
                in: directory,
                allowModelArtifacts: false
            )
        }
    }

    /// Validate that a `ChunkTopology` is internally consistent and matches the
    /// declared decode chunk count + total layer count.
    ///
    /// Returns `nil` when valid, or a single human-readable description of the
    /// first inconsistency found (chunk count mismatch, out-of-range index,
    /// duplicate, missing). Designed to be called from `validateChunkedManifest`
    /// when `manifest.chunkTopology` is present.
    ///
    /// Made `internal` (not `private`) so tests can exercise it without a real
    /// `ModelBundle` on disk.
    static func validateChunkTopologyConsistency(
        topology: RuntimeManifest.ChunkTopology,
        decodeChunkCount: Int,
        numLayers: Int
    ) -> String? {
        if topology.chunks.count != decodeChunkCount {
            return "chunk count mismatch: chunk_topology declares \(topology.chunks.count) chunk(s) but decode.chunks lists \(decodeChunkCount)"
        }

        var seen: Set<Int> = []
        for chunk in topology.chunks {
            for layer in chunk.slidingLayers + chunk.globalLayers {
                if layer < 0 || layer >= numLayers {
                    return "chunk_topology layer index \(layer) in '\(chunk.name)' is out of range [0, \(numLayers))"
                }
                if !seen.insert(layer).inserted {
                    return "chunk_topology layer index \(layer) in '\(chunk.name)' is duplicate"
                }
            }
        }

        if seen.count != numLayers {
            let missing = (0..<numLayers).filter { !seen.contains($0) }.sorted()
            return "chunk_topology is missing layer index/indices \(missing)"
        }

        return nil
    }

    private static func validateMonolithicManifest(
        _ manifest: RuntimeManifest,
        in directory: URL
    ) throws {
        guard let monolithic = manifest.monolithic else {
            throw RuntimeValidationError.requiredArtifactMissing(
                directory.appendingPathComponent("monolithic.model")
            )
        }
        guard artifactURL(named: monolithic.model, in: directory) != nil else {
            throw RuntimeValidationError.requiredArtifactMissing(
                directory.appendingPathComponent(monolithic.model)
            )
        }
        let requiredInputs = ["input_ids", "position_ids", "causal_mask", "update_mask"]
        let requiredOutputs = ["token_id", "token_logit"]
        guard Set(requiredInputs).isSubset(of: Set(monolithic.inputs)),
              Set(requiredOutputs).isSubset(of: Set(monolithic.outputs)),
              !(monolithic.states?.isEmpty ?? true) else {
            throw RuntimeValidationError.invalidMonolithicContract
        }
    }

    private static func validateArtifacts(
        named artifacts: [String],
        in directory: URL,
        allowModelArtifacts: Bool = true
    ) throws {
        for artifact in artifacts {
            let url = allowModelArtifacts
                ? artifactURL(named: artifact, in: directory)
                : plainArtifactURL(named: artifact, in: directory)
            guard url != nil else {
                throw RuntimeValidationError.requiredArtifactMissing(directory.appendingPathComponent(artifact))
            }
        }
    }

    private static func artifactURL(named artifact: String, in directory: URL) -> URL? {
        let candidate = directory.appendingPathComponent(artifact)
        if FileManager.default.fileExists(atPath: candidate.path) {
            return candidate
        }

        let baseName = candidate.deletingPathExtension().lastPathComponent
        let compiled = directory.appendingPathComponent("\(baseName).mlmodelc")
        if FileManager.default.fileExists(atPath: compiled.path) {
            return compiled
        }

        let package = directory.appendingPathComponent("\(baseName).mlpackage")
        if FileManager.default.fileExists(atPath: package.path) {
            return package
        }

        return nil
    }

    private static func plainArtifactURL(named artifact: String, in directory: URL) -> URL? {
        let candidate = directory.appendingPathComponent(artifact)
        guard FileManager.default.fileExists(atPath: candidate.path) else {
            return nil
        }
        return candidate
    }
}
