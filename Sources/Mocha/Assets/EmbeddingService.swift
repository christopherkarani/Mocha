import Accelerate
import Foundation

/// Direct-write embedding service for the rewrite package.
///
/// The current package returns newly allocated `MLMultiArray` objects for single
/// token lookups. `Mocha` flips the ownership model: the caller owns the
/// destination buffer and this service writes directly into it.
public final class EmbeddingService: @unchecked Sendable {
    public enum TableKind: Sendable {
        case token
        case perLayer
    }

    private let tokenData: Data
    private let tokenScales: Data
    private let tokenDim: Int
    private let tokenScale: Float

    private let perLayerData: Data?
    private let perLayerScales: Data?
    private let perLayerDim: Int?
    private let perLayerScale: Float

    /// Reusable Float32 scratch buffer for vectorized embedding lookup.
    /// Sized to max(tokenDim, perLayerDim) and reused across calls to avoid
    /// per-call heap allocations.
    private var f32Scratch: [Float]

    private init(
        tokenData: Data,
        tokenScales: Data,
        tokenDim: Int,
        tokenScale: Float,
        perLayerData: Data?,
        perLayerScales: Data?,
        perLayerDim: Int?,
        perLayerScale: Float
    ) {
        self.tokenData = tokenData
        self.tokenScales = tokenScales
        self.tokenDim = tokenDim
        self.tokenScale = tokenScale
        self.perLayerData = perLayerData
        self.perLayerScales = perLayerScales
        self.perLayerDim = perLayerDim
        self.perLayerScale = perLayerScale
        self.f32Scratch = [Float](repeating: 0, count: max(tokenDim, perLayerDim ?? 0))
    }

    public init(
        directory: URL,
        descriptor: ModelDescriptor,
        manifest: RuntimeManifest? = nil,
        tokenScale: Float = 1.0,
        perLayerScale: Float = 1.0
    ) throws {
        let embeddings = manifest?.embeddings
        let tokenTableURL = directory.appendingPathComponent(embeddings?.tokenTable ?? "embed_tokens_q8.bin")
        let tokenScalesURL = directory.appendingPathComponent(embeddings?.tokenScales ?? "embed_tokens_scales.bin")

        let tokenData = try Data(
            contentsOf: tokenTableURL,
            options: .mappedIfSafe
        )
        let tokenScales = try Data(
            contentsOf: tokenScalesURL,
            options: .mappedIfSafe
        )
        let resolvedTokenDim = descriptor.hiddenSize
        let resolvedTokenScale = embeddings?.tokenScale ?? tokenScale

        let perLayerTableURL = embeddings?.perLayerTable.map(directory.appendingPathComponent(_:))
            ?? directory.appendingPathComponent("embed_tokens_per_layer_q8.bin")
        let perLayerScalesURL = embeddings?.perLayerScales.map(directory.appendingPathComponent(_:))
            ?? directory.appendingPathComponent("embed_tokens_per_layer_scales.bin")
        let perLayerData: Data?
        let perLayerScales: Data?
        let resolvedPerLayerDim: Int?
        if FileManager.default.fileExists(atPath: perLayerTableURL.path),
           FileManager.default.fileExists(atPath: perLayerScalesURL.path),
           descriptor.perLayerDim > 0,
           descriptor.numLayers > 0 {
            perLayerData = try Data(contentsOf: perLayerTableURL, options: .mappedIfSafe)
            perLayerScales = try Data(contentsOf: perLayerScalesURL, options: .mappedIfSafe)
            resolvedPerLayerDim = descriptor.perLayerDim * descriptor.numLayers
        } else {
            perLayerData = nil
            perLayerScales = nil
            resolvedPerLayerDim = nil
        }
        let resolvedPerLayerScale = embeddings?.perLayerScale ?? perLayerScale

        self.tokenData = tokenData
        self.tokenScales = tokenScales
        self.tokenDim = resolvedTokenDim
        self.tokenScale = resolvedTokenScale
        self.perLayerData = perLayerData
        self.perLayerScales = perLayerScales
        self.perLayerDim = resolvedPerLayerDim
        self.perLayerScale = resolvedPerLayerScale
        self.f32Scratch = [Float](repeating: 0, count: max(descriptor.hiddenSize, resolvedPerLayerDim ?? 0))
    }

    public func writeTokenEmbedding(
        tokenID: Int,
        into destination: UnsafeMutableBufferPointer<Float>
    ) {
        precondition(destination.count >= tokenDim)
        write(
            tokenID: tokenID,
            table: tokenData,
            scales: tokenScales,
            dim: tokenDim,
            scaleMultiplier: tokenScale,
            into: destination
        )
    }

    public func writePerLayerEmbedding(
        tokenID: Int,
        into destination: UnsafeMutableBufferPointer<Float>
    ) {
        guard let perLayerData, let perLayerScales, let perLayerDim else {
            preconditionFailure("Per-layer embeddings are not available")
        }
        precondition(destination.count >= perLayerDim)
        write(
            tokenID: tokenID,
            table: perLayerData,
            scales: perLayerScales,
            dim: perLayerDim,
            scaleMultiplier: perLayerScale,
            into: destination
        )
    }

    public func writeTokenEmbeddings(
        tokenIDs: UnsafeBufferPointer<Int32>,
        into destination: UnsafeMutableBufferPointer<Float>,
        stride: Int
    ) {
        precondition(stride >= tokenDim)
        precondition(destination.count >= tokenIDs.count * stride)
        for (index, tokenID) in tokenIDs.enumerated() {
            let start = index * stride
            let slice = UnsafeMutableBufferPointer(
                start: destination.baseAddress!.advanced(by: start),
                count: tokenDim
            )
            writeTokenEmbedding(tokenID: Int(tokenID), into: slice)
        }
    }

    public func writeTokenEmbeddingFP16(
        tokenID: Int,
        into destination: UnsafeMutableBufferPointer<UInt16>
    ) {
        precondition(destination.count >= tokenDim)
        writeFP16(
            tokenID: tokenID,
            table: tokenData,
            scales: tokenScales,
            dim: tokenDim,
            scaleMultiplier: tokenScale,
            into: destination
        )
    }

    public func writePerLayerEmbeddingFP16(
        tokenID: Int,
        into destination: UnsafeMutableBufferPointer<UInt16>
    ) {
        guard let perLayerData, let perLayerScales, let perLayerDim else {
            preconditionFailure("Per-layer embeddings are not available")
        }
        precondition(destination.count >= perLayerDim)
        writeFP16(
            tokenID: tokenID,
            table: perLayerData,
            scales: perLayerScales,
            dim: perLayerDim,
            scaleMultiplier: perLayerScale,
            into: destination
        )
    }

    public func writeTokenEmbeddingsFP16(
        tokenIDs: UnsafeBufferPointer<Int32>,
        into destination: UnsafeMutableBufferPointer<UInt16>,
        stride: Int
    ) {
        precondition(stride >= tokenDim)
        precondition(destination.count >= tokenIDs.count * stride)
        for (index, tokenID) in tokenIDs.enumerated() {
            let start = index * stride
            let slice = UnsafeMutableBufferPointer(
                start: destination.baseAddress!.advanced(by: start),
                count: tokenDim
            )
            writeTokenEmbeddingFP16(tokenID: Int(tokenID), into: slice)
        }
    }

    private func write(
        tokenID: Int,
        table: Data,
        scales: Data,
        dim: Int,
        scaleMultiplier: Float,
        into destination: UnsafeMutableBufferPointer<Float>
    ) {
        table.withUnsafeBytes { tableRaw in
            scales.withUnsafeBytes { scaleRaw in
                let values = tableRaw.baseAddress!.assumingMemoryBound(to: Int8.self)
                let scaleValues = scaleRaw.baseAddress!.assumingMemoryBound(to: UInt16.self)
                let row = values.advanced(by: tokenID * dim)
                let rowScale = Float(Float16(bitPattern: scaleValues[tokenID]))
                let dequant = rowScale / 127.0 * scaleMultiplier

                // Vectorized: INT8 -> Float32 conversion into destination
                for i in 0..<dim {
                    destination[i] = Float(row[i])
                }

                // Vectorized: scale all elements using vDSP
                var scale = dequant
                vDSP_vsmul(destination.baseAddress!, 1, &scale,
                           destination.baseAddress!, 1, vDSP_Length(dim))
            }
        }
    }

    private func writeFP16(
        tokenID: Int,
        table: Data,
        scales: Data,
        dim: Int,
        scaleMultiplier: Float,
        into destination: UnsafeMutableBufferPointer<UInt16>
    ) {
        table.withUnsafeBytes { tableRaw in
            scales.withUnsafeBytes { scaleRaw in
                let values = tableRaw.baseAddress!.assumingMemoryBound(to: Int8.self)
                let scaleValues = scaleRaw.baseAddress!.assumingMemoryBound(to: UInt16.self)
                let row = values.advanced(by: tokenID * dim)
                let rowScale = Float(Float16(bitPattern: scaleValues[tokenID]))
                let dequant = rowScale / 127.0 * scaleMultiplier

                // Vectorized: INT8 -> Float32 conversion
                for i in 0..<dim {
                    f32Scratch[i] = Float(row[i])
                }

                // Vectorized: scale all elements using vDSP
                var scale = dequant
                f32Scratch.withUnsafeMutableBufferPointer { buf in
                    vDSP_vsmul(buf.baseAddress!, 1, &scale,
                               buf.baseAddress!, 1, vDSP_Length(dim))
                }

                // Vectorized: Float32 -> Float16 conversion via vImage
                f32Scratch.withUnsafeMutableBufferPointer { src in
                    var srcBuf = vImage_Buffer(
                        data: UnsafeMutableRawPointer(src.baseAddress!),
                        height: 1, width: vImagePixelCount(dim),
                        rowBytes: dim * MemoryLayout<Float>.stride
                    )
                    var dstBuf = vImage_Buffer(
                        data: UnsafeMutableRawPointer(destination.baseAddress!),
                        height: 1, width: vImagePixelCount(dim),
                        rowBytes: dim * MemoryLayout<UInt16>.stride
                    )
                    vImageConvert_PlanarFtoPlanar16F(&srcBuf, &dstBuf, vImage_Flags(kvImageNoFlags))
                }
            }
        }
    }
}

extension EmbeddingService {
    static func testing(vocabSize: Int, descriptor: ModelDescriptor) -> EmbeddingService {
        let tokenDim = descriptor.hiddenSize
        let tokenData = Data(repeating: 0, count: vocabSize * tokenDim)
        let tokenScales = Data(
            repeating: 0,
            count: vocabSize * MemoryLayout<UInt16>.stride
        )

        let totalPerLayerDim = descriptor.perLayerDim > 0 && descriptor.numLayers > 0
            ? descriptor.perLayerDim * descriptor.numLayers
            : 0
        let perLayerData = totalPerLayerDim > 0
            ? Data(repeating: 0, count: vocabSize * totalPerLayerDim)
            : nil
        let perLayerScales = totalPerLayerDim > 0
            ? Data(repeating: 0, count: vocabSize * MemoryLayout<UInt16>.stride)
            : nil

        return EmbeddingService(
            tokenData: tokenData,
            tokenScales: tokenScales,
            tokenDim: tokenDim,
            tokenScale: 1.0,
            perLayerData: perLayerData,
            perLayerScales: perLayerScales,
            perLayerDim: totalPerLayerDim > 0 ? totalPerLayerDim : nil,
            perLayerScale: 1.0
        )
    }
}
