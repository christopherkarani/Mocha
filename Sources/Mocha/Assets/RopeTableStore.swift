import Foundation

/// Preprocessed access to RoPE tables.
///
/// The legacy runtime reparses `.npy` headers on each row lookup. `Mocha`
/// parses the header once at load time and exposes constant-time row copies.
public struct RopeTableStore: Sendable {
    public struct Table: Sendable {
        public enum StorageFormat: Sendable {
            case numpy
            case rawBinary
        }

        public let data: Data
        public let headerSize: Int
        public let rowWidth: Int
        public let format: StorageFormat

        public init(url: URL, rowWidth: Int) throws {
            let data = try Data(contentsOf: url, options: .mappedIfSafe)
            self.data = data
            self.rowWidth = rowWidth
            if url.pathExtension == "npy" {
                self.format = .numpy
                self.headerSize = Table.parseHeaderSize(from: data)
            } else {
                self.format = .rawBinary
                self.headerSize = 0
            }
        }

        private static func parseHeaderSize(from data: Data) -> Int {
            data.withUnsafeBytes { raw in
                let bytes = raw.baseAddress!.assumingMemoryBound(to: UInt8.self)
                return 10 + (Int(bytes[8]) | (Int(bytes[9]) << 8))
            }
        }

        public func copyRow(
            at position: Int,
            into destination: UnsafeMutableRawBufferPointer
        ) {
            let rowBytes = rowWidth * MemoryLayout<UInt16>.stride
            precondition(destination.count >= rowBytes)
            let offset = headerSize + position * rowBytes
            precondition(offset + rowBytes <= data.count)
            _ = data.withUnsafeBytes { raw in
                memcpy(destination.baseAddress!, raw.baseAddress!.advanced(by: offset), rowBytes)
            }
        }
    }

    public let slidingCos: Table?
    public let slidingSin: Table?
    public let fullCos: Table?
    public let fullSin: Table?

    public init(directory: URL, manifest: RuntimeManifest? = nil) throws {
        let rope = manifest?.rope

        func optionalTable(_ name: String, width: Int) throws -> Table? {
            let url = directory.appendingPathComponent(name)
            guard FileManager.default.fileExists(atPath: url.path) else { return nil }
            return try Table(url: url, rowWidth: width)
        }

        func resolveTable(primary: String?, fallbacks: [String], width: Int) throws -> Table? {
            for name in [primary].compactMap({ $0 }) + fallbacks {
                if let table = try optionalTable(name, width: width) {
                    return table
                }
            }
            return nil
        }

        self.slidingCos = try resolveTable(
            primary: rope?.slidingCos,
            fallbacks: ["cos_sliding.bin", "cos_sliding.npy"],
            width: 256
        )
        self.slidingSin = try resolveTable(
            primary: rope?.slidingSin,
            fallbacks: ["sin_sliding.bin", "sin_sliding.npy"],
            width: 256
        )
        self.fullCos = try resolveTable(
            primary: rope?.fullCos,
            fallbacks: ["cos_full.bin", "cos_full.npy"],
            width: 512
        )
        self.fullSin = try resolveTable(
            primary: rope?.fullSin,
            fallbacks: ["sin_full.bin", "sin_full.npy"],
            width: 512
        )
    }
}
