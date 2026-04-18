import XCTest
@testable import Mocha

final class ModelBundleLoadTests: XCTestCase {
    func testLoadRejectsBundleWithoutRuntimeManifest() async throws {
        let directory = try makeTemporaryDirectory()
        await XCTAssertThrowsErrorAsync(try await ModelBundle.load(from: directory))
    }

    private func makeTemporaryDirectory() throws -> URL {
        let directory = FileManager.default.temporaryDirectory
            .appendingPathComponent(UUID().uuidString, isDirectory: true)
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        return directory
    }

    private func XCTAssertThrowsErrorAsync<T>(
        _ expression: @autoclosure () async throws -> T,
        file: StaticString = #filePath,
        line: UInt = #line
    ) async {
        do {
            _ = try await expression()
            XCTFail("Expected expression to throw", file: file, line: line)
        } catch {
        }
    }
}
