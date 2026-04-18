import CoreML
import CryptoKit
import XCTest
@testable import Mocha

final class GoldenBundleTests: XCTestCase {
    func testGoldenBundleGenerationTraceMatchesManifestValidationWhenConfigured() async throws {
        let environment = ProcessInfo.processInfo.environment
        guard let bundlePath = environment["MOCHA_GOLDEN_BUNDLE"] else {
            throw XCTSkip("Set MOCHA_GOLDEN_BUNDLE to run real-bundle golden tests")
        }

        let bundleDirectory = URL(fileURLWithPath: bundlePath, isDirectory: true)
        let engine = try await MochaEngine.load(
            from: bundleDirectory,
            computeUnits: .cpuAndNeuralEngine
        )

        let prompt = environment["MOCHA_GOLDEN_PROMPT"] ?? "Hello"
        if let promptHash = engine.bundle.manifest.validation?.goldenPromptSHA256 {
            XCTAssertEqual(Self.sha256(prompt), promptHash)
        }

        let maxTokens = environment["MOCHA_GOLDEN_MAX_TOKENS"].flatMap(Int.init) ?? 8
        let request = GenerationRequest(prompt: prompt, maxTokens: maxTokens)
        let trace = try await engine.makeSession().generateTrace(request)

        XCTAssertFalse(trace.tokenIDs.isEmpty)
        XCTAssertFalse(trace.text.isEmpty)

        if let goldenFirstToken = engine.bundle.manifest.validation?.goldenFirstToken {
            XCTAssertEqual(Int(trace.tokenIDs[0]), goldenFirstToken)
        }

        let expectedPrefix =
            engine.bundle.manifest.validation?.goldenTextPrefix
            ?? environment["MOCHA_GOLDEN_TEXT_PREFIX"]
        if let prefix = expectedPrefix {
            XCTAssertTrue(
                trace.text.hasPrefix(prefix),
                "Expected generated text to start with \(prefix.debugDescription), got \(trace.text.debugDescription)"
            )
        }
    }

    private static func sha256(_ string: String) -> String {
        let digest = SHA256.hash(data: Data(string.utf8))
        return digest.map { String(format: "%02x", $0) }.joined()
    }
}
