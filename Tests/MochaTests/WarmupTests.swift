import XCTest
@testable import Mocha

/// Integration test for the `MochaEngine.warmup(bundleURL:progress:)` API.
///
/// The test requires a real bundle on disk. Set the `MOCHA_BUNDLE_ROOT`
/// environment variable to a directory that contains the
/// `bonsai-chunked-text-int4-gs16-ctx128` bundle. If the variable is absent
/// or the bundle sub-directory does not exist, the test is skipped rather than
/// failed so CI passes on machines without local model assets.
///
/// Example:
/// ```
/// MOCHA_BUNDLE_ROOT=/path/to/conversion/output \
///     swift test --filter WarmupTests
/// ```
@available(iOS 18, macOS 15, *)
final class WarmupTests: XCTestCase {
    private final class LockedBox<Value>: @unchecked Sendable {
        private let lock = NSLock()
        private var value: Value

        init(_ value: Value) {
            self.value = value
        }

        func withValue<R>(_ body: (inout Value) -> R) -> R {
            lock.lock()
            defer { lock.unlock() }
            return body(&value)
        }

        func snapshot() -> Value {
            lock.lock()
            defer { lock.unlock() }
            return value
        }
    }

    // MARK: - Helpers

    private static let bundleName = "bonsai-chunked-text-int4-gs16-ctx128"

    private func bundleURL() throws -> URL? {
        let env = ProcessInfo.processInfo.environment

        // Primary gate: MOCHA_BUNDLE_ROOT points to a directory that contains
        // the named bundle as a sub-directory.
        if let root = env["MOCHA_BUNDLE_ROOT"] {
            let candidate = URL(fileURLWithPath: root, isDirectory: true)
                .appendingPathComponent(Self.bundleName, isDirectory: true)
            if FileManager.default.fileExists(atPath: candidate.path) {
                return candidate
            }
        }

        // Secondary gate: allow a direct path via MOCHA_WARMUP_BUNDLE.
        if let direct = env["MOCHA_WARMUP_BUNDLE"] {
            let candidate = URL(fileURLWithPath: direct, isDirectory: true)
            if FileManager.default.fileExists(atPath: candidate.path) {
                return candidate
            }
        }

        return nil
    }

    // MARK: - Tests

    func testWarmupEmitsFinishedProgressAndReturnsBundle() async throws {
        guard let url = try bundleURL() else {
            throw XCTSkip(
                "Bundle '\(Self.bundleName)' not found. " +
                "Set MOCHA_BUNDLE_ROOT or MOCHA_WARMUP_BUNDLE to enable this test."
            )
        }

        let engine = try await MochaEngine.load(from: url, computeUnits: .cpuAndNeuralEngine)

        let progressEvents = LockedBox<[MochaEngine.WarmupProgress]>([])

        let bundle = try await engine.warmup(
            bundleURL: url,
            computeUnits: .cpuAndNeuralEngine
        ) { event in
            progressEvents.withValue { $0.append(event) }
        }

        // The returned bundle must be a valid, loaded bundle.
        XCTAssertFalse(bundle.directory.path.isEmpty)

        // At least one progress event must have been emitted.
        let recordedEvents = progressEvents.snapshot()
        XCTAssertFalse(recordedEvents.isEmpty, "Expected at least one progress event")

        // The final event must satisfy the finished contract.
        guard let last = recordedEvents.last else {
            XCTFail("No progress events were emitted")
            return
        }

        XCTAssertTrue(
            last.isFinished,
            "Last progress event must be finished; got completedArtifacts=\(last.completedArtifacts) " +
            "totalArtifacts=\(last.totalArtifacts) currentArtifact=\(String(describing: last.currentArtifact))"
        )
        XCTAssertEqual(
            last.completedArtifacts,
            last.totalArtifacts,
            "completedArtifacts must equal totalArtifacts on the final event"
        )
        XCTAssertNil(last.currentArtifact, "currentArtifact must be nil on the final event")
        XCTAssertEqual(last.fraction, 1.0, accuracy: 0.001)
    }

    func testWarmupProgressFractionIsMonotonicallyIncreasing() async throws {
        guard let url = try bundleURL() else {
            throw XCTSkip(
                "Bundle '\(Self.bundleName)' not found. " +
                "Set MOCHA_BUNDLE_ROOT or MOCHA_WARMUP_BUNDLE to enable this test."
            )
        }

        let engine = try await MochaEngine.load(from: url, computeUnits: .cpuAndNeuralEngine)

        let fractions = LockedBox<[Double]>([])

        _ = try await engine.warmup(bundleURL: url) { event in
            fractions.withValue { $0.append(event.fraction) }
        }

        let recordedFractions = fractions.snapshot()
        XCTAssertFalse(recordedFractions.isEmpty)

        // Each successive fraction must be >= the previous one.
        for i in 1..<recordedFractions.count {
            XCTAssertGreaterThanOrEqual(
                recordedFractions[i], recordedFractions[i - 1],
                "Fraction decreased at index \(i): \(recordedFractions[i - 1]) → \(recordedFractions[i])"
            )
        }

        // Final fraction must be 1.0.
        XCTAssertEqual(recordedFractions.last ?? 0, 1.0, accuracy: 0.001)
    }

    // MARK: - WarmupProgress unit tests (no bundle required)

    func testWarmupProgressFractionComputedCorrectly() {
        let event = MochaEngine.WarmupProgress(
            completedArtifacts: 3,
            totalArtifacts: 8,
            currentArtifact: "chunk3.mlmodelc"
        )
        XCTAssertEqual(event.fraction, 3.0 / 8.0, accuracy: 0.0001)
        XCTAssertFalse(event.isFinished)
    }

    func testWarmupProgressIsFinishedWhenAllArtifactsDoneAndCurrentIsNil() {
        let event = MochaEngine.WarmupProgress(
            completedArtifacts: 8,
            totalArtifacts: 8,
            currentArtifact: nil
        )
        XCTAssertTrue(event.isFinished)
        XCTAssertEqual(event.fraction, 1.0, accuracy: 0.0001)
    }

    func testWarmupProgressNotFinishedWhenCurrentArtifactIsSet() {
        let event = MochaEngine.WarmupProgress(
            completedArtifacts: 8,
            totalArtifacts: 8,
            currentArtifact: "chunk8.mlmodelc"
        )
        XCTAssertFalse(event.isFinished)
    }

    func testWarmupProgressFractionIsOneWhenTotalIsZero() {
        let event = MochaEngine.WarmupProgress(
            completedArtifacts: 0,
            totalArtifacts: 0,
            currentArtifact: nil
        )
        XCTAssertEqual(event.fraction, 1.0, accuracy: 0.0001)
        XCTAssertTrue(event.isFinished)
    }

    func testWarmupProgressEquality() {
        let a = MochaEngine.WarmupProgress(completedArtifacts: 2, totalArtifacts: 4, currentArtifact: "chunk2.mlmodelc")
        let b = MochaEngine.WarmupProgress(completedArtifacts: 2, totalArtifacts: 4, currentArtifact: "chunk2.mlmodelc")
        let c = MochaEngine.WarmupProgress(completedArtifacts: 3, totalArtifacts: 4, currentArtifact: nil)
        XCTAssertEqual(a, b)
        XCTAssertNotEqual(a, c)
    }
}
