import XCTest
@testable import Mocha

final class BenchmarkEvaluatorTests: XCTestCase {
    func testAggregateComputesSummaryValues() throws {
        let snapshots = [
            BenchmarkSnapshot(
                modelName: "Qwen",
                runtimeMode: "monolithic",
                promptTokens: 4,
                generatedTokens: 8,
                tokensPerSecond: 50,
                timeToFirstTokenSeconds: 2.0,
                peakMemoryBytes: nil,
                promptSHA256: "abc",
                requestedMaxTokens: 16
            ),
            BenchmarkSnapshot(
                modelName: "Qwen",
                runtimeMode: "monolithic",
                promptTokens: 4,
                generatedTokens: 10,
                tokensPerSecond: 60,
                timeToFirstTokenSeconds: 3.0,
                peakMemoryBytes: nil,
                promptSHA256: "abc",
                requestedMaxTokens: 16
            ),
        ]

        let aggregate = try XCTUnwrap(
            BenchmarkEvaluator.aggregate(
                prompt: "Hello",
                maxTokens: 16,
                snapshots: snapshots,
                diagnostics: RuntimeDiagnostics()
            )
        )

        XCTAssertEqual(aggregate.averageTokensPerSecond, 55, accuracy: 0.0001)
        XCTAssertEqual(aggregate.bestTokensPerSecond, 60, accuracy: 0.0001)
        XCTAssertEqual(aggregate.worstTokensPerSecond, 50, accuracy: 0.0001)
        XCTAssertEqual(try XCTUnwrap(aggregate.averageTimeToFirstTokenSeconds), 2.5, accuracy: 0.0001)
        XCTAssertEqual(try XCTUnwrap(aggregate.worstTimeToFirstTokenSeconds), 3.0, accuracy: 0.0001)
        XCTAssertEqual(aggregate.totalGeneratedTokens, 18)
        XCTAssertEqual(aggregate.rounds, 2)
        XCTAssertNil(aggregate.speculativeProfile)
    }

    func testEvaluateFlagsThresholdAndBaselineFailures() {
        let current = BenchmarkAggregate(
            modelName: "Qwen",
            runtimeMode: "monolithic",
            prompt: "Hello",
            maxTokens: 16,
            rounds: 2,
            averageTokensPerSecond: 40,
            bestTokensPerSecond: 42,
            worstTokensPerSecond: 38,
            averageTimeToFirstTokenSeconds: 5.0,
            worstTimeToFirstTokenSeconds: 5.5,
            coldStartTTFTSeconds: 10.0,
            averageWarmTTFTSeconds: 5.0,
            averageWarmDecodeTokensPerSecond: 40.0,
            averageWarmEndToEndTokensPerSecond: 36.0,
            totalGeneratedTokens: 16,
            snapshots: [],
            diagnostics: RuntimeDiagnostics(outputBackingStats: [
                "hidden": OutputBackingStat(featureName: "hidden", requests: 2, hits: 0, fallbacks: 2),
            ])
        )
        let baseline = BenchmarkAggregate(
            modelName: "Qwen",
            runtimeMode: "monolithic",
            prompt: "Hello",
            maxTokens: 16,
            rounds: 2,
            averageTokensPerSecond: 80,
            bestTokensPerSecond: 82,
            worstTokensPerSecond: 78,
            averageTimeToFirstTokenSeconds: 2.0,
            worstTimeToFirstTokenSeconds: 2.3,
            coldStartTTFTSeconds: 4.0,
            averageWarmTTFTSeconds: 2.0,
            averageWarmDecodeTokensPerSecond: 80.0,
            averageWarmEndToEndTokensPerSecond: 76.0,
            totalGeneratedTokens: 16,
            snapshots: [],
            diagnostics: nil
        )

        let failures = BenchmarkEvaluator.evaluate(
            aggregate: current,
            thresholds: BenchmarkThresholds(
                minAverageTokensPerSecond: 45,
                maxAverageTimeToFirstTokenSeconds: 4.0,
                maxOutputBackingFallbacks: 1,
                minAverageThroughputRatioVsBaseline: 0.75,
                maxAverageTTFTRatioVsBaseline: 2.0
            ),
            baseline: baseline
        )

        XCTAssertEqual(failures.count, 5)
        XCTAssertTrue(failures.contains { $0.contains("average tok/s") })
        XCTAssertTrue(failures.contains { $0.contains("average TTFT") })
        XCTAssertTrue(failures.contains { $0.contains("output backing fallbacks") })
        XCTAssertTrue(failures.contains { $0.contains("ratio vs baseline") })
    }

    func testRuntimeDiagnosticsDerivesHitRates() {
        let diagnostics = RuntimeDiagnostics(outputBackingStats: [
            "hidden": OutputBackingStat(featureName: "hidden", requests: 4, hits: 3, fallbacks: 1),
            "kv": OutputBackingStat(featureName: "kv", requests: 2, hits: 0, fallbacks: 2),
        ])

        XCTAssertEqual(diagnostics.totalRequests, 6)
        XCTAssertEqual(diagnostics.totalHits, 3)
        XCTAssertEqual(diagnostics.totalFallbacks, 3)
        XCTAssertEqual(try XCTUnwrap(diagnostics.overallHitRate), 0.5, accuracy: 0.0001)
        XCTAssertEqual(try XCTUnwrap(diagnostics.hitRate(for: "hidden")), 0.75, accuracy: 0.0001)
        XCTAssertEqual(try XCTUnwrap(diagnostics.hitRate(for: "kv")), 0.0, accuracy: 0.0001)
        XCTAssertNil(diagnostics.hitRate(for: "missing"))
    }

    func testTurboQuantProfileParsesDiagnosticsAndRecommendsUniform3Bit() throws {
        let diagnostics = RuntimeDiagnostics(notes: [
            "runtime.turbo_quant.profile.sample_token_count": "16",
            "runtime.turbo_quant.profile.profiled_head_count": "32",
            "runtime.turbo_quant.profile.head_dimension": "64",
            "runtime.turbo_quant.profile.key_average_norm": "4.0",
            "runtime.turbo_quant.profile.value_average_norm": "0.8",
            "runtime.turbo_quant.profile.kv_norm_ratio": "5.0",
            "runtime.turbo_quant.profile.key_average_outlier_ratio": "0.020000",
            "runtime.turbo_quant.profile.key_max_outlier_ratio": "0.062500",
            "runtime.turbo_quant.profile.key_outlier_threshold_multiplier": "3.000",
        ])

        let profile = try XCTUnwrap(TurboQuantProfile(diagnostics: diagnostics))

        XCTAssertEqual(profile.sampleTokenCount, 16)
        XCTAssertEqual(profile.profiledHeadCount, 32)
        XCTAssertEqual(profile.headDimension, 64)
        XCTAssertEqual(profile.keyValueNormRatio, 5.0, accuracy: 0.0001)
        XCTAssertEqual(profile.recommendation.keyMode, .uniform)
        XCTAssertEqual(profile.recommendation.keyBits, 3)
        XCTAssertEqual(profile.recommendation.valueBits, 3)
        XCTAssertNil(profile.recommendation.keyOutlierBits)
    }

    func testTurboQuantProfileRecommendsMixedKeysForElevatedOutlierRatio() throws {
        let diagnostics = RuntimeDiagnostics(notes: [
            "runtime.turbo_quant.profile.sample_token_count": "32",
            "runtime.turbo_quant.profile.profiled_head_count": "48",
            "runtime.turbo_quant.profile.head_dimension": "128",
            "runtime.turbo_quant.profile.key_average_norm": "9.0",
            "runtime.turbo_quant.profile.value_average_norm": "1.5",
            "runtime.turbo_quant.profile.kv_norm_ratio": "6.0",
            "runtime.turbo_quant.profile.key_average_outlier_ratio": "0.180000",
            "runtime.turbo_quant.profile.key_max_outlier_ratio": "0.250000",
            "runtime.turbo_quant.profile.key_outlier_threshold_multiplier": "3.000",
        ])

        let profile = try XCTUnwrap(TurboQuantProfile(diagnostics: diagnostics))

        XCTAssertEqual(profile.recommendation.keyMode, .mixed)
        XCTAssertEqual(profile.recommendation.keyBits, 3)
        XCTAssertEqual(profile.recommendation.valueBits, 3)
        XCTAssertEqual(profile.recommendation.keyOutlierBits, 8)
        XCTAssertEqual(
            try XCTUnwrap(profile.recommendation.keyOutlierThresholdMultiplier),
            3.0,
            accuracy: 0.0001
        )
        XCTAssertEqual(
            try XCTUnwrap(profile.recommendation.keyMaxOutlierRatio),
            0.20,
            accuracy: 0.0001
        )
    }

    func testAggregateIncludesTurboQuantProfileWhenDiagnosticsContainNotes() throws {
        let snapshots = [
            BenchmarkSnapshot(
                modelName: "Qwen",
                runtimeMode: "chunked",
                promptTokens: 8,
                generatedTokens: 4,
                tokensPerSecond: 40,
                timeToFirstTokenSeconds: 1.5,
                peakMemoryBytes: nil
            ),
        ]
        let diagnostics = RuntimeDiagnostics(notes: [
            "runtime.turbo_quant.profile.sample_token_count": "8",
            "runtime.turbo_quant.profile.profiled_head_count": "24",
            "runtime.turbo_quant.profile.head_dimension": "64",
            "runtime.turbo_quant.profile.key_average_norm": "24.0",
            "runtime.turbo_quant.profile.value_average_norm": "1.0",
            "runtime.turbo_quant.profile.kv_norm_ratio": "24.0",
            "runtime.turbo_quant.profile.key_average_outlier_ratio": "0.040000",
            "runtime.turbo_quant.profile.key_max_outlier_ratio": "0.080000",
            "runtime.turbo_quant.profile.key_outlier_threshold_multiplier": "3.000",
        ])

        let aggregate = try XCTUnwrap(
            BenchmarkEvaluator.aggregate(
                prompt: "Hello",
                maxTokens: 8,
                snapshots: snapshots,
                diagnostics: diagnostics
            )
        )

        let profile = try XCTUnwrap(aggregate.turboQuantProfile)
        XCTAssertEqual(profile.recommendation.keyMode, .uniform)
        XCTAssertEqual(profile.recommendation.keyBits, 6)
        XCTAssertEqual(profile.recommendation.valueBits, 3)
    }

    func testSpeculativeProfileParsesDiagnosticsAndMarksProductiveState() throws {
        let diagnostics = RuntimeDiagnostics(
            notes: [
                "runtime.speculative.available": "true",
                "runtime.speculative.loaded": "true",
                "runtime.speculative.used": "true",
                "runtime.speculative.orchestration_state": "active",
                "runtime.speculative.rounds": "6",
                "runtime.speculative.drafted_tokens": "18",
                "runtime.speculative.accepted_draft_tokens": "14",
                "runtime.speculative.acceptance_rate": "0.7778",
                "runtime.speculative.verify_mask_delta_hits": "9",
                "runtime.speculative.verify_mask_rebuilds": "1",
            ],
            chunkTimings: [
                "verify:chunk1": ChunkTimingStat(
                    stage: .verify,
                    artifact: "chunk1",
                    calls: 6,
                    totalDurationSeconds: 0.030,
                    minDurationSeconds: 0.004,
                    maxDurationSeconds: 0.006,
                    lastDurationSeconds: 0.005
                ),
                "verify:chunk2": ChunkTimingStat(
                    stage: .verify,
                    artifact: "chunk2",
                    calls: 6,
                    totalDurationSeconds: 0.042,
                    minDurationSeconds: 0.006,
                    maxDurationSeconds: 0.008,
                    lastDurationSeconds: 0.007
                ),
            ]
        )

        let profile = try XCTUnwrap(SpeculativeProfile(diagnostics: diagnostics))

        XCTAssertEqual(profile.available, true)
        XCTAssertEqual(profile.loaded, true)
        XCTAssertEqual(profile.used, true)
        XCTAssertEqual(profile.rounds, 6)
        XCTAssertEqual(profile.draftedTokens, 18)
        XCTAssertEqual(profile.acceptedDraftTokens, 14)
        XCTAssertEqual(try XCTUnwrap(profile.acceptanceRate), 0.7778, accuracy: 0.0001)
        XCTAssertEqual(try XCTUnwrap(profile.verifyMaskDeltaRate), 0.9, accuracy: 0.0001)
        XCTAssertEqual(profile.verifyChunkCalls, 12)
        XCTAssertEqual(try XCTUnwrap(profile.averageVerifyChunkMilliseconds), 6.0, accuracy: 0.0001)
        XCTAssertEqual(profile.assessment.status, .productive)
    }

    func testSpeculativeProfileMarksLoadedButInactiveLane() throws {
        let diagnostics = RuntimeDiagnostics(notes: [
            "runtime.speculative.available": "true",
            "runtime.speculative.loaded": "true",
            "runtime.speculative.used": "false",
            "runtime.speculative.orchestration_state": "inactive",
            "runtime.speculative.rounds": "0",
            "runtime.speculative.drafted_tokens": "0",
            "runtime.speculative.accepted_draft_tokens": "0",
            "runtime.speculative.acceptance_rate": "n/a",
        ])

        let profile = try XCTUnwrap(SpeculativeProfile(diagnostics: diagnostics))

        XCTAssertEqual(profile.assessment.status, .inactive)
        XCTAssertTrue(profile.assessment.reason.contains("never committed"))
    }

    func testAggregateIncludesSpeculativeProfileWhenDiagnosticsContainNotes() throws {
        let snapshots = [
            BenchmarkSnapshot(
                modelName: "Qwen",
                runtimeMode: "chunked",
                promptTokens: 8,
                generatedTokens: 4,
                tokensPerSecond: 40,
                timeToFirstTokenSeconds: 1.5,
                peakMemoryBytes: nil
            ),
        ]
        let diagnostics = RuntimeDiagnostics(notes: [
            "runtime.speculative.available": "true",
            "runtime.speculative.loaded": "true",
            "runtime.speculative.used": "true",
            "runtime.speculative.orchestration_state": "active",
            "runtime.speculative.rounds": "2",
            "runtime.speculative.drafted_tokens": "6",
            "runtime.speculative.accepted_draft_tokens": "4",
            "runtime.speculative.acceptance_rate": "0.6667",
            "runtime.speculative.verify_mask_delta_hits": "3",
            "runtime.speculative.verify_mask_rebuilds": "1",
        ])

        let aggregate = try XCTUnwrap(
            BenchmarkEvaluator.aggregate(
                prompt: "Hello",
                maxTokens: 8,
                snapshots: snapshots,
                diagnostics: diagnostics
            )
        )

        let profile = try XCTUnwrap(aggregate.speculativeProfile)
        XCTAssertEqual(profile.assessment.status, .productive)
        XCTAssertEqual(try XCTUnwrap(profile.verifyMaskDeltaRate), 0.75, accuracy: 0.0001)
    }

    func testTurboQuantProfileFormatterProducesStructuredLines() {
        let profile = TurboQuantProfile(
            sampleTokenCount: 8,
            profiledHeadCount: 24,
            headDimension: 64,
            averageKeyNorm: 24.0,
            averageValueNorm: 1.0,
            keyValueNormRatio: 24.0,
            averageKeyOutlierRatio: 0.04,
            maxKeyOutlierRatio: 0.08,
            outlierThresholdMultiplier: 3.0,
            recommendation: TurboQuantRecommendation(
                keyMode: .uniform,
                keyBits: 6,
                valueBits: 3,
                reason: "K/V norm ratio between 10x and 60x without sustained key outliers; recommend 6-bit keys and 3-bit values."
            )
        )

        let lines = TurboQuantProfileFormatter.lines(for: profile)

        XCTAssertEqual(lines.count, 3)
        XCTAssertTrue(lines[0].contains("turbo_quant_profile"))
        XCTAssertTrue(lines[0].contains("kv_norm_ratio=24.000000"))
        XCTAssertTrue(lines[1].contains("turbo_quant_recommendation"))
        XCTAssertTrue(lines[1].contains("key_bits=6"))
        XCTAssertTrue(lines[2].contains("turbo_quant_recommendation_reason="))
    }

    func testSpeculativeProfileFormatterProducesStructuredLines() {
        let profile = SpeculativeProfile(
            available: true,
            loaded: true,
            used: true,
            orchestrationState: "active",
            rounds: 4,
            draftedTokens: 12,
            acceptedDraftTokens: 9,
            acceptanceRate: 0.75,
            verifyMaskDeltaHits: 7,
            verifyMaskRebuilds: 1,
            verifyMaskDeltaRate: 0.875,
            verifyChunkCalls: 16,
            averageVerifyChunkMilliseconds: 5.5,
            assessment: SpeculativeAssessment(
                status: .productive,
                reason: "Speculative rounds are committing drafts at a healthy rate with mostly incremental verify-mask updates."
            )
        )

        let lines = SpeculativeProfileFormatter.lines(for: profile)

        XCTAssertEqual(lines.count, 3)
        XCTAssertTrue(lines[0].contains("speculative_profile"))
        XCTAssertTrue(lines[0].contains("acceptance_rate=0.7500"))
        XCTAssertTrue(lines[1].contains("verify_mask_delta_rate=0.8750"))
        XCTAssertTrue(lines[2].contains("status=productive"))
    }

    func testPlacementDiagnosticsRuntimeNotesFlattensPerChunk() {
        let chunk1Counts = PlacementOpCounts(totalOps: 100, aneOps: 95, gpuOps: 3, cpuOps: 2, virtualOrConstexprOps: 0)
        let chunk2Counts = PlacementOpCounts(totalOps: 50, aneOps: 49, gpuOps: 1, cpuOps: 0, virtualOrConstexprOps: 0)
        let chunk3Counts = PlacementOpCounts(totalOps: 80, aneOps: 70, gpuOps: 5, cpuOps: 5, virtualOrConstexprOps: 0)

        let diagnostics = PlacementDiagnostics(
            modelName: "TestModel",
            runtimeMode: "chunked_swa",
            artifacts: [
                PlacementArtifactDiagnostics(label: "chunk1", url: URL(fileURLWithPath: "/tmp/chunk1"), counts: chunk1Counts, error: nil),
                PlacementArtifactDiagnostics(label: "chunk2", url: URL(fileURLWithPath: "/tmp/chunk2"), counts: chunk2Counts, error: nil),
                PlacementArtifactDiagnostics(label: "chunk3", url: URL(fileURLWithPath: "/tmp/chunk3"), counts: chunk3Counts, error: nil),
            ],
            totals: PlacementOpCounts(totalOps: 230, aneOps: 214, gpuOps: 9, cpuOps: 7, virtualOrConstexprOps: 0)
        )

        let notes = diagnostics.runtimeNotes()

        XCTAssertEqual(notes["runtime.placement.ane_dispatched_percent_per_chunk"], "chunk1=95.00,chunk2=98.00,chunk3=87.50")
        XCTAssertEqual(notes["runtime.placement.ane_dispatched_percent_average"], "93.50")
        XCTAssertEqual(notes["runtime.placement.gpu_ops_total"], "9")
        XCTAssertEqual(notes["runtime.placement.cpu_ops_total"], "7")
        XCTAssertEqual(notes["runtime.placement.ane_ops_total"], "214")
        XCTAssertEqual(notes["runtime.placement.dispatched_ops_total"], "230")
        XCTAssertEqual(notes["runtime.placement.artifact_count"], "3")
        XCTAssertEqual(notes["runtime.placement.skipped_artifact_count"], "0")
    }

    func testPlacementDiagnosticsRuntimeNotesHandlesMissingCounts() {
        let diagnostics = PlacementDiagnostics(
            modelName: "TestModel",
            runtimeMode: "chunked_swa",
            artifacts: [
                PlacementArtifactDiagnostics(
                    label: "chunk1",
                    url: URL(fileURLWithPath: "/tmp/chunk1"),
                    counts: PlacementOpCounts(totalOps: 100, aneOps: 99, gpuOps: 1, cpuOps: 0, virtualOrConstexprOps: 0),
                    error: nil
                ),
                PlacementArtifactDiagnostics(
                    label: "chunk2",
                    url: URL(fileURLWithPath: "/tmp/chunk2"),
                    counts: nil,
                    error: "timed out after 90s while loading MLComputePlan",
                    timedOut: true
                ),
                PlacementArtifactDiagnostics(
                    label: "chunk3",
                    url: URL(fileURLWithPath: "/tmp/chunk3"),
                    counts: nil,
                    error: "skipped after previous placement timeout"
                ),
            ],
            totals: PlacementOpCounts(totalOps: 100, aneOps: 99, gpuOps: 1, cpuOps: 0, virtualOrConstexprOps: 0)
        )

        let notes = diagnostics.runtimeNotes()

        XCTAssertEqual(notes["runtime.placement.ane_dispatched_percent_per_chunk"], "chunk1=99.00")
        XCTAssertEqual(notes["runtime.placement.ane_dispatched_percent_average"], "99.00")
        XCTAssertEqual(notes["runtime.placement.artifact_count"], "3")
        XCTAssertEqual(notes["runtime.placement.skipped_artifact_count"], "2")
    }

    func testPlacementDiagnosticsRuntimeNotesEmptyArtifactsReturnsEmpty() {
        let diagnostics = PlacementDiagnostics(
            modelName: "Empty",
            runtimeMode: "monolithic",
            artifacts: [],
            totals: PlacementOpCounts(totalOps: 0, aneOps: 0, gpuOps: 0, cpuOps: 0, virtualOrConstexprOps: 0)
        )

        XCTAssertTrue(diagnostics.runtimeNotes().isEmpty)
    }

    // MARK: - Task 2: BenchmarkAggregate placement field

    func testBenchmarkAggregateEncodesAndDecodesPlacementOptionally() throws {
        let placement = PlacementDiagnostics(
            modelName: "TestModel",
            runtimeMode: "chunked_swa",
            artifacts: [
                PlacementArtifactDiagnostics(
                    label: "chunk1",
                    url: URL(fileURLWithPath: "/tmp/chunk1"),
                    counts: PlacementOpCounts(totalOps: 10, aneOps: 9, gpuOps: 1, cpuOps: 0, virtualOrConstexprOps: 0),
                    error: nil
                ),
            ],
            totals: PlacementOpCounts(totalOps: 10, aneOps: 9, gpuOps: 1, cpuOps: 0, virtualOrConstexprOps: 0)
        )

        let aggregate = BenchmarkAggregate(
            modelName: "TestModel",
            runtimeMode: "chunked_swa",
            prompt: "Hello",
            maxTokens: 1,
            rounds: 1,
            averageTokensPerSecond: 5.0,
            bestTokensPerSecond: 5.0,
            worstTokensPerSecond: 5.0,
            averageTimeToFirstTokenSeconds: nil,
            worstTimeToFirstTokenSeconds: nil,
            coldStartTTFTSeconds: nil,
            averageWarmTTFTSeconds: nil,
            averageWarmDecodeTokensPerSecond: nil,
            averageWarmEndToEndTokensPerSecond: nil,
            totalGeneratedTokens: 1,
            snapshots: [],
            placement: placement,
            diagnostics: nil
        )

        let encoder = JSONEncoder()
        encoder.dateEncodingStrategy = .iso8601
        let encoded = try encoder.encode(aggregate)
        let decoder = JSONDecoder()
        decoder.dateDecodingStrategy = .iso8601
        let decoded = try decoder.decode(BenchmarkAggregate.self, from: encoded)

        XCTAssertEqual(decoded.placement?.artifacts.count, 1)
        XCTAssertEqual(decoded.placement?.artifacts.first?.label, "chunk1")
        XCTAssertEqual(decoded.placement?.totals.aneOps, 9)
    }

    func testBenchmarkAggregateDecodesLegacyJSONWithoutPlacement() throws {
        let legacy = """
        {
          "modelName": "Legacy",
          "runtimeMode": "monolithic",
          "prompt": "Hello",
          "maxTokens": 8,
          "rounds": 1,
          "averageTokensPerSecond": 12.5,
          "bestTokensPerSecond": 12.5,
          "worstTokensPerSecond": 12.5,
          "totalGeneratedTokens": 8,
          "snapshots": [],
          "timestamp": "2026-04-01T00:00:00Z"
        }
        """.data(using: .utf8)!

        let decoder = JSONDecoder()
        decoder.dateDecodingStrategy = .iso8601
        let decoded = try decoder.decode(BenchmarkAggregate.self, from: legacy)

        XCTAssertNil(decoded.placement)
        XCTAssertEqual(decoded.modelName, "Legacy")
    }

    // MARK: - Task 3: BenchmarkEvaluator.aggregate forwards placement

    func testAggregateForwardsPlacement() throws {
        let snapshot = BenchmarkSnapshot(
            modelName: "Qwen",
            runtimeMode: "chunked_swa",
            promptTokens: 4,
            generatedTokens: 8,
            tokensPerSecond: 50,
            timeToFirstTokenSeconds: 1.0,
            peakMemoryBytes: nil
        )
        let placement = PlacementDiagnostics(
            modelName: "Qwen",
            runtimeMode: "chunked_swa",
            artifacts: [
                PlacementArtifactDiagnostics(
                    label: "chunk1",
                    url: URL(fileURLWithPath: "/tmp/chunk1"),
                    counts: PlacementOpCounts(totalOps: 50, aneOps: 49, gpuOps: 1, cpuOps: 0, virtualOrConstexprOps: 0),
                    error: nil
                ),
            ],
            totals: PlacementOpCounts(totalOps: 50, aneOps: 49, gpuOps: 1, cpuOps: 0, virtualOrConstexprOps: 0)
        )

        let aggregate = try XCTUnwrap(
            BenchmarkEvaluator.aggregate(
                prompt: "Hello",
                maxTokens: 8,
                snapshots: [snapshot],
                diagnostics: nil,
                placement: placement
            )
        )

        XCTAssertEqual(aggregate.placement?.artifacts.count, 1)
        XCTAssertEqual(aggregate.placement?.artifacts.first?.label, "chunk1")
    }

    // MARK: - Task 4: maxAneDropPercentPoints threshold

    private func makeAggregate(
        label: String,
        perChunkAnePercent: [(label: String, percent: Double)]
    ) -> BenchmarkAggregate {
        let artifacts = perChunkAnePercent.map { entry -> PlacementArtifactDiagnostics in
            let aneOps = Int((entry.percent * 100.0).rounded())
            let gpuOps = max(0, 10000 - aneOps)
            let counts = PlacementOpCounts(
                totalOps: 10000,
                aneOps: aneOps,
                gpuOps: gpuOps,
                cpuOps: 0,
                virtualOrConstexprOps: 0
            )
            return PlacementArtifactDiagnostics(
                label: entry.label,
                url: URL(fileURLWithPath: "/tmp/\(entry.label)"),
                counts: counts,
                error: nil
            )
        }
        let totalsAne = artifacts.reduce(0) { $0 + ($1.counts?.aneOps ?? 0) }
        let totalsGpu = artifacts.reduce(0) { $0 + ($1.counts?.gpuOps ?? 0) }
        let totalsCpu = artifacts.reduce(0) { $0 + ($1.counts?.cpuOps ?? 0) }
        let totalsTotal = artifacts.reduce(0) { $0 + ($1.counts?.totalOps ?? 0) }
        let placement = PlacementDiagnostics(
            modelName: label,
            runtimeMode: "chunked_swa",
            artifacts: artifacts,
            totals: PlacementOpCounts(
                totalOps: totalsTotal,
                aneOps: totalsAne,
                gpuOps: totalsGpu,
                cpuOps: totalsCpu,
                virtualOrConstexprOps: 0
            )
        )
        return BenchmarkAggregate(
            modelName: label,
            runtimeMode: "chunked_swa",
            prompt: "Hello",
            maxTokens: 1,
            rounds: 1,
            averageTokensPerSecond: 10.0,
            bestTokensPerSecond: 10.0,
            worstTokensPerSecond: 10.0,
            averageTimeToFirstTokenSeconds: nil,
            worstTimeToFirstTokenSeconds: nil,
            coldStartTTFTSeconds: nil,
            averageWarmTTFTSeconds: nil,
            averageWarmDecodeTokensPerSecond: 10.0,
            averageWarmEndToEndTokensPerSecond: 10.0,
            totalGeneratedTokens: 1,
            snapshots: [],
            placement: placement,
            diagnostics: nil
        )
    }

    func testEvaluateFailsWhenAnyChunkAneDropsBeyondThreshold() {
        let baseline = makeAggregate(
            label: "baseline",
            perChunkAnePercent: [("chunk1", 99.20), ("chunk2", 98.70), ("chunk3", 99.00)]
        )
        let current = makeAggregate(
            label: "current",
            perChunkAnePercent: [("chunk1", 99.20), ("chunk2", 95.00), ("chunk3", 99.00)]
        )

        let failures = BenchmarkEvaluator.evaluate(
            aggregate: current,
            thresholds: BenchmarkThresholds(maxAneDropPercentPoints: 2.0),
            baseline: baseline
        )

        XCTAssertEqual(failures.count, 1)
        XCTAssertTrue(failures.first?.contains("chunk2") == true, "expected chunk2-specific failure, got \(failures)")
        XCTAssertTrue(failures.first?.contains("ANE") == true, "expected ANE-named failure, got \(failures)")
    }

    func testEvaluatePassesWhenAneDropsAreWithinTolerance() {
        let baseline = makeAggregate(
            label: "baseline",
            perChunkAnePercent: [("chunk1", 99.20), ("chunk2", 98.70)]
        )
        let current = makeAggregate(
            label: "current",
            perChunkAnePercent: [("chunk1", 98.50), ("chunk2", 97.10)]
        )

        let failures = BenchmarkEvaluator.evaluate(
            aggregate: current,
            thresholds: BenchmarkThresholds(maxAneDropPercentPoints: 2.0),
            baseline: baseline
        )

        XCTAssertEqual(failures, [])
    }

    func testEvaluateSkipsAneCheckWhenBaselineMissing() {
        let current = makeAggregate(
            label: "current",
            perChunkAnePercent: [("chunk1", 50.0)]
        )

        let failures = BenchmarkEvaluator.evaluate(
            aggregate: current,
            thresholds: BenchmarkThresholds(maxAneDropPercentPoints: 2.0),
            baseline: nil
        )

        XCTAssertEqual(failures, [])
    }

    func testEvaluateSkipsAneCheckWhenChunkMissingFromCurrent() {
        let baseline = makeAggregate(
            label: "baseline",
            perChunkAnePercent: [("chunk1", 99.0), ("chunk2", 98.0), ("chunk3", 99.0)]
        )
        let current = makeAggregate(
            label: "current",
            perChunkAnePercent: [("chunk1", 99.0), ("chunk2", 98.0)]
        )

        let failures = BenchmarkEvaluator.evaluate(
            aggregate: current,
            thresholds: BenchmarkThresholds(maxAneDropPercentPoints: 2.0),
            baseline: baseline
        )

        XCTAssertEqual(failures.count, 1, "missing chunk should produce one explicit failure, got \(failures)")
        XCTAssertTrue(failures.first?.contains("chunk3") == true)
        XCTAssertTrue(failures.first?.contains("missing") == true)
    }

    func testEvaluateAccumulatesAneFailureWithExistingThresholdFailures() {
        let baseline = makeAggregate(
            label: "baseline",
            perChunkAnePercent: [("chunk1", 99.0)]
        )
        let current = makeAggregate(
            label: "current",
            perChunkAnePercent: [("chunk1", 80.0)]
        )

        let failures = BenchmarkEvaluator.evaluate(
            aggregate: current,
            thresholds: BenchmarkThresholds(
                minAverageTokensPerSecond: 50.0,
                maxAneDropPercentPoints: 2.0
            ),
            baseline: baseline
        )

        XCTAssertEqual(failures.count, 2)
        XCTAssertTrue(failures.contains { $0.contains("average tok/s") })
        XCTAssertTrue(failures.contains { $0.contains("chunk1") && $0.contains("ANE") })
    }
}
