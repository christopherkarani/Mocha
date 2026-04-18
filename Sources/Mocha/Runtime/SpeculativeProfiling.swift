import Foundation

public struct SpeculativeAssessment: Sendable, Codable, Equatable {
    public enum Status: String, Sendable, Codable, Equatable {
        case unavailable
        case inactive
        case overheadLikely
        case productive
    }

    public let status: Status
    public let reason: String

    public init(status: Status, reason: String) {
        self.status = status
        self.reason = reason
    }
}

public struct SpeculativeProfile: Sendable, Codable, Equatable {
    public let available: Bool
    public let loaded: Bool
    public let used: Bool
    public let orchestrationState: String
    public let rounds: Int
    public let draftedTokens: Int
    public let acceptedDraftTokens: Int
    public let acceptanceRate: Double?
    public let verifyMaskDeltaHits: Int
    public let verifyMaskRebuilds: Int
    public let verifyMaskDeltaRate: Double?
    public let verifyChunkCalls: Int
    public let averageVerifyChunkMilliseconds: Double?
    public let assessment: SpeculativeAssessment

    public init(
        available: Bool,
        loaded: Bool,
        used: Bool,
        orchestrationState: String,
        rounds: Int,
        draftedTokens: Int,
        acceptedDraftTokens: Int,
        acceptanceRate: Double?,
        verifyMaskDeltaHits: Int,
        verifyMaskRebuilds: Int,
        verifyMaskDeltaRate: Double?,
        verifyChunkCalls: Int,
        averageVerifyChunkMilliseconds: Double?,
        assessment: SpeculativeAssessment
    ) {
        self.available = available
        self.loaded = loaded
        self.used = used
        self.orchestrationState = orchestrationState
        self.rounds = rounds
        self.draftedTokens = draftedTokens
        self.acceptedDraftTokens = acceptedDraftTokens
        self.acceptanceRate = acceptanceRate
        self.verifyMaskDeltaHits = verifyMaskDeltaHits
        self.verifyMaskRebuilds = verifyMaskRebuilds
        self.verifyMaskDeltaRate = verifyMaskDeltaRate
        self.verifyChunkCalls = verifyChunkCalls
        self.averageVerifyChunkMilliseconds = averageVerifyChunkMilliseconds
        self.assessment = assessment
    }

    public init?(diagnostics: RuntimeDiagnostics) {
        let notes = diagnostics.notes
        guard let available = notes.boolValue(for: "runtime.speculative.available") else {
            return nil
        }

        let loaded = notes.boolValue(for: "runtime.speculative.loaded") ?? false
        let used = notes.boolValue(for: "runtime.speculative.used") ?? false
        let orchestrationState = notes["runtime.speculative.orchestration_state"] ?? "unknown"
        let rounds = notes.intValue(for: "runtime.speculative.rounds") ?? 0
        let draftedTokens = notes.intValue(for: "runtime.speculative.drafted_tokens") ?? 0
        let acceptedDraftTokens = notes.intValue(for: "runtime.speculative.accepted_draft_tokens") ?? 0
        let acceptanceRate = notes.doubleValue(for: "runtime.speculative.acceptance_rate")
            ?? (draftedTokens > 0 ? Double(acceptedDraftTokens) / Double(draftedTokens) : nil)
        let verifyMaskDeltaHits = notes.intValue(for: "runtime.speculative.verify_mask_delta_hits") ?? 0
        let verifyMaskRebuilds = notes.intValue(for: "runtime.speculative.verify_mask_rebuilds") ?? 0
        let verifyMaskSteps = verifyMaskDeltaHits + verifyMaskRebuilds
        let verifyMaskDeltaRate = verifyMaskSteps > 0
            ? Double(verifyMaskDeltaHits) / Double(verifyMaskSteps)
            : nil

        let verifyTimings = diagnostics.chunkTimings.values.filter { $0.stage == .verify }
        let verifyChunkCalls = verifyTimings.reduce(0) { $0 + $1.calls }
        let totalVerifySeconds = verifyTimings.reduce(0.0) { $0 + $1.totalDurationSeconds }
        let averageVerifyChunkMilliseconds = verifyChunkCalls > 0
            ? (totalVerifySeconds / Double(verifyChunkCalls)) * 1000.0
            : nil

        self.init(
            available: available,
            loaded: loaded,
            used: used,
            orchestrationState: orchestrationState,
            rounds: rounds,
            draftedTokens: draftedTokens,
            acceptedDraftTokens: acceptedDraftTokens,
            acceptanceRate: acceptanceRate,
            verifyMaskDeltaHits: verifyMaskDeltaHits,
            verifyMaskRebuilds: verifyMaskRebuilds,
            verifyMaskDeltaRate: verifyMaskDeltaRate,
            verifyChunkCalls: verifyChunkCalls,
            averageVerifyChunkMilliseconds: averageVerifyChunkMilliseconds,
            assessment: Self.assessment(
                available: available,
                loaded: loaded,
                used: used,
                rounds: rounds,
                acceptedDraftTokens: acceptedDraftTokens,
                acceptanceRate: acceptanceRate,
                verifyMaskDeltaRate: verifyMaskDeltaRate
            )
        )
    }

    public static func assessment(
        available: Bool,
        loaded: Bool,
        used: Bool,
        rounds: Int,
        acceptedDraftTokens: Int,
        acceptanceRate: Double?,
        verifyMaskDeltaRate: Double?
    ) -> SpeculativeAssessment {
        guard available else {
            return SpeculativeAssessment(
                status: .unavailable,
                reason: "Bundle/runtime does not expose a speculative decode lane."
            )
        }
        guard loaded else {
            return SpeculativeAssessment(
                status: .inactive,
                reason: "Speculative lane is declared but assets were not loaded into the runtime."
            )
        }
        guard used, rounds > 0 else {
            return SpeculativeAssessment(
                status: .inactive,
                reason: "Speculative assets loaded, but generation never committed a speculative round."
            )
        }
        guard acceptedDraftTokens > 0 else {
            return SpeculativeAssessment(
                status: .overheadLikely,
                reason: "Speculative rounds ran but accepted zero draft tokens, so verify overhead likely dominates."
            )
        }
        if let acceptanceRate, acceptanceRate < 0.35 {
            return SpeculativeAssessment(
                status: .overheadLikely,
                reason: "Speculative acceptance is below 35%, so verify work is likely outweighing accepted-token gains."
            )
        }
        if let verifyMaskDeltaRate, verifyMaskDeltaRate < 0.50 {
            return SpeculativeAssessment(
                status: .overheadLikely,
                reason: "Speculative verify masks are still rebuilding frequently, leaving host-side overhead on the path."
            )
        }
        return SpeculativeAssessment(
            status: .productive,
            reason: "Speculative rounds are committing drafts at a healthy rate with mostly incremental verify-mask updates."
        )
    }
}

public enum SpeculativeProfileFormatter {
    public static func lines(for profile: SpeculativeProfile) -> [String] {
        [
            "speculative_profile available=\(profile.available) loaded=\(profile.loaded) used=\(profile.used) state=\(profile.orchestrationState) rounds=\(profile.rounds) drafted_tokens=\(profile.draftedTokens) accepted_draft_tokens=\(profile.acceptedDraftTokens) acceptance_rate=\(profile.acceptanceRate.map { format($0, precision: 4) } ?? "n/a")",
            "speculative_verify profile_mask_delta_hits=\(profile.verifyMaskDeltaHits) profile_mask_rebuilds=\(profile.verifyMaskRebuilds) verify_mask_delta_rate=\(profile.verifyMaskDeltaRate.map { format($0, precision: 4) } ?? "n/a") verify_chunk_calls=\(profile.verifyChunkCalls) verify_avg_chunk_ms=\(profile.averageVerifyChunkMilliseconds.map { format($0, precision: 3) } ?? "n/a")",
            "speculative_assessment status=\(profile.assessment.status.rawValue) reason=\(profile.assessment.reason)",
        ]
    }

    private static func format(_ value: Double, precision: Int) -> String {
        String(format: "%.\(precision)f", value)
    }
}

private extension Dictionary where Key == String, Value == String {
    func intValue(for key: String) -> Int? {
        self[key].flatMap(Int.init)
    }

    func doubleValue(for key: String) -> Double? {
        guard let raw = self[key], raw != "n/a" else { return nil }
        return Double(raw)
    }

    func boolValue(for key: String) -> Bool? {
        self[key].flatMap(Bool.init)
    }
}
