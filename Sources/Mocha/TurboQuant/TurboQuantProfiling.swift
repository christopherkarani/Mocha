import Foundation

public struct TurboQuantRecommendation: Sendable, Codable, Equatable {
    public enum KeyMode: String, Sendable, Codable, Equatable {
        case uniform
        case mixed
    }

    public let keyMode: KeyMode
    public let keyBits: Int
    public let valueBits: Int
    public let keyOutlierBits: Int?
    public let keyOutlierThresholdMultiplier: Double?
    public let keyMaxOutlierRatio: Double?
    public let reason: String

    public init(
        keyMode: KeyMode,
        keyBits: Int,
        valueBits: Int,
        keyOutlierBits: Int? = nil,
        keyOutlierThresholdMultiplier: Double? = nil,
        keyMaxOutlierRatio: Double? = nil,
        reason: String
    ) {
        self.keyMode = keyMode
        self.keyBits = keyBits
        self.valueBits = valueBits
        self.keyOutlierBits = keyOutlierBits
        self.keyOutlierThresholdMultiplier = keyOutlierThresholdMultiplier
        self.keyMaxOutlierRatio = keyMaxOutlierRatio
        self.reason = reason
    }
}

public struct TurboQuantProfile: Sendable, Codable, Equatable {
    public static let defaultOutlierRatioTrigger = 0.10
    public static let defaultOutlierThresholdMultiplier = 3.0
    public static let defaultMaxOutlierRatio = 0.20

    public let sampleTokenCount: Int
    public let profiledHeadCount: Int
    public let headDimension: Int
    public let averageKeyNorm: Double
    public let averageValueNorm: Double
    public let keyValueNormRatio: Double
    public let averageKeyOutlierRatio: Double
    public let maxKeyOutlierRatio: Double
    public let outlierThresholdMultiplier: Double
    public let recommendation: TurboQuantRecommendation

    public init(
        sampleTokenCount: Int,
        profiledHeadCount: Int,
        headDimension: Int,
        averageKeyNorm: Double,
        averageValueNorm: Double,
        keyValueNormRatio: Double,
        averageKeyOutlierRatio: Double,
        maxKeyOutlierRatio: Double,
        outlierThresholdMultiplier: Double,
        recommendation: TurboQuantRecommendation
    ) {
        self.sampleTokenCount = sampleTokenCount
        self.profiledHeadCount = profiledHeadCount
        self.headDimension = headDimension
        self.averageKeyNorm = averageKeyNorm
        self.averageValueNorm = averageValueNorm
        self.keyValueNormRatio = keyValueNormRatio
        self.averageKeyOutlierRatio = averageKeyOutlierRatio
        self.maxKeyOutlierRatio = maxKeyOutlierRatio
        self.outlierThresholdMultiplier = outlierThresholdMultiplier
        self.recommendation = recommendation
    }

    public init?(
        diagnostics: RuntimeDiagnostics,
        outlierRatioTrigger: Double = defaultOutlierRatioTrigger
    ) {
        let notes = diagnostics.notes
        guard let sampleTokenCount = notes.intValue(for: "runtime.turbo_quant.profile.sample_token_count"),
              let profiledHeadCount = notes.intValue(for: "runtime.turbo_quant.profile.profiled_head_count"),
              let headDimension = notes.intValue(for: "runtime.turbo_quant.profile.head_dimension"),
              let averageKeyNorm = notes.doubleValue(for: "runtime.turbo_quant.profile.key_average_norm"),
              let averageValueNorm = notes.doubleValue(for: "runtime.turbo_quant.profile.value_average_norm")
        else {
            return nil
        }

        let keyValueNormRatio = notes.doubleValue(for: "runtime.turbo_quant.profile.kv_norm_ratio")
            ?? (averageValueNorm > 0 ? averageKeyNorm / averageValueNorm : .infinity)
        let averageKeyOutlierRatio = notes.doubleValue(for: "runtime.turbo_quant.profile.key_average_outlier_ratio") ?? 0
        let maxKeyOutlierRatio = notes.doubleValue(for: "runtime.turbo_quant.profile.key_max_outlier_ratio") ?? 0
        let outlierThresholdMultiplier = notes.doubleValue(
            for: "runtime.turbo_quant.profile.key_outlier_threshold_multiplier"
        ) ?? Self.defaultOutlierThresholdMultiplier

        self.init(
            sampleTokenCount: sampleTokenCount,
            profiledHeadCount: profiledHeadCount,
            headDimension: headDimension,
            averageKeyNorm: averageKeyNorm,
            averageValueNorm: averageValueNorm,
            keyValueNormRatio: keyValueNormRatio,
            averageKeyOutlierRatio: averageKeyOutlierRatio,
            maxKeyOutlierRatio: maxKeyOutlierRatio,
            outlierThresholdMultiplier: outlierThresholdMultiplier,
            recommendation: Self.recommendation(
                keyValueNormRatio: keyValueNormRatio,
                averageKeyOutlierRatio: averageKeyOutlierRatio,
                maxKeyOutlierRatio: maxKeyOutlierRatio,
                outlierThresholdMultiplier: outlierThresholdMultiplier,
                outlierRatioTrigger: outlierRatioTrigger
            )
        )
    }

    public static func recommendation(
        keyValueNormRatio: Double,
        averageKeyOutlierRatio: Double,
        maxKeyOutlierRatio: Double,
        outlierThresholdMultiplier: Double = defaultOutlierThresholdMultiplier,
        outlierRatioTrigger: Double = defaultOutlierRatioTrigger
    ) -> TurboQuantRecommendation {
        if averageKeyOutlierRatio >= outlierRatioTrigger || maxKeyOutlierRatio >= Self.defaultMaxOutlierRatio {
            return TurboQuantRecommendation(
                keyMode: .mixed,
                keyBits: 3,
                valueBits: 3,
                keyOutlierBits: 8,
                keyOutlierThresholdMultiplier: outlierThresholdMultiplier,
                keyMaxOutlierRatio: Self.defaultMaxOutlierRatio,
                reason: "Elevated key outlier ratio; recommend 3-bit keys with 8-bit outliers and 3-bit values."
            )
        }

        if keyValueNormRatio < 10 {
            return TurboQuantRecommendation(
                keyMode: .uniform,
                keyBits: 3,
                valueBits: 3,
                reason: "K/V norm ratio < 10x; recommend uniform 3-bit keys and values."
            )
        }

        if keyValueNormRatio < 60,
           averageKeyOutlierRatio < outlierRatioTrigger,
           maxKeyOutlierRatio < Self.defaultMaxOutlierRatio {
            return TurboQuantRecommendation(
                keyMode: .uniform,
                keyBits: 6,
                valueBits: 3,
                reason: "K/V norm ratio between 10x and 60x without sustained key outliers; recommend 6-bit keys and 3-bit values."
            )
        }

        return TurboQuantRecommendation(
            keyMode: .mixed,
            keyBits: 3,
            valueBits: 3,
            keyOutlierBits: 8,
            keyOutlierThresholdMultiplier: outlierThresholdMultiplier,
            keyMaxOutlierRatio: Self.defaultMaxOutlierRatio,
            reason: "High K/V norm separation or elevated key outlier ratio; recommend 3-bit keys with 8-bit outliers and 3-bit values."
        )
    }
}

public enum TurboQuantProfileFormatter {
    public static func lines(for profile: TurboQuantProfile) -> [String] {
        let recommendation = profile.recommendation
        return [
            "turbo_quant_profile sample_tokens=\(profile.sampleTokenCount) profiled_heads=\(profile.profiledHeadCount) head_dim=\(profile.headDimension) key_avg_norm=\(format(profile.averageKeyNorm, precision: 6)) value_avg_norm=\(format(profile.averageValueNorm, precision: 6)) kv_norm_ratio=\(format(profile.keyValueNormRatio, precision: 6)) key_avg_outlier_ratio=\(format(profile.averageKeyOutlierRatio, precision: 6)) key_max_outlier_ratio=\(format(profile.maxKeyOutlierRatio, precision: 6))",
            "turbo_quant_recommendation key_mode=\(recommendation.keyMode.rawValue) key_bits=\(recommendation.keyBits) value_bits=\(recommendation.valueBits) key_outlier_bits=\(recommendation.keyOutlierBits.map(String.init) ?? "none") key_outlier_threshold=\(recommendation.keyOutlierThresholdMultiplier.map { format($0, precision: 3) } ?? "none") key_max_outlier_ratio=\(recommendation.keyMaxOutlierRatio.map { format($0, precision: 3) } ?? "none")",
            "turbo_quant_recommendation_reason=\(recommendation.reason)",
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
        self[key].flatMap(Double.init)
    }
}
