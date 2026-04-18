import Foundation

public protocol MetricsSink: Sendable {
    func record(_ snapshot: BenchmarkSnapshot) async
}

public struct NullMetricsSink: MetricsSink {
    public init() {}

    public func record(_ snapshot: BenchmarkSnapshot) async {}
}
