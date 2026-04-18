import Foundation

public struct GenerationTrace: Sendable {
    public let text: String
    public let tokenIDs: [Int32]
    public let report: GenerationReport?

    public init(
        text: String,
        tokenIDs: [Int32],
        report: GenerationReport? = nil
    ) {
        self.text = text
        self.tokenIDs = tokenIDs
        self.report = report
    }
}
