import Foundation

public struct PromptState: Sendable {
    public let request: GenerationRequest
    public let tokenIDs: [Int32]
    public let hasImage: Bool
    public let imageTokenPositions: [Int]

    public var promptTokenCount: Int {
        tokenIDs.count
    }

    public var imageTokenCount: Int {
        imageTokenPositions.count
    }

    public init(request: GenerationRequest, tokenIDs: [Int32], hasImage: Bool) {
        self.request = request
        self.tokenIDs = tokenIDs
        self.hasImage = hasImage
        self.imageTokenPositions = tokenIDs.enumerated().compactMap { index, tokenID in
            tokenID == VisionFeatureBank.imageTokenID ? index : nil
        }
    }
}
