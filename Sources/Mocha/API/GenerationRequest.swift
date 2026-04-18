import CoreGraphics
import Foundation

public struct GenerationRequest: Sendable {
    public let prompt: String
    public let image: CGImage?
    public let maxTokens: Int
    public let isPromptFormatted: Bool

    public init(
        prompt: String,
        image: CGImage? = nil,
        maxTokens: Int = 256,
        isPromptFormatted: Bool = false
    ) {
        self.prompt = prompt
        self.image = image
        self.maxTokens = maxTokens
        self.isPromptFormatted = isPromptFormatted
    }
}
