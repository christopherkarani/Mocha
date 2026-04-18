import XCTest
@testable import Mocha

final class PromptStateTests: XCTestCase {
    func testImageTokenPositionsAreTracked() {
        let request = GenerationRequest(prompt: "Describe this image", maxTokens: 8)
        let state = PromptState(
            request: request,
            tokenIDs: [1, VisionFeatureBank.imageTokenID, 4, VisionFeatureBank.imageTokenID, 9],
            hasImage: true
        )

        XCTAssertEqual(state.promptTokenCount, 5)
        XCTAssertEqual(state.imageTokenPositions, [1, 3])
        XCTAssertEqual(state.imageTokenCount, 2)
    }
}
