import XCTest
@testable import Mocha

final class PromptFormattingTests: XCTestCase {
    func testLFM2ConversationUsesTokenizerTemplateMarkers() {
        let prompt = PromptFormatting.formatConversation(
            architecture: "lfm2",
            messages: [
                .init(role: .user, content: "Hello"),
                .init(role: .assistant, content: "Hi there"),
                .init(role: .user, content: "How are you?")
            ]
        )

        XCTAssertEqual(
            prompt,
            "<|startoftext|><|im_start|>user\nHello<|im_end|>\n<|im_start|>assistant\nHi there<|im_end|>\n<|im_start|>user\nHow are you?<|im_end|>\n<|im_start|>assistant\n"
        )
    }

    func testGenericConversationKeepsLegacyTurnMarkers() {
        let prompt = PromptFormatting.formatConversation(
            architecture: "gemma4",
            messages: [.init(role: .user, content: "Hello")]
        )

        XCTAssertEqual(prompt, "<bos><|turn>user\nHello<turn|>\n<|turn>model\n")
    }
}
