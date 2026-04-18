import XCTest
@preconcurrency import Tokenizers
@testable import Mocha

final class MochaEngineSessionReuseTests: XCTestCase {
    private struct StubTokenizer: Tokenizer {
        func tokenize(text: String) -> [String] { [text] }
        func encode(text: String) -> [Int] { [1] }
        func encode(text: String, addSpecialTokens: Bool) -> [Int] { [1] }
        func decode(tokens: [Int]) -> String { "" }
        func decode(tokens: [Int], skipSpecialTokens: Bool) -> String { "" }
        func convertTokenToId(_ token: String) -> Int? { nil }
        func convertTokensToIds(_ tokens: [String]) -> [Int?] { tokens.map { _ in nil } }
        func convertIdToToken(_ id: Int) -> String? { nil }
        func convertIdsToTokens(_ ids: [Int]) -> [String?] { ids.map { _ in nil } }
        var bosToken: String? { "<bos>" }
        var bosTokenId: Int? { 0 }
        var eosToken: String? { "<eos>" }
        var eosTokenId: Int? { 2 }
        var unknownToken: String? { "<unk>" }
        var unknownTokenId: Int? { -1 }
        func applyChatTemplate(messages: [Message]) throws -> [Int] { [1] }
        func applyChatTemplate(messages: [Message], tools: [ToolSpec]?) throws -> [Int] { [1] }
        func applyChatTemplate(messages: [Message], tools: [ToolSpec]?, additionalContext: [String: Any]?) throws -> [Int] { [1] }
        func applyChatTemplate(messages: [Message], chatTemplate: ChatTemplateArgument) throws -> [Int] { [1] }
        func applyChatTemplate(messages: [Message], chatTemplate: String) throws -> [Int] { [1] }
        func applyChatTemplate(
            messages: [Message],
            chatTemplate: ChatTemplateArgument?,
            addGenerationPrompt: Bool,
            truncation: Bool,
            maxLength: Int?,
            tools: [ToolSpec]?
        ) throws -> [Int] { [1] }
        func applyChatTemplate(
            messages: [Message],
            chatTemplate: ChatTemplateArgument?,
            addGenerationPrompt: Bool,
            truncation: Bool,
            maxLength: Int?,
            tools: [ToolSpec]?,
            additionalContext: [String: Any]?
        ) throws -> [Int] { [1] }
    }

    private func makeBundle() -> ModelBundle {
        let descriptor = ModelDescriptor(
            modelName: "stub",
            architecture: "lfm2",
            hiddenSize: 8,
            contextLength: 32,
            vocabSize: 128,
            bosTokenID: 0,
            eosTokenID: 2,
            perLayerDim: 8,
            numLayers: 2,
            slidingWindow: 0
        )
        let manifest = RuntimeManifest(
            formatVersion: 1,
            modelName: "stub",
            architecture: "lfm2",
            runtimeMode: .chunkedText,
            contextLength: 32,
            slidingWindow: nil,
            hiddenSize: 8,
            numLayers: 2,
            perLayerDim: 8,
            vocabSize: 128,
            bosTokenID: 0,
            eosTokenID: 2,
            tokenizer: .init(path: "hf_model"),
            decode: .init(chunks: ["c1", "c2", "c3", "c4"], sequenceLength: nil)
        )
        return ModelBundle.testing(
            descriptor: descriptor,
            manifest: manifest,
            tokenizer: StubTokenizer()
        )
    }

    func testMakeSessionReturnsPrimedSessionOnce() {
        let bundle = makeBundle()
        let primed = bundle.makeSession()
        let engine = MochaEngine.testing(bundle: bundle, primedSession: primed)

        let first = engine.makeSession()
        let second = engine.makeSession()

        XCTAssertTrue(first === primed)
        XCTAssertFalse(second === primed)
        XCTAssertFalse(first === second)
    }
}
