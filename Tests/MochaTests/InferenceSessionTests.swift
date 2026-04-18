import XCTest
@testable import Mocha
@preconcurrency import Tokenizers

final class InferenceSessionTests: XCTestCase {
    private final class StubTokenizer: Tokenizer {
        let encodedPrompt: [Int]
        let decodedTokens: [Int: String]
        private(set) var lastEncodedText: String?

        init(encodedPrompt: [Int], decodedTokens: [Int: String]) {
            self.encodedPrompt = encodedPrompt
            self.decodedTokens = decodedTokens
        }

        func tokenize(text: String) -> [String] { [text] }
        func encode(text: String) -> [Int] {
            lastEncodedText = text
            return encodedPrompt
        }
        func encode(text: String, addSpecialTokens: Bool) -> [Int] {
            lastEncodedText = text
            return encodedPrompt
        }
        func decode(tokens: [Int]) -> String {
            tokens.map { decodedTokens[$0] ?? "<\($0)>" }.joined()
        }
        func decode(tokens: [Int], skipSpecialTokens: Bool) -> String { decode(tokens: tokens) }
        func convertTokenToId(_ token: String) -> Int? { Int(token) }
        func convertTokensToIds(_ tokens: [String]) -> [Int?] { tokens.map(Int.init) }
        func convertIdToToken(_ id: Int) -> String? { "\(id)" }
        func convertIdsToTokens(_ ids: [Int]) -> [String?] { ids.map { "\($0)" } }
        var bosToken: String? { "<bos>" }
        var bosTokenId: Int? { 0 }
        var eosToken: String? { "<eos>" }
        var eosTokenId: Int? { 999 }
        var unknownToken: String? { "<unk>" }
        var unknownTokenId: Int? { -1 }
        func applyChatTemplate(messages: [Message]) throws -> [Int] { encodedPrompt }
        func applyChatTemplate(messages: [Message], tools: [ToolSpec]?) throws -> [Int] { encodedPrompt }
        func applyChatTemplate(messages: [Message], tools: [ToolSpec]?, additionalContext: [String: Any]?) throws -> [Int] {
            encodedPrompt
        }
        func applyChatTemplate(messages: [Message], chatTemplate: ChatTemplateArgument) throws -> [Int] { encodedPrompt }
        func applyChatTemplate(messages: [Message], chatTemplate: String) throws -> [Int] { encodedPrompt }
        func applyChatTemplate(
            messages: [Message],
            chatTemplate: ChatTemplateArgument?,
            addGenerationPrompt: Bool,
            truncation: Bool,
            maxLength: Int?,
            tools: [ToolSpec]?
        ) throws -> [Int] {
            encodedPrompt
        }
        func applyChatTemplate(
            messages: [Message],
            chatTemplate: ChatTemplateArgument?,
            addGenerationPrompt: Bool,
            truncation: Bool,
            maxLength: Int?,
            tools: [ToolSpec]?,
            additionalContext: [String: Any]?
        ) throws -> [Int] {
            encodedPrompt
        }
    }

    private final class StubChunkedDriver: ChunkedTextSessionDriving, @unchecked Sendable {
        var hasPrefill: Bool = false
        var prefillSequenceLength: Int = 0
        var hasSpeculative: Bool
        var decodeTokenIDs: [Int32]
        var decodeRounds: [ChunkDecodeRound]
        var recordedRoundBudgets: [Int] = []

        init(
            hasSpeculative: Bool = true,
            decodeTokenIDs: [Int32],
            decodeRounds: [ChunkDecodeRound]
        ) {
            self.hasSpeculative = hasSpeculative
            self.decodeTokenIDs = decodeTokenIDs
            self.decodeRounds = decodeRounds
        }

        func runtimeDiagnostics() -> RuntimeDiagnostics { RuntimeDiagnostics() }
        func reset() {}

        func decode(snapshot: DecodeWorkspace.Snapshot, workspace: DecodeWorkspace) throws -> Int32 {
            XCTAssertFalse(decodeTokenIDs.isEmpty, "Stub decode queue exhausted")
            return decodeTokenIDs.removeFirst()
        }

        func decodeRound(
            snapshot: DecodeWorkspace.Snapshot,
            workspace: DecodeWorkspace,
            maxOutputTokens: Int
        ) throws -> ChunkDecodeRound {
            XCTAssertFalse(decodeRounds.isEmpty, "Stub decode-round queue exhausted")
            recordedRoundBudgets.append(maxOutputTokens)
            let round = decodeRounds.removeFirst()
            let tokenIDs = Array(round.tokenIDs.prefix(maxOutputTokens))
            XCTAssertFalse(tokenIDs.isEmpty, "decodeRound must respect a positive token budget")
            let acceptedDraftTokenCount = min(
                round.acceptedDraftTokenCount,
                max(0, tokenIDs.count - 1)
            )
            let draftedTokenCount = min(round.draftedTokenCount, maxOutputTokens)
            return ChunkDecodeRound(
                tokenIDs: tokenIDs,
                consumedTokenCount: min(round.consumedTokenCount, tokenIDs.count),
                draftedTokenCount: max(acceptedDraftTokenCount, draftedTokenCount),
                acceptedDraftTokenCount: acceptedDraftTokenCount,
                usedSpeculative: round.usedSpeculative && tokenIDs.count > 1
            )
        }

        func prefill(tokenCount: Int, workspace: PrefillWorkspace) throws -> Int32 {
            XCTFail("Stub prefill should not be called in these tests")
            return 0
        }

        func warmupChunks(progress: (@Sendable (WarmupChunkProgress) -> Void)?) throws {}
    }

    private func makeTestSession(
        architecture: String = "stub",
        runtimeMode: RuntimeManifest.RuntimeMode = .chunkedText,
        contextLength: Int = 32,
        eosTokenID: Int = 999,
        decodedTokens: [Int: String] = [
            101: "A", 102: "B", 103: "C", 104: "D", 999: "<eos>",
        ],
        tokenizer: StubTokenizer? = nil
    ) -> InferenceSession {
        let descriptor = ModelDescriptor(
            modelName: "stub",
            architecture: architecture,
            hiddenSize: 8,
            contextLength: contextLength,
            vocabSize: 2048,
            bosTokenID: 0,
            eosTokenID: eosTokenID,
            perLayerDim: 8,
            numLayers: 2,
            slidingWindow: 0
        )
        let manifest = RuntimeManifest(
            formatVersion: 1,
            modelName: "stub",
            architecture: architecture,
            runtimeMode: runtimeMode,
            contextLength: contextLength,
            slidingWindow: nil,
            hiddenSize: 8,
            numLayers: 2,
            perLayerDim: 8,
            vocabSize: 2048,
            bosTokenID: 0,
            eosTokenID: eosTokenID,
            tokenizer: .init(path: "tokenizer.json"),
            decode: .init(chunks: ["c1", "c2", "c3", "c4"], sequenceLength: nil)
        )
        let tokenizer = tokenizer ?? StubTokenizer(encodedPrompt: [11], decodedTokens: decodedTokens)
        let bundle = ModelBundle.testing(
            descriptor: descriptor,
            manifest: manifest,
            tokenizer: tokenizer,
            embeddingService: .testing(vocabSize: descriptor.vocabSize, descriptor: descriptor)
        )
        return bundle.makeSession()
    }

    private func makeChunkedTestSession(
        contextLength: Int = 32,
        eosTokenID: Int = 999,
        decodedTokens: [Int: String] = [
            101: "A", 102: "B", 103: "C", 104: "D", 999: "<eos>",
        ]
    ) -> InferenceSession {
        makeTestSession(
            architecture: "stub",
            runtimeMode: .chunkedText,
            contextLength: contextLength,
            eosTokenID: eosTokenID,
            decodedTokens: decodedTokens
        )
    }

    func testSpeculativeRuntimeStateMarksBundleWithoutSpeculationAsUnavailable() {
        let state = InferenceSession.speculativeRuntimeState(
            driverHasSpeculative: false,
            usedSpeculative: false
        )

        XCTAssertFalse(state.loaded)
        XCTAssertFalse(state.used)
        XCTAssertEqual(state.orchestrationState, "unavailable")
    }

    func testSpeculativeRuntimeStateMarksLoadedButUnusedSpeculationAsInactive() {
        let state = InferenceSession.speculativeRuntimeState(
            driverHasSpeculative: true,
            usedSpeculative: false
        )

        XCTAssertTrue(state.loaded)
        XCTAssertFalse(state.used)
        XCTAssertEqual(state.orchestrationState, "loaded_but_inactive")
    }

    func testSpeculativeRuntimeStateMarksUsedSpeculationAsActive() {
        let state = InferenceSession.speculativeRuntimeState(
            driverHasSpeculative: true,
            usedSpeculative: true
        )

        XCTAssertTrue(state.loaded)
        XCTAssertTrue(state.used)
        XCTAssertEqual(state.orchestrationState, "active")
    }

    func testPrefillDecisionForMonolithicRuntimeUsesMonolithicDecodePath() {
        let decision = InferenceSession.prefillDecision(
            runtimeMode: .monolithic,
            driverHasPrefill: true,
            promptTokenCount: 128,
            prefillSequenceLength: 512
        )

        XCTAssertFalse(decision.eligible)
        XCTAssertFalse(decision.shouldPrepareWorkspace)
        XCTAssertEqual(decision.skippedReason, "monolithic_runtime")
        XCTAssertEqual(decision.ingestionPath, "monolithic_decode")
    }

    func testShouldPreparePrefillRejectsMonolithicRuntime() {
        let shouldPrepare = InferenceSession.shouldPreparePrefill(
            runtimeMode: .monolithic,
            driverHasPrefill: true,
            promptTokenCount: 128,
            prefillSequenceLength: 512
        )

        XCTAssertFalse(shouldPrepare)
    }

    func testPrefillDecisionForDriverWithoutPrefillUsesTokenByTokenFallback() {
        let decision = InferenceSession.prefillDecision(
            runtimeMode: .chunkedText,
            driverHasPrefill: false,
            promptTokenCount: 128,
            prefillSequenceLength: 512
        )

        XCTAssertFalse(decision.eligible)
        XCTAssertFalse(decision.shouldPrepareWorkspace)
        XCTAssertEqual(decision.skippedReason, "driver_has_no_prefill")
        XCTAssertEqual(decision.ingestionPath, "decode_token_by_token_fallback")
    }

    func testShouldPreparePrefillRejectsDriversWithoutPrefill() {
        let shouldPrepare = InferenceSession.shouldPreparePrefill(
            runtimeMode: .chunkedText,
            driverHasPrefill: false,
            promptTokenCount: 128,
            prefillSequenceLength: 512
        )

        XCTAssertFalse(shouldPrepare)
    }

    func testPrefillDecisionForOversizedPromptUsesTokenByTokenFallback() {
        let decision = InferenceSession.prefillDecision(
            runtimeMode: .chunkedSWA,
            driverHasPrefill: true,
            promptTokenCount: 1024,
            prefillSequenceLength: 512
        )

        XCTAssertFalse(decision.eligible)
        XCTAssertFalse(decision.shouldPrepareWorkspace)
        XCTAssertEqual(decision.skippedReason, "prompt_exceeds_prefill_window")
        XCTAssertEqual(decision.ingestionPath, "decode_token_by_token_fallback")
    }

    func testShouldPreparePrefillRejectsPromptsLargerThanPrefillWindow() {
        let shouldPrepare = InferenceSession.shouldPreparePrefill(
            runtimeMode: .chunkedSWA,
            driverHasPrefill: true,
            promptTokenCount: 1024,
            prefillSequenceLength: 512
        )

        XCTAssertFalse(shouldPrepare)
    }

    func testPrefillDecisionForEligiblePromptUsesPrefillPath() {
        let decision = InferenceSession.prefillDecision(
            runtimeMode: .chunkedSWA,
            driverHasPrefill: true,
            promptTokenCount: 384,
            prefillSequenceLength: 512
        )

        XCTAssertTrue(decision.eligible)
        XCTAssertTrue(decision.shouldPrepareWorkspace)
        XCTAssertNil(decision.skippedReason)
        XCTAssertEqual(decision.ingestionPath, "prefill")
    }

    func testShouldPreparePrefillAcceptsPromptWithinPrefillWindow() {
        let shouldPrepare = InferenceSession.shouldPreparePrefill(
            runtimeMode: .chunkedSWA,
            driverHasPrefill: true,
            promptTokenCount: 384,
            prefillSequenceLength: 512
        )

        XCTAssertTrue(shouldPrepare)
    }

    func testGenerateTraceFlattensAcceptedPrefixRoundAndRecordsSpeculativeCounters() async throws {
        let session = makeChunkedTestSession()
        let driver = StubChunkedDriver(
            decodeTokenIDs: [101],
            decodeRounds: [
                ChunkDecodeRound(
                    tokenIDs: [102, 103, 104],
                    consumedTokenCount: 3,
                    draftedTokenCount: 2,
                    acceptedDraftTokenCount: 2,
                    usedSpeculative: true
                ),
            ]
        )
        await session.installChunkedDriverForTesting(driver)

        let trace = try await session.generateTrace(
            GenerationRequest(prompt: "stub", maxTokens: 4, isPromptFormatted: true)
        )
        let currentPosition = await session.currentPosition

        XCTAssertEqual(trace.tokenIDs, [101, 102, 103, 104])
        XCTAssertEqual(trace.text, "ABCD")
        XCTAssertEqual(trace.report?.generatedTokens, 4)
        XCTAssertEqual(currentPosition, 4)
        XCTAssertEqual(trace.report?.runtimeDiagnostics.notes["runtime.speculative.rounds"], "1")
        XCTAssertEqual(trace.report?.runtimeDiagnostics.notes["runtime.speculative.drafted_tokens"], "2")
        XCTAssertEqual(trace.report?.runtimeDiagnostics.notes["runtime.speculative.accepted_draft_tokens"], "2")
        XCTAssertEqual(trace.report?.runtimeDiagnostics.notes["runtime.speculative.acceptance_rate"], "1.0000")
        XCTAssertEqual(driver.recordedRoundBudgets, [3])
    }

    func testGenerateTraceClampsDecodeRoundToRemainingMaxTokens() async throws {
        let session = makeChunkedTestSession()
        let driver = StubChunkedDriver(
            decodeTokenIDs: [101],
            decodeRounds: [
                ChunkDecodeRound(
                    tokenIDs: [102, 103, 104],
                    consumedTokenCount: 3,
                    draftedTokenCount: 2,
                    acceptedDraftTokenCount: 2,
                    usedSpeculative: true
                ),
            ]
        )
        await session.installChunkedDriverForTesting(driver)

        let trace = try await session.generateTrace(
            GenerationRequest(prompt: "stub", maxTokens: 2, isPromptFormatted: true)
        )

        XCTAssertEqual(trace.tokenIDs, [101, 102])
        XCTAssertEqual(trace.text, "AB")
        XCTAssertEqual(trace.report?.generatedTokens, 2)
        XCTAssertEqual(driver.recordedRoundBudgets, [1])
    }

    func testGenerateTraceStopsAtEOSInsideAcceptedPrefix() async throws {
        let session = makeChunkedTestSession()
        let driver = StubChunkedDriver(
            decodeTokenIDs: [101],
            decodeRounds: [
                ChunkDecodeRound(
                    tokenIDs: [102, 999],
                    consumedTokenCount: 2,
                    draftedTokenCount: 1,
                    acceptedDraftTokenCount: 1,
                    usedSpeculative: true
                ),
            ]
        )
        await session.installChunkedDriverForTesting(driver)

        let trace = try await session.generateTrace(
            GenerationRequest(prompt: "stub", maxTokens: 5, isPromptFormatted: true)
        )
        let currentPosition = await session.currentPosition

        XCTAssertEqual(trace.tokenIDs, [101, 102])
        XCTAssertEqual(trace.text, "AB")
        XCTAssertEqual(trace.report?.generatedTokens, 2)
        XCTAssertEqual(currentPosition, 3)
        XCTAssertEqual(trace.report?.runtimeDiagnostics.notes["runtime.speculative.rounds"], "1")
    }

    func testPrepareFormatsLFM2RawPromptWithImTemplate() async throws {
        let tokenizer = StubTokenizer(encodedPrompt: [11], decodedTokens: [:])
        let session = makeTestSession(
            architecture: "lfm2",
            runtimeMode: .monolithic,
            tokenizer: tokenizer
        )

        _ = try await session.prepare(GenerationRequest(prompt: "Hello"))

        XCTAssertEqual(
            tokenizer.lastEncodedText,
            "<|startoftext|><|im_start|>user\nHello<|im_end|>\n<|im_start|>assistant\n"
        )
    }
}
