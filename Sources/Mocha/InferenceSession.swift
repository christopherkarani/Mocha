import CryptoKit
import Foundation

/// Session-local mutable state for a single generation flow.
///
/// The rewrite should keep per-request state here, not in a shared model object.
public actor InferenceSession {
    struct PrefillDecision: Sendable, Equatable {
        let eligible: Bool
        let shouldPrepareWorkspace: Bool
        let skippedReason: String?
        let ingestionPath: String
    }

    struct SpeculativeRuntimeState: Sendable, Equatable {
        let loaded: Bool
        let used: Bool
        let orchestrationState: String
    }

    struct SpeculativeCounters: Sendable, Equatable {
        var rounds: Int = 0
        var draftedTokens: Int = 0
        var acceptedDraftTokens: Int = 0

        var acceptanceRate: Double? {
            guard draftedTokens > 0 else { return nil }
            return Double(acceptedDraftTokens) / Double(draftedTokens)
        }
    }

    public struct Metrics: Sendable {
        public var promptTokens: Int = 0
        public var generatedTokens: Int = 0
        public var startedAt: ContinuousClock.Instant?
        public var finishedAt: ContinuousClock.Instant?

        public init() {}
    }

    public enum State: Sendable {
        case idle
        case running
        case finished
        case failed(String)
    }

    public let bundle: ModelBundle
    public let cacheArena: KVCacheArena
    private let metricsSink: any MetricsSink
    private let decodeCore: DecodeCore
    private let prefillCore: PrefillCore

    private var decodeWorkspace: DecodeWorkspace
    private var prefillWorkspace: PrefillWorkspace
    private var chunkedDriver: (any ChunkedTextSessionDriving)?
    private var monolithicDriver: MonolithicModelSessionDriver?
    private var visionService: VisionService?
    private var imageFeatures: VisionFeatureBank?

    private(set) var currentPosition: Int = 0
    private(set) var state: State = .idle
    private(set) var metrics = Metrics()
    private(set) var promptState: PromptState?
    private(set) var generationCount: Int = 0
    private(set) var lastGenerationReport: GenerationReport?
    private(set) var preparedPrefillTokenCount: Int?
    private(set) var latestPrefillDecision: PrefillDecision?
    private(set) var usedSpeculativeDecode: Bool = false
    private(set) var speculativeCounters = SpeculativeCounters()

    /// Token IDs currently held in the chunked-driver KV cache (prompt + generated).
    /// Populated when the chunked-no-prefill path ingests tokens through the decode
    /// loop. Used to detect a clean prefix on the next `runTokens` call so we can
    /// skip ingesting tokens that are already in the cache (chat-history reuse).
    private var lastIngestedTokenIDs: [Int32] = []
    private(set) var lastContinuationSkippedTokens: Int = 0

    init(
        bundle: ModelBundle,
        cacheArena: KVCacheArena,
        metricsSink: any MetricsSink
    ) {
        self.bundle = bundle
        self.cacheArena = cacheArena
        self.metricsSink = metricsSink
        self.decodeCore = DecodeCore(bundle: bundle)
        self.prefillCore = PrefillCore(bundle: bundle)
        self.decodeWorkspace = DecodeWorkspace(descriptor: bundle.descriptor)
        self.prefillWorkspace = PrefillWorkspace(descriptor: bundle.descriptor)
        if let visionArtifact = bundle.visionArtifact {
            self.visionService = VisionService(
                artifact: visionArtifact,
                hiddenSize: bundle.descriptor.hiddenSize
            )
        }
    }

    public func begin(promptTokens: Int) async {
        let clock = ContinuousClock()
        currentPosition = 0
        state = .running
        metrics = Metrics()
        metrics.promptTokens = promptTokens
        metrics.startedAt = clock.now
        preparedPrefillTokenCount = nil
        latestPrefillDecision = nil
        usedSpeculativeDecode = false
        speculativeCounters = SpeculativeCounters()
        decodeWorkspace.resetSequenceState()
        await cacheArena.beginSequence()
    }

    public func advance(by tokenCount: Int = 1) async {
        currentPosition += tokenCount
        metrics.generatedTokens += tokenCount
        await cacheArena.append(count: tokenCount)
    }

    public func finish() {
        let clock = ContinuousClock()
        state = .finished
        metrics.finishedAt = clock.now
    }

    public func fail(_ message: String) {
        let clock = ContinuousClock()
        state = .failed(message)
        metrics.finishedAt = clock.now
    }

    public func reset() async {
        currentPosition = 0
        state = .idle
        metrics = Metrics()
        promptState = nil
        imageFeatures = nil
        lastGenerationReport = nil
        preparedPrefillTokenCount = nil
        latestPrefillDecision = nil
        usedSpeculativeDecode = false
        speculativeCounters = SpeculativeCounters()
        lastIngestedTokenIDs.removeAll(keepingCapacity: true)
        lastContinuationSkippedTokens = 0
        decodeWorkspace.resetSequenceState()
        chunkedDriver?.reset()
        monolithicDriver?.reset()
        await cacheArena.beginSequence()
    }

    func primeRuntimeIfNeeded() async throws {
        guard bundle.runtimeMode != .monolithic else { return }
        let startedAt = CFAbsoluteTimeGetCurrent()
        func log(_ message: String) {
            let elapsed = CFAbsoluteTimeGetCurrent() - startedAt
            print(String(format: "[Mocha] [InferenceSession.primeRuntimeIfNeeded] +%.2fs %@", elapsed, message))
        }

        log("begin")
        _ = try await ensureChunkedDriver()
        log("chunked driver ensured")
        await reset()
        log("reset complete")
    }

    func installChunkedDriverForTesting(_ driver: any ChunkedTextSessionDriving) {
        self.chunkedDriver = driver
    }

    @discardableResult
    public func prepare(_ request: GenerationRequest) async throws -> PromptState {
        let tokenIDs = bundle.tokenizer.encode(text: formattedPrompt(for: request)).map(Int32.init)
        let promptState = PromptState(
            request: request,
            tokenIDs: tokenIDs,
            hasImage: request.image != nil
        )

        if let image = request.image {
            guard let visionService else {
                throw MochaRuntimeError.visionNotAvailable
            }
            guard promptState.imageTokenCount > 0 else {
                throw MochaRuntimeError.imagePromptMissingTokens
            }
            let features = try visionService.process(image)
            guard promptState.imageTokenCount <= features.injectionCount else {
                throw MochaRuntimeError.imageFeatureMismatch(
                    expected: promptState.imageTokenCount,
                    available: features.injectionCount
                )
            }
            imageFeatures = features
        } else {
            imageFeatures = nil
        }

        await begin(promptTokens: promptState.promptTokenCount)
        if bundle.runtimeMode == .monolithic {
            latestPrefillDecision = Self.prefillDecision(
                runtimeMode: bundle.runtimeMode,
                driverHasPrefill: false,
                promptTokenCount: promptState.promptTokenCount,
                prefillSequenceLength: 0
            )
        } else {
            let driver = try await ensureChunkedDriver()
            let decision = Self.prefillDecision(
                runtimeMode: bundle.runtimeMode,
                driverHasPrefill: driver.hasPrefill,
                promptTokenCount: promptState.promptTokenCount,
                prefillSequenceLength: driver.prefillSequenceLength
            )
            latestPrefillDecision = decision
            if decision.shouldPrepareWorkspace {
                _ = try prefillCore.preparePrompt(
                    tokenIDs: promptState.tokenIDs,
                    imageFeatures: imageFeatures,
                    workspace: &prefillWorkspace
                )
                preparedPrefillTokenCount = promptState.promptTokenCount
            }
        }
        self.promptState = promptState
        return promptState
    }

    public func prepareDecodeStep(tokenID: Int32) throws -> DecodeWorkspace.Snapshot {
        let snapshot = try decodeCore.prepareStep(
            tokenID: tokenID,
            position: currentPosition,
            workspace: &decodeWorkspace
        )
        return snapshot
    }

    public func prepareDecodeImageStep(featureIndex: Int) throws -> DecodeWorkspace.Snapshot {
        guard let imageFeatures else {
            throw MochaRuntimeError.visionNotAvailable
        }
        return try decodeCore.prepareImageStep(
            featureIndex: featureIndex,
            features: imageFeatures,
            position: currentPosition,
            workspace: &decodeWorkspace
        )
    }

    public func prefillSnapshot() -> PrefillWorkspace.Snapshot? {
        guard bundle.runtimeMode != .monolithic else { return nil }
        guard let preparedPrefillTokenCount else { return nil }
        return prefillWorkspace.snapshot(sequenceLength: preparedPrefillTokenCount)
    }

    public func stream(_ request: GenerationRequest) -> AsyncThrowingStream<String, Error> {
        AsyncThrowingStream { continuation in
            Task {
                do {
                    try await run(request, continuation: continuation)
                    continuation.finish()
                } catch {
                    fail(error.localizedDescription)
                    continuation.finish(throwing: error)
                }
            }
        }
    }

    public func generate(_ request: GenerationRequest) async throws -> String {
        try await generateTrace(request).text
    }

    public func generateTrace(_ request: GenerationRequest) async throws -> GenerationTrace {
        var text = ""
        var tokenIDs: [Int32] = []
        try await runTokens(request) { tokenID, tokenText in
            tokenIDs.append(tokenID)
            text += tokenText
        }
        return GenerationTrace(text: text, tokenIDs: tokenIDs, report: lastGenerationReport)
    }

    public func runtimeDiagnostics() -> RuntimeDiagnostics {
        var diagnostics = chunkedDriver?.runtimeDiagnostics()
            ?? monolithicDriver?.runtimeDiagnostics()
            ?? RuntimeDiagnostics()
        let contract = bundle.runtimeContract
        diagnostics.setNote("runtime.contract.runtime_mode", value: contract.runtimeMode)
        diagnostics.setNote("runtime.contract.supports_dynamic_context", value: "\(contract.supportsDynamicContext)")
        diagnostics.setNote("runtime.contract.decode_step_tokens", value: "\(contract.decodeStepTokens)")
        diagnostics.setNote("runtime.contract.context_length", value: "\(contract.contextLength)")
        diagnostics.setNote("runtime.contract.kv_cache_mode", value: contract.kvCacheMode.rawValue)
        diagnostics.setNote(
            "runtime.contract.prefill_sequence_length",
            value: contract.prefillSequenceLength.map(String.init) ?? "none"
        )
        if let promptState {
            diagnostics.setNote("runtime.prompt.token_count", value: "\(promptState.promptTokenCount)")
        }
        diagnostics.setNote(
            "runtime.prompt.continuation_used",
            value: "\(lastContinuationSkippedTokens > 0)"
        )
        diagnostics.setNote(
            "runtime.prompt.continuation_skipped_tokens",
            value: "\(lastContinuationSkippedTokens)"
        )
        if let latestPrefillDecision {
            diagnostics.setNote("runtime.prompt.prefill_eligible", value: "\(latestPrefillDecision.eligible)")
            diagnostics.setNote(
                "runtime.prompt.prefill_used",
                value: "\(latestPrefillDecision.ingestionPath == "prefill")"
            )
            diagnostics.setNote(
                "runtime.prompt.prefill_skipped_reason",
                value: latestPrefillDecision.skippedReason ?? "none"
            )
            diagnostics.setNote(
                "runtime.prompt.ingestion_path",
                value: latestPrefillDecision.ingestionPath
            )
            diagnostics.setNote(
                "runtime.prompt.used_token_by_token_prompt_ingestion",
                value: "\(latestPrefillDecision.ingestionPath == "decode_token_by_token_fallback")"
            )
        }
        let speculativeState = Self.speculativeRuntimeState(
            driverHasSpeculative: chunkedDriver?.hasSpeculative ?? false,
            usedSpeculative: usedSpeculativeDecode
        )
        diagnostics.setNote("runtime.speculative.loaded", value: "\(speculativeState.loaded)")
        diagnostics.setNote("runtime.speculative.used", value: "\(speculativeState.used)")
        diagnostics.setNote(
            "runtime.speculative.orchestration_state",
            value: speculativeState.orchestrationState
        )
        diagnostics.setNote("runtime.speculative.rounds", value: "\(speculativeCounters.rounds)")
        diagnostics.setNote("runtime.speculative.drafted_tokens", value: "\(speculativeCounters.draftedTokens)")
        diagnostics.setNote(
            "runtime.speculative.accepted_draft_tokens",
            value: "\(speculativeCounters.acceptedDraftTokens)"
        )
        diagnostics.setNote(
            "runtime.speculative.acceptance_rate",
            value: speculativeCounters.acceptanceRate.map { String(format: "%.4f", $0) } ?? "n/a"
        )
        return diagnostics
    }

    public func generationReport() -> GenerationReport? {
        lastGenerationReport
    }

    private func run(
        _ request: GenerationRequest,
        continuation: AsyncThrowingStream<String, Error>.Continuation
    ) async throws {
        try await runTokens(request) { _, text in
            continuation.yield(text)
        }
    }

    private func runTokens(
        _ request: GenerationRequest,
        onToken: (Int32, String) -> Void
    ) async throws {
        let generationIndex = generationCount + 1
        let startPhase: BenchmarkStartPhase = generationCount == 0 ? .cold : .warm
        let generationStart = CFAbsoluteTimeGetCurrent()

        // Pre-tokenize so we can detect a clean prompt-prefix continuation
        // BEFORE prepare()/begin() reset the KV cache. Continuation only
        // applies to chunked text bundles without an image input.
        let formatted = formattedPrompt(for: request)
        let newTokenIDs = bundle.tokenizer.encode(text: formatted).map(Int32.init)
        let canContinue = canContinueWithExistingKV(
            request: request,
            newTokenIDs: newTokenIDs
        )

        let prepared: PromptState
        let suffixStart: Int
        if canContinue {
            suffixStart = lastIngestedTokenIDs.count
            prepared = try await prepareForContinuation(
                request: request,
                tokenIDs: newTokenIDs
            )
            lastContinuationSkippedTokens = suffixStart
        } else {
            prepared = try await prepare(request)
            suffixStart = 0
            lastIngestedTokenIDs.removeAll(keepingCapacity: true)
            lastContinuationSkippedTokens = 0
        }

        guard prepared.promptTokenCount < bundle.descriptor.contextLength else {
            throw MochaRuntimeError.promptTooLong(
                actual: prepared.promptTokenCount,
                max: bundle.descriptor.contextLength
            )
        }

        if bundle.runtimeMode == .monolithic {
            try await runMonolithicTokens(
                request,
                prepared: prepared,
                generationStart: generationStart,
                onToken: onToken
            )
            return
        }

        let driver = try await ensureChunkedDriver()
        let firstToken: Int32
        if !canContinue,
           driver.hasPrefill,
           prepared.promptTokenCount <= driver.prefillSequenceLength {
            firstToken = try driver.prefill(
                tokenCount: prepared.promptTokenCount,
                workspace: prefillWorkspace
            )
            currentPosition = prepared.promptTokenCount
            await cacheArena.append(count: prepared.promptTokenCount)
            lastIngestedTokenIDs = Array(prepared.tokenIDs)
        } else {
            if !canContinue {
                driver.reset()
            }
            var next: Int32 = 0
            var imageFeatureIndex = 0
            for position in suffixStart..<prepared.tokenIDs.count {
                let tokenID = prepared.tokenIDs[position]
                let snapshot: DecodeWorkspace.Snapshot
                if prepared.hasImage,
                   tokenID == VisionFeatureBank.imageTokenID,
                   imageFeatureIndex < prepared.imageTokenCount {
                    snapshot = try prepareDecodeImageStep(featureIndex: imageFeatureIndex)
                    imageFeatureIndex += 1
                } else {
                    snapshot = try prepareDecodeStep(tokenID: tokenID)
                }
                next = try driver.decode(snapshot: snapshot, workspace: decodeWorkspace)
                currentPosition = position + 1
                await cacheArena.append(count: 1)
                lastIngestedTokenIDs.append(tokenID)
            }
            firstToken = next
        }

        var pendingTokenIDs = [firstToken]
        let eosIDs: Set<Int32> = [Int32(bundle.descriptor.eosTokenID), 1, 106, 151645]
        let timeToFirstToken = shouldEmitToken(
            nextID: firstToken,
            eosIDs: eosIDs,
            currentPosition: currentPosition
        ) ? CFAbsoluteTimeGetCurrent() - generationStart : nil
        let start = CFAbsoluteTimeGetCurrent()
        var emitted = 0

        while emitted < request.maxTokens {
            guard !pendingTokenIDs.isEmpty else { break }
            let nextID = pendingTokenIDs.removeFirst()
            if eosIDs.contains(nextID) { break }
            if currentPosition >= bundle.descriptor.contextLength { break }

            let text = bundle.tokenizer.decode(tokens: [Int(nextID)])
            onToken(nextID, text)
            emitted += 1
            metrics.generatedTokens = emitted
            lastIngestedTokenIDs.append(nextID)

            if emitted >= request.maxTokens { break }
            if !pendingTokenIDs.isEmpty { continue }
            if currentPosition >= bundle.descriptor.contextLength { break }

            let snapshot = try prepareDecodeStep(tokenID: nextID)
            let remainingBudget = request.maxTokens - emitted
            let remainingContext = bundle.descriptor.contextLength - currentPosition
            let round = try driver.decodeRound(
                snapshot: snapshot,
                workspace: decodeWorkspace,
                maxOutputTokens: min(remainingBudget, remainingContext)
            )
            pendingTokenIDs.append(contentsOf: round.tokenIDs)
            await advance(by: round.consumedTokenCount)
            recordSpeculativeRound(round)
        }

        let elapsed = CFAbsoluteTimeGetCurrent() - start
        let tokensPerSecond = elapsed > 0 ? Double(emitted) / elapsed : 0
        let totalDuration = CFAbsoluteTimeGetCurrent() - generationStart
        let endToEndTokensPerSecond = totalDuration > 0 ? Double(emitted) / totalDuration : 0
        await record(
            generationIndex: generationIndex,
            startPhase: startPhase,
            tokensPerSecond: tokensPerSecond,
            endToEndTokensPerSecond: endToEndTokensPerSecond,
            totalDurationSeconds: totalDuration,
            timeToFirstTokenSeconds: timeToFirstToken,
            peakMemoryBytes: nil,
            promptSHA256: Self.sha256(request.prompt),
            requestedMaxTokens: request.maxTokens
        )
        generationCount = generationIndex
        finish()
    }

    private func ensureChunkedDriver() async throws -> any ChunkedTextSessionDriving {
        if let chunkedDriver {
            return chunkedDriver
        }
        let driver: any ChunkedTextSessionDriving
        switch bundle.runtimeMode {
        case .chunkedText:
            driver = try await DenseChunkedModelSessionDriver.load(bundle: bundle)
        default:
            driver = try await ChunkedModelSessionDriver.load(bundle: bundle)
        }
        self.chunkedDriver = driver
        return driver
    }

    private func recordSpeculativeRound(_ round: ChunkDecodeRound) {
        guard round.usedSpeculative else { return }
        usedSpeculativeDecode = true
        speculativeCounters.rounds += 1
        speculativeCounters.draftedTokens += round.draftedTokenCount
        speculativeCounters.acceptedDraftTokens += round.acceptedDraftTokenCount
    }

    private func ensureMonolithicDriver() throws -> MonolithicModelSessionDriver {
        if let monolithicDriver {
            return monolithicDriver
        }
        let start = CFAbsoluteTimeGetCurrent()
        print("[Mocha] [InferenceSession.ensureMonolithicDriver] +0.00s begin")
        let driver = try MonolithicModelSessionDriver(bundle: bundle)
        let elapsed = CFAbsoluteTimeGetCurrent() - start
        print(
            "[Mocha] [InferenceSession.ensureMonolithicDriver] +\(String(format: "%.2f", elapsed))s driver created"
        )
        self.monolithicDriver = driver
        return driver
    }

    private func runMonolithicTokens(
        _ request: GenerationRequest,
        prepared: PromptState,
        generationStart: CFAbsoluteTime,
        onToken: (Int32, String) -> Void
    ) async throws {
        let generationIndex = generationCount + 1
        let startPhase: BenchmarkStartPhase = generationCount == 0 ? .cold : .warm
        guard !prepared.hasImage else {
            throw MochaRuntimeError.visionNotImplemented
        }

        let stageStart = CFAbsoluteTimeGetCurrent()
        print(
            "[Mocha] [InferenceSession.runMonolithicTokens] +0.00s begin prompt_tokens=\(prepared.promptTokenCount) max_tokens=\(request.maxTokens)"
        )
        let driver = try ensureMonolithicDriver()
        driver.reset()
        print("[Mocha] [InferenceSession.runMonolithicTokens] +\(String(format: "%.2f", CFAbsoluteTimeGetCurrent() - stageStart))s driver ready")

        var nextID: Int32 = 0
        for (position, tokenID) in prepared.tokenIDs.enumerated() {
            if position == 0 {
                print(
                    "[Mocha] [InferenceSession.runMonolithicTokens] +\(String(format: "%.2f", CFAbsoluteTimeGetCurrent() - stageStart))s prompt ingestion begin"
                )
            }
            nextID = try driver.decode(tokenID: tokenID, position: position)
            if position == 0 || position + 1 == prepared.tokenIDs.count {
                print(
                    "[Mocha] [InferenceSession.runMonolithicTokens] +\(String(format: "%.2f", CFAbsoluteTimeGetCurrent() - stageStart))s prompt decode step complete position=\(position)"
                )
            }
            currentPosition = position + 1
            await cacheArena.append(count: 1)
        }
        print(
            "[Mocha] [InferenceSession.runMonolithicTokens] +\(String(format: "%.2f", CFAbsoluteTimeGetCurrent() - stageStart))s prompt ingestion complete next_id=\(nextID)"
        )

        let eosIDs: Set<Int32> = [Int32(bundle.descriptor.eosTokenID), 1, 106, 151645]
        let timeToFirstToken = shouldEmitToken(
            nextID: nextID,
            eosIDs: eosIDs,
            currentPosition: currentPosition
        ) ? CFAbsoluteTimeGetCurrent() - generationStart : nil
        let start = CFAbsoluteTimeGetCurrent()
        var emitted = 0

        for _ in 0..<request.maxTokens {
            if eosIDs.contains(nextID) { break }
            if currentPosition >= bundle.descriptor.contextLength { break }

            let text = bundle.tokenizer.decode(tokens: [Int(nextID)])
            onToken(nextID, text)
            emitted += 1
            if emitted == 1 {
                print(
                    "[Mocha] [InferenceSession.runMonolithicTokens] +\(String(format: "%.2f", CFAbsoluteTimeGetCurrent() - stageStart))s first token emitted token_id=\(nextID)"
                )
            }

            print(
                "[Mocha] [InferenceSession.runMonolithicTokens] +\(String(format: "%.2f", CFAbsoluteTimeGetCurrent() - stageStart))s decode next token begin position=\(currentPosition)"
            )
            nextID = try driver.decode(tokenID: nextID, position: currentPosition)
            print(
                "[Mocha] [InferenceSession.runMonolithicTokens] +\(String(format: "%.2f", CFAbsoluteTimeGetCurrent() - stageStart))s decode next token complete position=\(currentPosition) next_id=\(nextID)"
            )
            await advance(by: 1)
            metrics.generatedTokens = emitted
        }

        let elapsed = CFAbsoluteTimeGetCurrent() - start
        let tokensPerSecond = elapsed > 0 ? Double(emitted) / elapsed : 0
        let totalDuration = CFAbsoluteTimeGetCurrent() - generationStart
        let endToEndTokensPerSecond = totalDuration > 0 ? Double(emitted) / totalDuration : 0
        await record(
            generationIndex: generationIndex,
            startPhase: startPhase,
            tokensPerSecond: tokensPerSecond,
            endToEndTokensPerSecond: endToEndTokensPerSecond,
            totalDurationSeconds: totalDuration,
            timeToFirstTokenSeconds: timeToFirstToken,
            peakMemoryBytes: nil,
            promptSHA256: Self.sha256(request.prompt),
            requestedMaxTokens: request.maxTokens
        )
        generationCount = generationIndex
        finish()
    }

    private func shouldEmitToken(
        nextID: Int32,
        eosIDs: Set<Int32>,
        currentPosition: Int
    ) -> Bool {
        !eosIDs.contains(nextID) && currentPosition < bundle.descriptor.contextLength
    }

    static func shouldPreparePrefill(
        runtimeMode: RuntimeManifest.RuntimeMode,
        driverHasPrefill: Bool,
        promptTokenCount: Int,
        prefillSequenceLength: Int
    ) -> Bool {
        prefillDecision(
            runtimeMode: runtimeMode,
            driverHasPrefill: driverHasPrefill,
            promptTokenCount: promptTokenCount,
            prefillSequenceLength: prefillSequenceLength
        ).shouldPrepareWorkspace
    }

    static func prefillDecision(
        runtimeMode: RuntimeManifest.RuntimeMode,
        driverHasPrefill: Bool,
        promptTokenCount: Int,
        prefillSequenceLength: Int
    ) -> PrefillDecision {
        if runtimeMode == .monolithic {
            return PrefillDecision(
                eligible: false,
                shouldPrepareWorkspace: false,
                skippedReason: "monolithic_runtime",
                ingestionPath: "monolithic_decode"
            )
        }
        guard driverHasPrefill else {
            return PrefillDecision(
                eligible: false,
                shouldPrepareWorkspace: false,
                skippedReason: "driver_has_no_prefill",
                ingestionPath: "decode_token_by_token_fallback"
            )
        }
        guard prefillSequenceLength > 0, promptTokenCount <= prefillSequenceLength else {
            return PrefillDecision(
                eligible: false,
                shouldPrepareWorkspace: false,
                skippedReason: "prompt_exceeds_prefill_window",
                ingestionPath: "decode_token_by_token_fallback"
            )
        }
        return PrefillDecision(
            eligible: true,
            shouldPrepareWorkspace: true,
            skippedReason: nil,
            ingestionPath: "prefill"
        )
    }

    static func speculativeRuntimeState(
        driverHasSpeculative: Bool,
        usedSpeculative: Bool
    ) -> SpeculativeRuntimeState {
        guard driverHasSpeculative else {
            return SpeculativeRuntimeState(
                loaded: false,
                used: false,
                orchestrationState: "unavailable"
            )
        }
        if usedSpeculative {
            return SpeculativeRuntimeState(
                loaded: true,
                used: true,
                orchestrationState: "active"
            )
        }
        return SpeculativeRuntimeState(
            loaded: true,
            used: false,
            orchestrationState: "loaded_but_inactive"
        )
    }

    private func formattedPrompt(for request: GenerationRequest) -> String {
        if request.isPromptFormatted {
            return request.prompt
        }
        return PromptFormatting.formatSingleTurnPrompt(
            architecture: bundle.descriptor.architecture,
            prompt: request.prompt,
            hasImage: request.image != nil,
            imageTokenCount: VisionFeatureBank.imageTokenCount
        )
    }

    /// Returns true when the new prompt extends the previously ingested KV
    /// state cleanly — i.e. its token IDs start with the cached prefix and
    /// there is at least one new token to ingest.
    ///
    /// Continuation is currently only supported for chunked text bundles
    /// without an image input. Monolithic and multimodal paths still take
    /// the full reset path.
    private func canContinueWithExistingKV(
        request: GenerationRequest,
        newTokenIDs: [Int32]
    ) -> Bool {
        guard bundle.runtimeMode != .monolithic else { return false }
        guard request.image == nil else { return false }
        guard chunkedDriver != nil else { return false }
        guard !lastIngestedTokenIDs.isEmpty else { return false }
        guard newTokenIDs.count > lastIngestedTokenIDs.count else { return false }
        return newTokenIDs.prefix(lastIngestedTokenIDs.count)
            .elementsEqual(lastIngestedTokenIDs)
    }

    /// Set up generation state for a continuation call: refresh metrics and
    /// `promptState` for the new request, but DO NOT reset KV cache, decode
    /// workspace, or `currentPosition`. Mirrors the bookkeeping side of
    /// `prepare()` minus the resets.
    private func prepareForContinuation(
        request: GenerationRequest,
        tokenIDs: [Int32]
    ) async throws -> PromptState {
        let promptState = PromptState(
            request: request,
            tokenIDs: tokenIDs,
            hasImage: false
        )
        imageFeatures = nil
        let clock = ContinuousClock()
        state = .running
        metrics = Metrics()
        metrics.promptTokens = promptState.promptTokenCount
        metrics.startedAt = clock.now
        preparedPrefillTokenCount = nil
        usedSpeculativeDecode = false
        speculativeCounters = SpeculativeCounters()
        latestPrefillDecision = Self.prefillDecision(
            runtimeMode: bundle.runtimeMode,
            driverHasPrefill: false,
            promptTokenCount: promptState.promptTokenCount,
            prefillSequenceLength: 0
        )
        self.promptState = promptState
        return promptState
    }

    public func record(
        generationIndex: Int,
        startPhase: BenchmarkStartPhase,
        tokensPerSecond: Double,
        endToEndTokensPerSecond: Double,
        totalDurationSeconds: Double,
        timeToFirstTokenSeconds: Double?,
        peakMemoryBytes: UInt64?,
        promptSHA256: String?,
        requestedMaxTokens: Int?
    ) async {
        let diagnostics = runtimeDiagnostics()
        let snapshot = BenchmarkSnapshot(
            modelName: bundle.descriptor.modelName,
            runtimeMode: bundle.runtimeMode.rawValue,
            startPhase: startPhase,
            promptTokens: metrics.promptTokens,
            generatedTokens: metrics.generatedTokens,
            tokensPerSecond: tokensPerSecond,
            timeToFirstTokenSeconds: timeToFirstTokenSeconds,
            endToEndTokensPerSecond: endToEndTokensPerSecond,
            totalDurationSeconds: totalDurationSeconds,
            peakMemoryBytes: peakMemoryBytes,
            promptSHA256: promptSHA256,
            requestedMaxTokens: requestedMaxTokens
        )
        await metricsSink.record(snapshot)

        lastGenerationReport = GenerationReport(
            generationIndex: generationIndex,
            startPhase: startPhase,
            promptTokens: metrics.promptTokens,
            generatedTokens: metrics.generatedTokens,
            timeToFirstTokenSeconds: timeToFirstTokenSeconds,
            decodeTokensPerSecond: tokensPerSecond,
            endToEndTokensPerSecond: endToEndTokensPerSecond,
            totalDurationSeconds: totalDurationSeconds,
            runtimeDiagnostics: diagnostics
        )
    }

    private static func sha256(_ string: String) -> String {
        let digest = SHA256.hash(data: Data(string.utf8))
        return digest.map { String(format: "%02x", $0) }.joined()
    }
}
