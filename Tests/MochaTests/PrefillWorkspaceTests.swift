import XCTest
@testable import Mocha

final class PrefillWorkspaceTests: XCTestCase {
    func testResetClearsReusableBuffers() {
        let descriptor = ModelDescriptor(
            modelName: "Test",
            architecture: "qwen2",
            hiddenSize: 8,
            contextLength: 32,
            vocabSize: 128,
            bosTokenID: 1,
            eosTokenID: 2,
            perLayerDim: 4,
            numLayers: 2,
            slidingWindow: 8
        )
        var workspace = PrefillWorkspace(descriptor: descriptor, initialTokenCapacity: 4)

        workspace.hiddenStates[0] = 7
        workspace.perLayerRaw[0] = 9
        workspace.causalMask[0] = 0xFC00
        workspace.lastPositionMask[0] = 0x3C00

        workspace.reset(sequenceLength: 3)

        XCTAssertEqual(workspace.allocatedTokenCapacity, 4)
        XCTAssertTrue(workspace.hiddenStates.allSatisfy { $0 == 0 })
        XCTAssertTrue(workspace.perLayerRaw.allSatisfy { $0 == 0 })
        XCTAssertTrue(workspace.causalMask.allSatisfy { $0 == 0 })
        XCTAssertTrue(workspace.lastPositionMask.allSatisfy { $0 == 0 })
    }
}
