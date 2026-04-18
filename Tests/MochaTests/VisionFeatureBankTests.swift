import CoreML
import XCTest
@testable import Mocha

final class VisionFeatureBankTests: XCTestCase {
    func testCopyFeatureCopiesExpectedRow() throws {
        let hiddenSize = 4
        let features = try MLMultiArray(
            shape: [1, NSNumber(value: VisionFeatureBank.imageTokenCount), NSNumber(value: hiddenSize)],
            dataType: .float16
        )
        let pointer = features.dataPointer.bindMemory(to: UInt16.self, capacity: features.count)
        for index in 0..<features.count {
            pointer[index] = UInt16(index + 1)
        }

        let bank = VisionFeatureBank(features: features, hiddenSize: hiddenSize)
        var destination = [UInt16](repeating: 0, count: hiddenSize)
        try destination.withUnsafeMutableBufferPointer {
            try bank.copyFeature(at: 2, into: $0)
        }

        XCTAssertEqual(destination, [9, 10, 11, 12])
        XCTAssertEqual(bank.injectionCount, VisionFeatureBank.imageTokenCount)
    }

    func testCopyFeatureRejectsOutOfRangeIndex() throws {
        let hiddenSize = 2
        let features = try MLMultiArray(
            shape: [1, 1, NSNumber(value: hiddenSize)],
            dataType: .float16
        )
        let bank = VisionFeatureBank(features: features, hiddenSize: hiddenSize)
        var destination = [UInt16](repeating: 0, count: hiddenSize)

        XCTAssertThrowsError(
            try destination.withUnsafeMutableBufferPointer {
                try bank.copyFeature(at: 1, into: $0)
            }
        )
    }
}
