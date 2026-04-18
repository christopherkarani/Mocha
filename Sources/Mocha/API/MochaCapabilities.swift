import Foundation

public struct MochaCapabilities: Sendable {
    public let modelName: String
    public let architecture: String
    public let runtimeMode: String
    public let contextLength: Int
    public let supportsVision: Bool
    public let runtimeContract: RuntimeContract

    init(bundle: ModelBundle) {
        self.modelName = bundle.descriptor.modelName
        self.architecture = bundle.descriptor.architecture
        self.runtimeMode = bundle.runtimeMode.rawValue
        self.contextLength = bundle.descriptor.contextLength
        self.supportsVision = bundle.supportsVision
        self.runtimeContract = bundle.runtimeContract
    }
}
