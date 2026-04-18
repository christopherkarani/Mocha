// swift-tools-version: 6.0
import PackageDescription

let package = Package(
    name: "Mocha",
    platforms: [
        .iOS(.v18),
        .macOS(.v15),
    ],
    products: [
        .library(name: "Mocha", targets: ["Mocha"]),
        .executable(name: "mocha-diagnostics", targets: ["MochaDiagnostics"]),
        .executable(name: "mocha-benchmark", targets: ["MochaBenchmark"]),
    ],
    dependencies: [
        .package(url: "https://github.com/huggingface/swift-transformers", from: "0.1.12"),
    ],
    targets: [
        .target(
            name: "Mocha",
            dependencies: [
                .product(name: "Transformers", package: "swift-transformers"),
            ],
            swiftSettings: [.swiftLanguageMode(.v5)]
        ),
        .executableTarget(
            name: "MochaDiagnostics",
            dependencies: ["Mocha"]
        ),
        .executableTarget(
            name: "MochaBenchmark",
            dependencies: ["Mocha"]
        ),
        .testTarget(
            name: "MochaTests",
            dependencies: ["Mocha"]
        ),
    ]
)
