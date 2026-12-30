// swift-tools-version: 6.0
import PackageDescription

let package = Package(
    name: "markery-stems",
    platforms: [.macOS(.v15)],
    products: [
        .library(name: "MarkeryStems", targets: ["MarkeryStems"]),
        .executable(name: "split-stems", targets: ["split-stems"]),
    ],
    targets: [
        .target(name: "MarkeryStems"),
        .executableTarget(name: "split-stems", dependencies: ["MarkeryStems"]),
        .testTarget(name: "MarkeryStemsTests", dependencies: ["MarkeryStems"]),
    ]
)
