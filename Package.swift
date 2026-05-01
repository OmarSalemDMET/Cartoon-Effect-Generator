// swift-tools-version: 6.2
import PackageDescription

let package = Package(
    name: "GraphicsApi",
    targets: [
        .executableTarget(
            name: "GraphicsApi",
            dependencies: ["CImage"]
            // NO .interoperabilityMode needed for C!
        ),
        .target(
            name: "CImage",
            publicHeadersPath: "include"
            // Just a plain C target - no special flags
        )
    ]
)
