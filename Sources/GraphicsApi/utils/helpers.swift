import Foundation

public struct Point2D {
    let x, y: UInt
}

public struct RGBStruct {
    let red, green, blue: UInt8
}

@inline(__always)
func coordEuclideanDistanceSquared(cx: Float, cy: Float, px: Float, py: Float) -> Float {
    let dx = px - cx
    let dy = py - cy
    return dx * dx + dy * dy
}

@inline(__always)
func computeIntensitySquared(cx: RGBStruct, ci: RGBStruct) -> Float {
    // Cast to Float before subtraction to prevent UInt8 underflow traps
    let dr = Float(ci.red) - Float(cx.red)
    let dg = Float(ci.green) - Float(cx.green)
    let db = Float(ci.blue) - Float(cx.blue)
    return dr * dr + dg * dg + db * db
}

@inline(__always)
func spatialGaussian(sigma: Float, p1: Point2D, p2: Point2D) -> Float {
    let distanceSquared = coordEuclideanDistanceSquared(
        cx: Float(p1.x), cy: Float(p1.y), px: Float(p2.x), py: Float(p2.y))
    let twiceSigmaSquared = 2.0 * (sigma * sigma)
    return exp(-distanceSquared / twiceSigmaSquared)
}

@inline(__always)
func rangeGaussian(c1: RGBStruct, c2: RGBStruct, sigma: Float) -> Float {
    let intensitySquared = computeIntensitySquared(cx: c1, ci: c2)
    let twiceSigmaSquared = 2.0 * (sigma * sigma)
    return exp(-intensitySquared / twiceSigmaSquared)
}

@inline(__always)
func computeNormalizedTerm(sigma: Float, kernel: [RGBStruct], kernelSize: Int) -> Float {
    let midpoint = kernelSize / 2
    let centerIndex = (midpoint * kernelSize) + midpoint
    let centerPixel = kernel[centerIndex]

    let totalElements = kernelSize * kernelSize
    var result: Float = 0.0

    for i in 0..<totalElements {
        let column = i % kernelSize
        let row = i / kernelSize

        let pixel = kernel[i]

        let p1 = Point2D(x: UInt(midpoint), y: UInt(midpoint))
        let p2 = Point2D(x: UInt(column), y: UInt(row))

        let spatialGaussianComponent = spatialGaussian(sigma: sigma, p1: p1, p2: p2)
        let rangeGaussianComponent = rangeGaussian(c1: pixel, c2: centerPixel, sigma: sigma)

        result += spatialGaussianComponent * rangeGaussianComponent
    }

    return result
}


