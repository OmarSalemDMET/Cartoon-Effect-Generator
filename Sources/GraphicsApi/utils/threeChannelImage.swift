import CImage
import Foundation

public class ThreeChannelImage {
    private var width: Int32 = 0
    private var height: Int32 = 0
    private var channels: Int32 = 0
    private let data: UnsafeMutablePointer<stbi_uc>
    private var holderBuffer: UnsafeMutablePointer<stbi_uc>?
    private var grayData: UnsafeMutablePointer<UInt8>?
    init(inputPath: String) {
        guard let data = stbi_load(inputPath, &width, &height, &channels, 3) else {
            fatalError("Failed to load image: \(inputPath)")
        }
        self.data = data
        let pixelCount = Int(width) * Int(height)
        let byteCount = pixelCount * 3
        self.holderBuffer = UnsafeMutablePointer<UInt8>.allocate(capacity: byteCount)
        holderBuffer?.initialize(from: data, count: byteCount)

    }
    deinit {
        stbi_image_free(data)
        grayData?.deallocate()
        holderBuffer?.deallocate()

    }
    ///*Igray(p) = 0.3 IR(p) + 0.59 IG(p) + 0.11 IB(p)*
    /// returns the luminance data without mutating the original image

    func computeGreyImageFast() {

        guard grayData == nil else { return }

        let pixelCount = Int(width) * Int(height)

        let buffer = UnsafeMutablePointer<UInt8>.allocate(capacity: pixelCount)

        var src = data
        var dst = buffer

        for _ in 0..<pixelCount {

            let r = Int(src[0])
            let g = Int(src[1])
            let b = Int(src[2])

            dst.pointee = UInt8((77 * r + 150 * g + 29 * b) >> 8)

            src += 3
            dst += 1
        }

        grayData = buffer
    }

    func medianFilter(kernelSize: UInt32) {
        guard let outBuffer = self.holderBuffer else { return }

        let kernelPixelCount = Int(kernelSize * kernelSize)
        let radius = Int(kernelSize / 2)

        // Three separate kernels for each channel
        var redKernel = [UInt8](repeating: 0, count: kernelPixelCount)
        var greenKernel = [UInt8](repeating: 0, count: kernelPixelCount)
        var blueKernel = [UInt8](repeating: 0, count: kernelPixelCount)

        let totalSize = UInt(self.width) * UInt(self.height)
        var buffer = outBuffer

        for i in 0..<totalSize {
            let x = Int(i % UInt(self.width))
            let y = Int(i / UInt(self.width))

            var kernelIndex = 0

            for r in 0..<Int(kernelSize) {
                for c in 0..<Int(kernelSize) {

                    // Calculate neighbor position with boundary check
                    var px = x + (c - radius)
                    var py = y + (r - radius)

                    // Mirror at boundaries
                    if px < 0 { px = -px }
                    if px >= Int(self.width) { px = 2 * Int(self.width) - 2 - px }
                    if py < 0 { py = -py }
                    if py >= Int(self.height) { py = 2 * Int(self.height) - 2 - py }

                    px = max(0, min(Int(self.width) - 1, px))
                    py = max(0, min(Int(self.height) - 1, py))

                    let index: Int = (py * Int(self.width) + px) * 3

                    redKernel[kernelIndex] = data[index + 0]
                    greenKernel[kernelIndex] = data[index + 1]
                    blueKernel[kernelIndex] = data[index + 2]
                    kernelIndex += 1
                }
            }

            redKernel.sort()
            greenKernel.sort()
            blueKernel.sort()

            let medianIndex = kernelPixelCount / 2

            // Write interleaved RGB directly to holder buffer
            buffer[0] = redKernel[medianIndex]
            buffer[1] = greenKernel[medianIndex]
            buffer[2] = blueKernel[medianIndex]
            buffer += 3
        }
    }
    func bilateralFilter(kernelSize: UInt32, sigma: Float) {
        guard let outBuffer = self.holderBuffer else { return }

        let w = Int(self.width)
        let h = Int(self.height)
        let totalSize = w * h
        let radius = Int(kernelSize / 2)
        let kSize = Int(kernelSize)

        // 1. Pre-calculate Spatial Gaussian weights (invariant across the image)
        var spatialWeights = [Float](repeating: 0, count: kSize * kSize)
        for r in 0..<kSize {
            for c in 0..<kSize {
                let distSq = coordEuclideanDistanceSquared(
                    cx: Float(radius), cy: Float(radius),
                    px: Float(c), py: Float(r)
                )
                spatialWeights[r * kSize + c] = exp(-distSq / (2.0 * sigma * sigma))
            }
        }

        // 2. Single loop iteration over total pixel count
        for i in 0..<totalSize {
            let x = i % w
            let y = i / w

            let centerIdx = i * 3
            let centerPixel = RGBStruct(
                red: data[centerIdx],
                green: data[centerIdx + 1],
                blue: data[centerIdx + 2]
            )

            var sumRed: Float = 0
            var sumGreen: Float = 0
            var sumBlue: Float = 0
            var normalizationFactor: Float = 0

            for r in 0..<kSize {
                for c in 0..<kSize {
                    // Mirroring logic
                    var px = x + (c - radius)
                    var py = y + (r - radius)

                    if px < 0 { px = -px } else if px >= w { px = 2 * w - 2 - px }
                    if py < 0 { py = -py } else if py >= h { py = 2 * h - 2 - py }

                    let neighborIdx = (py * w + px) * 3
                    let neighborPixel = RGBStruct(
                        red: data[neighborIdx],
                        green: data[neighborIdx + 1],
                        blue: data[neighborIdx + 2]
                    )

                    // Retrieve pre-calculated spatial weight
                    let sWeight = spatialWeights[r * kSize + c]

                    // Compute range weight
                    let rWeight = rangeGaussian(c1: centerPixel, c2: neighborPixel, sigma: sigma)

                    let totalWeight = sWeight * rWeight

                    sumRed += Float(neighborPixel.red) * totalWeight
                    sumGreen += Float(neighborPixel.green) * totalWeight
                    sumBlue += Float(neighborPixel.blue) * totalWeight
                    normalizationFactor += totalWeight
                }
            }

            // 3. Normalize and write to holder buffer
            let destIdx = i * 3
            if normalizationFactor > 1e-6 {
                outBuffer[destIdx + 0] = UInt8(max(0, min(255, sumRed / normalizationFactor)))
                outBuffer[destIdx + 1] = UInt8(max(0, min(255, sumGreen / normalizationFactor)))
                outBuffer[destIdx + 2] = UInt8(max(0, min(255, sumBlue / normalizationFactor)))
            } else {
                // Fallback to center pixel if weights are too low (prevents NaN/Overflow)
                outBuffer[destIdx + 0] = centerPixel.red
                outBuffer[destIdx + 1] = centerPixel.green
                outBuffer[destIdx + 2] = centerPixel.blue
            }
        }
    }
    func applyLaplacianFilter() {
        // 1. Safety check and setup
        guard let grData = self.grayData else { return }

        let w = Int(self.width)
        let h = Int(self.height)
        let totalSize = w * h

        // Allocate new buffer for results
        let resultBuffer = UnsafeMutablePointer<UInt8>.allocate(capacity: totalSize)

        let kernel: [Int16] = [
            -1, -1, -1,
            -1, 8, -1,
            -1, -1, -1,
        ]

        for i in 0..<totalSize {
            let x = i % w
            let y = i / w

            var accumulator: Int = 0

            for r in 0..<3 {
                for c in 0..<3 {
                    var px = x + (c - 1)
                    var py = y + (r - 1)

                    if px < 0 { px = -px } else if px >= w { px = 2 * w - 2 - px }

                    if py < 0 { py = -py } else if py >= h { py = 2 * h - 2 - py }

                    let fetchIndex = py * w + px
                    accumulator += Int(grData[fetchIndex]) * Int(kernel[r * 3 + c])
                }
            }

            // Handle negative values and clamp to 0-255
            // Using abs() highlights all edges; adding 128 shows 'highs' and 'lows'
            let finalVal = abs(accumulator)
            resultBuffer[i] = UInt8(max(0, min(255, finalVal)))
        }

        self.grayData?.deallocate()
        self.grayData = resultBuffer
    }

    func commitBuffer() {
        guard let buffer = holderBuffer else { return }
        let byteCount = Int(width * height * 3)
        data.initialize(from: buffer, count: byteCount)
    }

    func writeGrayData(outputPath: String = "./grayImage.png") {
        if let k = self.grayData {
            let success: Int32 = stbi_write_png(outputPath, width, height, 1, k, width)
            if success != 0 {
                print("Saved grayscale image to: \(outputPath)")
            } else {
                print("Failed to save image")
            }
        } else {
            print("There are no greyData Loaded in Memory")
        }
    }

    func writeBufferHolder(outputPath: String) {
        if let k = self.holderBuffer {
            let success: Int32 = stbi_write_png(
                outputPath,
                width,
                height,
                3,
                k,
                width * 3
            )
            if success != 0 {
                print("Saved buffered image to: \(outputPath)")
            } else {
                print("Failed to save image")
            }
        } else {
            print("There are no data loaded in buffer")
        }
    }
}
