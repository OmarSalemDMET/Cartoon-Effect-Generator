// The Swift Programming Language
// https://docs.swift.org/swift-book

import CImage
import Foundation

@main
struct GraphicsApi {
    static func main() {
        //let inputPath = "./Mars.JPG"
        //let outputPath = "output_gray2.png"
        
        //test_img_class(inputPath: inputPath, outputPath: outputPath)
        testMedianFilter(inputPath: "./Football_Noise.bmp", outputPath: "./filtered_img.png")
        testBilateralFilter(inputPath: "./Football_Noise.bmp",  outputPath : "./filtered_img3.png")
    }
}
