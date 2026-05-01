func testImgClass(inputPath: String, outputPath: String) {

    let img = ThreeChannelImage(inputPath: inputPath)
    img.computeGreyImageFast()
    img.writeGrayData(outputPath: outputPath)
}

func testMedianFilter(inputPath: String, outputPath: String) {

    let img = ThreeChannelImage(inputPath: inputPath)
    img.medianFilter(kernelSize: 3)
    img.writeBufferHolder(outputPath: outputPath)
}

func testBilateralFilter(inputPath: String, outputPath: String) {

    let img = ThreeChannelImage(inputPath: inputPath)
    img.medianFilter(kernelSize: 3)
    img.commitBuffer()
    img.bilateralFilter(kernelSize: 5, sigma: 40.0)
    img.commitBuffer()
    img.writeBufferHolder(outputPath: outputPath)
}
