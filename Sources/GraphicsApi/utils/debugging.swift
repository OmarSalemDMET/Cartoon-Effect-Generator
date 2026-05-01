public func loopOverNullTerminated(buf: UnsafeMutablePointer<UInt8>) {
    var t = buf
    var index = 0
    var i = 0
    while t.pointee != 0 {  // Check for null terminator [^59^]
        switch i {
        case 0: print("RED\(index): \(t.pointee)", terminator: "")
        case 1: print("GREEN\(index): \(t.pointee)", terminator: "")
        case 2: print("BLUE\(index): \(t.pointee)", terminator: "")
        default:
            i = -1
            print("")

        }
        t = t.successor()  
        index += 1
        i += 1

    }
}