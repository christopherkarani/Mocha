import Foundation

@inline(__always)
func mochaF32ToFp16(_ value: Float) -> UInt16 {
    let bits = value.bitPattern
    let sign = UInt16((bits >> 16) & 0x8000)
    let exp = Int((bits >> 23) & 0xFF) - 127 + 15
    let frac = UInt16((bits >> 13) & 0x3FF)
    if exp <= 0 { return sign }
    if exp >= 31 { return sign | 0x7C00 }
    return sign | UInt16(exp) << 10 | frac
}
