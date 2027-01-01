import Accelerate

/// To and from the spectrum the model works on, for one piece of a song.
final class Spectrum {
    static let size = 2048
    static let hop = 512
    static let frames = 862
    /// Both channels, real and imaginary, for each frequency.
    static let width = (size / 2 + 1) * 4
    /// Ten seconds at 44.1 kHz.
    static let samples = 441_000

    /// The mask that leaves all of it: ones, and no imaginary part.
    static let everything = [Float16]((0..<frames * width).map { $0 % 2 == 0 ? 1 : 0 })

    private let setup: FFTSetup
    private let window: [Float]
    /// What the windows add up to, to divide by on the way back.
    private let sums: [Float]
    private var real = [Float](repeating: 0, count: size / 2)
    private var imaginary = [Float](repeating: 0, count: size / 2)
    private var block = [Float](repeating: 0, count: size)

    init() {
        setup = vDSP_create_fftsetup(vDSP_Length(Self.size.trailingZeroBitCount), FFTRadix(kFFTRadix2))!
        let window = (0..<Self.size).map { Float(0.5 - 0.5 * cos(2 * Double.pi * Double($0) / Double(Self.size))) }
        var sums = [Float](repeating: 0, count: Self.hop * (Self.frames - 1) + Self.size)
        for frame in 0..<Self.frames {
            for place in 0..<Self.size { sums[frame * Self.hop + place] += window[place] * window[place] }
        }
        self.window = window
        self.sums = sums
    }

    deinit { vDSP_destroy_fftsetup(setup) }

    /// `channels` are `samples` long. The answer is each frame's frequencies in
    /// turn, each left then right, real then imaginary.
    func forward(_ channels: [[Float]]) -> [Float] {
        let (size, half) = (Self.size, Self.size / 2)
        var result = [Float](repeating: 0, count: Self.frames * Self.width)
        for (channel, sound) in channels.enumerated() {
            // mirrored at each end, so that the first frame is centred on the start
            let before = sound[1...half].reversed()
            let after = sound[(sound.count - half - 1)..<(sound.count - 1)].reversed()
            let padded = before + sound + after
            for frame in 0..<Self.frames {
                padded.withUnsafeBufferPointer {
                    vDSP_vmul($0.baseAddress! + frame * Self.hop, 1, window, 1, &block, 1, vDSP_Length(size))
                }
                transform(FFTDirection(FFT_FORWARD), from: true)
                let start = frame * Self.width + channel * 2
                result.withUnsafeMutableBufferPointer { out in
                    // the transform's are doubled, and the last is kept with the first
                    out[start] = real[0] / 2
                    out[start + half * 4] = imaginary[0] / 2
                    for place in 1..<half {
                        out[start + place * 4] = real[place] / 2
                        out[start + place * 4 + 1] = imaginary[place] / 2
                    }
                }
            }
        }
        return result
    }

    /// The sound that's left when the spectrum goes through a mask.
    func backward(_ spectrum: [Float], mask: [Float16]) -> [[Float]] {
        let (size, half) = (Self.size, Self.size / 2)
        return (0..<2).map { channel in
            var sound = [Float](repeating: 0, count: sums.count)
            for frame in 0..<Self.frames {
                let start = frame * Self.width + channel * 2
                spectrum.withUnsafeBufferPointer { spectrum in
                    mask.withUnsafeBufferPointer { mask in
                        for place in 1..<half {
                            let at = start + place * 4
                            let (a, b) = (spectrum[at], spectrum[at + 1])
                            let (c, d) = (Float(mask[at]), Float(mask[at + 1]))
                            real[place] = a * c - b * d
                            imaginary[place] = a * d + b * c
                        }
                        // Nothing at 0 Hz, as the model was trained.
                        real[0] = 0
                        let last = start + half * 4
                        imaginary[0] = spectrum[last] * Float(mask[last]) - spectrum[last + 1] * Float(mask[last + 1])
                    }
                }
                transform(FFTDirection(FFT_INVERSE), from: false)
                sound.withUnsafeMutableBufferPointer {
                    let place = $0.baseAddress! + frame * Self.hop
                    vDSP_vma(block, 1, window, 1, place, 1, place, 1, vDSP_Length(size))
                }
            }
            return (0..<Self.samples).map { sound[$0 + half] / (sums[$0 + half] * Float(size)) }
        }
    }

    /// From `block` to `real` and `imaginary`, or back.
    private func transform(_ direction: FFTDirection, from isBlock: Bool) {
        let half = Self.size / 2
        real.withUnsafeMutableBufferPointer { real in
            imaginary.withUnsafeMutableBufferPointer { imaginary in
                var split = DSPSplitComplex(realp: real.baseAddress!, imagp: imaginary.baseAddress!)
                block.withUnsafeMutableBytes { bytes in
                    let pairs = bytes.bindMemory(to: DSPComplex.self).baseAddress!
                    if isBlock { vDSP_ctoz(pairs, 2, &split, 1, vDSP_Length(half)) }
                    vDSP_fft_zrip(setup, &split, 1, vDSP_Length(Self.size.trailingZeroBitCount), direction)
                    if !isBlock { vDSP_ztoc(&split, 1, pairs, 2, vDSP_Length(half)) }
                }
            }
        }
    }
}
