import AVFoundation
import CoreML

public enum SplitError: Error {
    /// The file has no sound in it.
    case noSound
    /// Part of the file couldn't be read.
    case unreadable
    /// The model for a stem, or the trunk they all need, isn't there.
    case missingModel(String)
}

/// One stem of a song that has been split.
public struct SplitStem: Sendable {
    public let stem: Stem
    /// A WAV, as long as the song.
    public let file: URL
    /// Its loudest moment, in decibels against the song's.
    public let loudest: Double

    public init(stem: Stem, file: URL, loudest: Double) {
        (self.stem, self.file, self.loudest) = (stem, file, loudest)
    }

    /// Whether the song hasn't really got one: what's in it is only what was
    /// left over from the others. Ones that are there have been 33 dB down or
    /// louder, and ones that aren't 51 dB or quieter.
    public var isEmpty: Bool { loudest < -40 }
}

/// The loudest 0.4 seconds of some sound, as it goes by.
private struct Loudness {
    private var recent = [Float](repeating: 0, count: 4)
    private var sum: Float = 0
    private var count = 0
    private(set) var most: Float = 0

    mutating func add(_ left: Float, _ right: Float) {
        sum += left * left + right * right
        count += 1
        guard count == 4_410 else { return }
        recent.removeFirst()
        recent.append(sum)
        most = max(most, recent.reduce(0, +))
        (sum, count) = (0, 0)
    }

    func decibels(against other: Loudness) -> Double {
        10 * log10(Double(most + 1e-9) / Double(other.most + 1e-9))
    }
}

/// Splits songs into stems, one song at a time. Nothing leaves the Mac.
public actor Splitter {
    private let spectrum = Spectrum()
    private let trunk: MLModel
    private let heads: [(stem: Stem, model: MLModel)]
    /// All that are written: the heads', then what's left if it's wanted.
    private let stems: [Stem]
    /// Which heads are taken away to leave `other`. One that's part of another
    /// would go twice.
    private let taken: [Bool]

    /// `models` is the folder with `Trunk` and a model for each stem, as
    /// `.mlmodelc`, or as `.mlpackage`, which takes longer.
    public init(models: URL, stems: [Stem]) async throws {
        trunk = try await Self.load("Trunk", from: models)
        var heads: [(Stem, MLModel)] = []
        for stem in stems where stem != .other {
            heads.append((stem, try await Self.load(stem.rawValue, from: models)))
        }
        self.heads = heads
        self.stems = heads.map(\.0) + (stems.contains(.other) ? [.other] : [])
        taken = heads.map { head in !heads.contains { $0.0 == head.0.whole } }
    }

    private static func load(_ name: String, from folder: URL) async throws -> MLModel {
        let settings = MLModelConfiguration()
        settings.computeUnits = .cpuAndGPU
        let ready = folder.appending(path: "\(name).mlmodelc")
        if FileManager.default.fileExists(atPath: ready.path) {
            return try await MLModel.load(contentsOf: ready, configuration: settings)
        }
        let package = folder.appending(path: "\(name).mlpackage")
        guard FileManager.default.fileExists(atPath: package.path) else { throw SplitError.missingModel(name) }
        let made = try await MLModel.compileModel(at: package)
        defer { try? FileManager.default.removeItem(at: made) }
        return try await MLModel.load(contentsOf: made, configuration: settings)
    }

    /// Writes a WAV for each stem into `folder`, as long as the song and named
    /// after the stem's model. `progress` goes from 0 to 1. If it's cancelled or fails, what it had written is removed.
    public func split(
        _ song: URL, into folder: URL, progress: @Sendable (Double) -> Void = { _ in }
    ) async throws -> [SplitStem] {
        let source = try await Song(song)
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
        var written: [URL] = []
        do {
            var files: [AVAudioFile] = []
            for stem in stems {
                let place = folder.appending(path: "\(stem.rawValue).wav")
                // Whole numbers would flatten the peaks, which can be louder
                // than the song's own.
                files.append(
                    try AVAudioFile(
                        forWriting: place,
                        settings: [
                            AVFormatIDKey: kAudioFormatLinearPCM, AVSampleRateKey: 44_100, AVNumberOfChannelsKey: 2,
                            AVLinearPCMBitDepthKey: 32, AVLinearPCMIsFloatKey: true,
                        ], commonFormat: .pcmFormatFloat32, interleaved: false))
                written.append(place)
            }
            let loudest = try run(source, into: files, progress)
            return zip(stems, zip(written, loudest)).map { stem, made in
                SplitStem(stem: stem, file: made.0, loudest: made.1)
            }
        } catch {
            for place in written { try? FileManager.default.removeItem(at: place) }
            throw error
        }
    }

    /// Pieces overlap by half, fading from one to the next, as the model does
    /// worse at the ends of what it's given.
    private func run(_ source: Song, into files: [AVAudioFile], _ progress: (Double) -> Void) throws -> [Double] {
        let (piece, step) = (Spectrum.samples, Spectrum.samples / 2)
        let fade = (0..<step).map { Float(0.5 - 0.5 * cos(Double.pi * Double($0) / Double(step))) }
        let silence = [Float](repeating: 0, count: step)
        var sound = [silence, silence]
        // The second half of the last piece, for each stem.
        var tails = [[[Float]]](repeating: [silence, silence], count: files.count)
        var (read, done) = (0, 0)
        var isFirst = true
        var song = Loudness()
        var loudness = [Loudness](repeating: Loudness(), count: files.count)
        var hasEnded = false
        while true {
            try Task.checkCancellation()
            let more = hasEnded ? [[], []] : try source.next(step)
            read += more[0].count
            for at in more[0].indices { song.add(more[0][at], more[1][at]) }
            hasEnded = more[0].count < step
            for channel in 0..<2 { sound[channel] += more[channel] + silence.dropFirst(more[channel].count) }
            try autoreleasepool {
                let seen = spectrum.forward(sound)
                let shape = [1, NSNumber(value: Spectrum.frames), NSNumber(value: Spectrum.width)]
                let input = try MLMultiArray(shape: shape, dataType: .float16)
                input.withUnsafeMutableBufferPointer(ofType: Float16.self) { out, strides in
                    for frame in 0..<Spectrum.frames {
                        for place in 0..<Spectrum.width {
                            out[frame * strides[1] + place] = Float16(seen[frame * Spectrum.width + place])
                        }
                    }
                }
                // its answer is just what the stems' models ask for
                let features = try trunk.prediction(from: MLDictionaryFeatureProvider(dictionary: ["spectrum": input]))
                var left = stems.last == .other ? Spectrum.everything : []
                for place in stems.indices {
                    let mask: [Float16]
                    if place < heads.count {
                        let answer = try heads[place].model.prediction(from: features)
                        guard let array = answer.featureValue(for: "mask")?.multiArrayValue else {
                            throw SplitError.missingModel(heads[place].stem.rawValue)
                        }
                        mask = Self.numbers(in: array)
                        if !left.isEmpty, taken[place] { for at in left.indices { left[at] -= mask[at] } }
                    } else {
                        mask = left
                    }
                    let stem = spectrum.backward(seen, mask: mask)
                    if !isFirst {
                        let count = min(step, read - done)
                        try write(count, to: files[place], &loudness[place]) { channel, at in
                            tails[place][channel][at] * (1 - fade[at]) + stem[channel][at] * fade[at]
                        }
                    }
                    tails[place] = stem.map { Array($0[step..<piece]) }
                }
            }
            if !isFirst { done += min(step, read - done) }
            isFirst = false
            for channel in 0..<2 { sound[channel].removeFirst(step) }
            progress(min(1, Double(done) / Double(max(1, source.length))))
            if hasEnded, done >= read { break }
        }
        progress(1)
        return loudness.map { $0.decibels(against: song) }
    }

    /// A row at a time, as rows can have gaps between them. `MLShapedArray`
    /// takes them out one number at a time, which takes longer than the model.
    private static func numbers(in mask: MLMultiArray) -> [Float16] {
        let (frames, width) = (Spectrum.frames, Spectrum.width)
        let row = mask.strides[1].intValue
        return [Float16](unsafeUninitializedCapacity: frames * width) { out, count in
            mask.withUnsafeBufferPointer(ofType: Float16.self) { from in
                for frame in 0..<frames {
                    (out.baseAddress! + frame * width).initialize(
                        from: from.baseAddress! + frame * row, count: width)
                }
            }
            count = frames * width
        }
    }

    private func write(
        _ count: Int, to file: AVAudioFile, _ loudness: inout Loudness, _ value: (_ channel: Int, _ at: Int) -> Float
    ) throws {
        guard count > 0,
            let buffer = AVAudioPCMBuffer(pcmFormat: file.processingFormat, frameCapacity: AVAudioFrameCount(count)),
            let channels = buffer.floatChannelData
        else { return }
        buffer.frameLength = AVAudioFrameCount(count)
        for channel in 0..<2 { for at in 0..<count { channels[channel][at] = value(channel, at) } }
        for at in 0..<count { loudness.add(channels[0][at], channels[1][at]) }
        try file.write(from: buffer)
    }
}
