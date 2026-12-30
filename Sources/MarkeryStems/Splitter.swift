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

/// Splits songs into stems, one song at a time. Nothing leaves the Mac.
public actor Splitter {
    private let spectrum = Spectrum()
    private let trunk: MLModel
    private let heads: [(stem: Stem, model: MLModel)]

    /// `models` is the folder with `Trunk` and a model for each stem, as
    /// `.mlmodelc`, or as `.mlpackage`, which takes longer.
    public init(models: URL, stems: [Stem]) async throws {
        trunk = try await Self.load("Trunk", from: models)
        var heads: [(Stem, MLModel)] = []
        for stem in stems { heads.append((stem, try await Self.load(stem.rawValue, from: models))) }
        self.heads = heads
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
    /// after the stem's model, and answers where they are. `progress` goes from
    /// 0 to 1. If it's cancelled or fails, what it had written is removed.
    public func split(
        _ song: URL, into folder: URL, progress: @Sendable (Double) -> Void = { _ in }
    ) async throws -> [Stem: URL] {
        let source = try await Song(song)
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
        let places = Dictionary(
            uniqueKeysWithValues: heads.map { ($0.stem, folder.appending(path: "\($0.stem.rawValue).wav")) })
        var written: [URL] = []
        do {
            var files: [AVAudioFile] = []
            for (stem, _) in heads {
                let place = places[stem]!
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
            try run(source, into: files, progress)
        } catch {
            for place in written { try? FileManager.default.removeItem(at: place) }
            throw error
        }
        return places
    }

    /// Pieces overlap by half, fading from one to the next, as the model does
    /// worse at the ends of what it's given.
    private func run(_ source: Song, into files: [AVAudioFile], _ progress: (Double) -> Void) throws {
        let (piece, step) = (Spectrum.samples, Spectrum.samples / 2)
        let fade = (0..<step).map { Float(0.5 - 0.5 * cos(Double.pi * Double($0) / Double(step))) }
        let silence = [Float](repeating: 0, count: step)
        var sound = [silence, silence]
        // The second half of the last piece, for each stem.
        var tails = [[[Float]]](repeating: [silence, silence], count: files.count)
        var (read, done) = (0, 0)
        var isFirst = true
        var hasEnded = false
        while true {
            try Task.checkCancellation()
            let more = hasEnded ? [[], []] : try source.next(step)
            read += more[0].count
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
                for place in heads.indices {
                    let answer = try heads[place].model.prediction(from: features)
                    guard let array = answer.featureValue(for: "mask")?.multiArrayValue else {
                        throw SplitError.missingModel(heads[place].stem.rawValue)
                    }
                    let stem = spectrum.backward(seen, mask: MLShapedArray<Float16>(array).scalars)
                    if !isFirst {
                        let count = min(step, read - done)
                        try write(count, to: files[place]) { channel, at in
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
    }

    private func write(_ count: Int, to file: AVAudioFile, _ value: (_ channel: Int, _ at: Int) -> Float) throws {
        guard count > 0,
            let buffer = AVAudioPCMBuffer(pcmFormat: file.processingFormat, frameCapacity: AVAudioFrameCount(count)),
            let channels = buffer.floatChannelData
        else { return }
        buffer.frameLength = AVAudioFrameCount(count)
        for channel in 0..<2 { for at in 0..<count { channels[channel][at] = value(channel, at) } }
        try file.write(from: buffer)
    }
}
