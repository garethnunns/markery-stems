import AVFoundation
import Testing

@testable import MarkeryStems

private func folder() throws -> URL {
    let url = FileManager.default.temporaryDirectory.appending(path: "stems-\(UUID().uuidString)")
    try FileManager.default.createDirectory(at: url, withIntermediateDirectories: true)
    return url
}

/// A low note on the left and a higher one on the right.
private func write(_ seconds: Double, rate: Double, to url: URL) throws {
    let format = AVAudioFormat(standardFormatWithSampleRate: rate, channels: 2)!
    let count = Int(seconds * rate)
    let buffer = AVAudioPCMBuffer(pcmFormat: format, frameCapacity: AVAudioFrameCount(count))!
    buffer.frameLength = AVAudioFrameCount(count)
    for (channel, note) in [110.0, 660.0].enumerated() {
        for at in 0..<count {
            buffer.floatChannelData![channel][at] = Float(0.4 * sin(2 * .pi * note * Double(at) / rate))
        }
    }
    try AVAudioFile(forWriting: url, settings: format.settings).write(from: buffer)
}

@Test func aSpectrumComesBackAsTheSameSound() {
    let sound = (0..<2).map { channel in
        (0..<Spectrum.samples).map { Float(sin(Double($0) * (channel == 0 ? 0.05 : 0.31)) * 0.5) }
    }
    let spectrum = Spectrum()
    let seen = spectrum.forward(sound)
    #expect(seen.count == Spectrum.frames * Spectrum.width)
    // a mask of ones leaves it as it was
    let back = spectrum.backward(seen, mask: Spectrum.everything)
    for channel in 0..<2 {
        // the very ends lose what they had at 0 Hz
        let worst = zip(sound[channel], back[channel]).dropFirst(2_000).dropLast(2_000).map { abs($0 - $1) }.max()!
        #expect(worst < 0.001)
    }
    let none = spectrum.backward(seen, mask: [Float16](repeating: 0, count: seen.count))
    #expect(none.allSatisfy { $0.allSatisfy { $0 == 0 } })
}

@Test func songsAreReadAtOneRate() async throws {
    let folder = try folder()
    defer { try? FileManager.default.removeItem(at: folder) }
    let url = folder.appending(path: "song.wav")
    try write(1, rate: 48_000, to: url)
    let song = try await Song(url)
    #expect(song.length == 44_100)
    let first = try song.next(40_000)
    let rest = try song.next(40_000)
    #expect(first.map(\.count) == [40_000, 40_000])
    #expect(first[0].count + rest[0].count == 44_100)
    // In the right place to a sample, and each on its own side.
    let expected = { (note: Double, at: Int) in Float(0.4 * sin(2 * .pi * note * Double(at) / 44_100)) }
    #expect((1_000..<30_000).allSatisfy { abs(first[0][$0] - expected(110, $0)) < 0.01 })
    #expect((1_000..<30_000).allSatisfy { abs(first[1][$0] - expected(660, $0)) < 0.04 })
}

@Test func aModelThatIsNotThereIsSaid() async throws {
    let folder = try folder()
    defer { try? FileManager.default.removeItem(at: folder) }
    await #expect(throws: SplitError.self) { try await Splitter(models: folder, stems: [.kick]) }
}

private let models = URL(filePath: #filePath).deletingLastPathComponent().appending(path: "../../models")

/// Only where the models have been made.
@Test(.enabled(if: FileManager.default.fileExists(atPath: models.appending(path: "bass.mlpackage").path)))
func aSongIsSplit() async throws {
    let folder = try folder()
    defer { try? FileManager.default.removeItem(at: folder) }
    let url = folder.appending(path: "song.wav")
    try write(12.5, rate: 44_100, to: url)
    let splitter = try await Splitter(models: models, stems: [.bass, .vocals])
    let stems = try await splitter.split(url, into: folder.appending(path: "out"))
    #expect(stems.map(\.stem) == [.bass, .vocals] && stems[0].loudest > stems[1].loudest)
    for made in stems { #expect(try AVAudioFile(forReading: made.file).length == 551_250) }

    // what's left makes up the rest, and a part of another isn't taken twice
    let all = try await Splitter(models: models, stems: [.other, .drums, .kick, .bass])
        .split(url, into: folder.appending(path: "all"))
    #expect(all.map(\.stem) == [.drums, .kick, .bass, .other])
    func sound(_ url: URL) throws -> [Float] {
        let file = try AVAudioFile(forReading: url)
        let buffer = AVAudioPCMBuffer(pcmFormat: file.processingFormat, frameCapacity: AVAudioFrameCount(file.length))!
        try file.read(into: buffer)
        return Array(UnsafeBufferPointer(start: buffer.floatChannelData![0], count: Int(buffer.frameLength)))
    }
    let song = try sound(url)
    let parts = try all.filter { $0.stem != .kick }.map { try sound($0.file) }
    let worst = (2_000..<540_000).map { at in abs(song[at] - parts.reduce(0) { $0 + $1[at] }) }.max()!
    #expect(worst < 0.01)

    // stopped part way, it leaves nothing behind
    let stopped = folder.appending(path: "stopped")
    let task = Task { try await splitter.split(url, into: stopped) }
    task.cancel()
    await #expect(throws: CancellationError.self) { try await task.value }
    #expect(try FileManager.default.contentsOfDirectory(atPath: stopped.path).isEmpty)
}
