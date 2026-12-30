import AVFoundation

/// A song's sound a bit at a time, as stereo at 44.1 kHz whatever it is.
final class Song {
    private let reader: AVAssetReader
    private let output: AVAssetReaderTrackOutput
    private var waiting: [Float] = []
    private var given = 0
    /// In samples, going by what the file says.
    let length: Int

    init(_ url: URL) async throws {
        let asset = AVURLAsset(url: url, options: [AVURLAssetPreferPreciseDurationAndTimingKey: true])
        guard let track = try await asset.loadTracks(withMediaType: .audio).first else { throw SplitError.noSound }
        length = Int((try await track.load(.timeRange).duration.seconds * 44_100).rounded())
        reader = try AVAssetReader(asset: asset)
        output = AVAssetReaderTrackOutput(
            track: track,
            outputSettings: [
                AVFormatIDKey: kAudioFormatLinearPCM, AVSampleRateKey: 44_100, AVNumberOfChannelsKey: 2,
                AVLinearPCMBitDepthKey: 32, AVLinearPCMIsFloatKey: true, AVLinearPCMIsNonInterleaved: false,
                AVLinearPCMIsBigEndianKey: false,
            ])
        output.alwaysCopiesSampleData = false
        reader.add(output)
        guard reader.startReading() else { throw reader.error ?? SplitError.noSound }
    }

    /// Up to `count` more samples of each channel. Fewer means that's the end.
    func next(_ count: Int) throws -> [[Float]] {
        while waiting.count < count * 2, let buffer = output.copyNextSampleBuffer() {
            guard let block = CMSampleBufferGetDataBuffer(buffer) else { continue }
            let size = CMBlockBufferGetDataLength(block)
            let old = waiting.count
            waiting.append(contentsOf: repeatElement(0, count: size / 4))
            let status = waiting.withUnsafeMutableBytes {
                CMBlockBufferCopyDataBytes(
                    block, atOffset: 0, dataLength: size, destination: $0.baseAddress! + old * 4)
            }
            guard status == noErr else { throw SplitError.unreadable }
        }
        if reader.status == .failed { throw reader.error ?? SplitError.unreadable }
        // Changing the rate can lose a few samples at the end.
        let lost = length - given - waiting.count / 2
        if waiting.count < count * 2, lost > 0, lost < 4_410 {
            waiting.append(contentsOf: repeatElement(0, count: lost * 2))
        }
        let got = min(count, waiting.count / 2)
        given += got
        let channels = (0..<2).map { channel in (0..<got).map { waiting[$0 * 2 + channel] } }
        waiting.removeFirst(got * 2)
        return channels
    }
}
