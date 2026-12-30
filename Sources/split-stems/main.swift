import Foundation
import MarkeryStems

// split-stems <song> <folder> --models <folder> [--stems kick,snare]
var words = Array(CommandLine.arguments.dropFirst())
@MainActor func option(_ name: String) -> String? {
    guard let place = words.firstIndex(of: name), place + 1 < words.count else { return nil }
    defer { words.removeSubrange(place...(place + 1)) }
    return words[place + 1]
}
func stop(_ text: String) -> Never {
    FileHandle.standardError.write(Data((text + "\n").utf8))
    exit(1)
}

let models = option("--models") ?? "models"
let names = option("--stems")?.split(separator: ",").map(String.init)
let stems = names.map { $0.compactMap(Stem.init) } ?? Stem.allCases
let known = Stem.allCases.map(\.rawValue).joined(separator: ", ")
guard words.count == 2, stems.count == names?.count ?? stems.count else {
    stop("split-stems <song> <folder> [--models <folder>] [--stems kick,snare]\nStems: \(known)")
}
do {
    let clock = ContinuousClock()
    let start = clock.now
    let splitter = try await Splitter(models: URL(filePath: models), stems: stems)
    print("Loaded in \((clock.now - start).formatted(.units(allowed: [.seconds], fractionalPart: .show(length: 1))))")
    let began = clock.now
    let made = try await splitter.split(URL(filePath: words[0]), into: URL(filePath: words[1])) {
        print("\r\(Int($0 * 100))%", terminator: "")
        fflush(stdout)
    }
    print("\nSplit in \((clock.now - began).formatted(.units(allowed: [.seconds], fractionalPart: .show(length: 1))))")
    for one in made {
        print("\(one.stem.rawValue): \(Int(one.loudest.rounded())) dB\(one.isEmpty ? ", empty" : "")")
    }
} catch {
    stop("\(error)")
}
