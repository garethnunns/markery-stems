/// What can be taken out of a song. Its raw value is its model's name, but for
/// `other`, which hasn't one.
public enum Stem: String, CaseIterable, Sendable {
    case drums, kick, snare
    case hats = "hh"
    case toms, percussion, bass, guitar, piano, keys, synth
    case vocals = "vocal"
    case leadVocal = "lead-vocal"
    case backingVocal = "back-vocal"
    /// What's left of the song without the rest that are asked for, so together
    /// they add up to it.
    case other

    /// The one it's also in, if that's asked for too.
    var whole: Stem? {
        switch self {
        case .kick, .snare, .hats, .toms, .percussion: .drums
        case .piano: .keys
        case .leadVocal, .backingVocal: .vocals
        default: nil
        }
    }
}
