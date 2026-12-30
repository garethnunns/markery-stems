/// What can be taken out of a song. Its raw value is its model's name.
public enum Stem: String, CaseIterable, Sendable {
    case drums, kick, snare
    case hats = "hh"
    case toms, percussion, bass, guitar, piano, keys, synth
    case vocals = "vocal"
    case leadVocal = "lead-vocal"
    case backingVocal = "back-vocal"
}
