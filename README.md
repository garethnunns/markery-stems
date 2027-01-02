# markery-stems

Splits a song into stems on a Mac, with Core ML: drums, kick, snare, hats, toms, percussion, bass, guitar, piano, keys, synth and vocals (all, lead and backing). `other` is what's left of the song without the ones you ask for, so they add up to it. Nothing is uploaded.

It converts [MVSEP's 53-stem BS Roformer](https://github.com/ZFTurbo/Music-Source-Separation-Training/releases/tag/v1.0.21) to Core ML. It's for [Markery](https://markery.app), and works without it.

```swift
let splitter = try await Splitter(models: folder, stems: [.kick, .bass, .vocals])
for made in try await splitter.split(song, into: out) where !made.isEmpty { print(made.stem, made.file) }
```

A stem the song hasn't got is still written, but says it's empty. There's a command line tool too: `swift run -c release split-stems song.wav out`.

## Installing

Add it to your `Package.swift`, or in Xcode with File > Add Package Dependencies:

```swift
.package(url: "https://github.com/garethnunns/markery-stems.git", from: "0.1.0")
```

Then add it to your target's dependencies:

```swift
.product(name: "MarkeryStems", package: "markery-stems")
```

Your package or app needs to be for macOS 15 or later.

That doesn't include the models. Download `models.zip` from [the releases](https://github.com/garethnunns/markery-stems/releases), unzip it, and give `Splitter` the folder they're in.

## Speed

On an M1 Max with 32 GB, using the GPU:

| Task | Speed |
| --- | --- |
| 10 seconds of song | 0.65 s, and about 0.02 s for each stem |
| A minute of song into 14 stems, pieces overlapping by half | 17 s |

The first piece takes a few seconds longer. It uses about 1 GB of memory, and the models take 26 MB on disk, with 12 MB more for each stem.

The models' weights are 8-bit. On a minute of one song that puts each stem 33 to 43 dB above the difference from 16-bit ones, which are within -58 dB of the original model for the four measured. `--full` makes 16-bit ones, at twice the size.

## The models

They're too big for the repository, so they're with [the releases](https://github.com/garethnunns/markery-stems/releases), ready to use. They need macOS 15 or later on Apple silicon.

To make them yourself, with Python 3.12:

```
python3.12 -m venv .venv
.venv/bin/pip install -r convert/requirements.txt
.venv/bin/python convert/convert.py <checkpoint.ckpt> <config.yaml> models
```

The checkpoint (1.4 GB) and its config are in MVSEP's release, linked at the top. `--stems kick snare` makes only those.

## Using them

- `Trunk.mlpackage` takes `spectrum` and gives `features`. Each stem's model takes `features` and gives `mask`, so only the stems you want are loaded and run.
- The spectrum is 10 seconds of stereo at 44.1 kHz: 862 frames of 2,048 samples, 512 apart, with a Hann window. Each frame has 4,100 numbers: for each of 1,025 frequencies, left then right, each real then imaginary.
- A mask is the same shape. Multiply it by the spectrum as complex numbers, and transform back.

`spectrum` and `audio` in [convert/model.py](convert/model.py) do both ends in Python.

## Licences

The code here is [MIT](LICENSE), and follows [lucidrains' BS-RoFormer](https://github.com/lucidrains/BS-RoFormer), also MIT.

The model is MVSEP's, by Roman Solovyev. He has said it's [MIT](LICENSE-model), "as is", and that he doesn't hold the copyright of all the music it was trained on: [what he said](https://github.com/ZFTurbo/Music-Source-Separation-Training/issues/245).
