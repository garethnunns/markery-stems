# markery-stems

Splits a song into stems on a Mac, with Core ML: drums, kick, snare, hats, toms, percussion, bass, guitar, piano, keys, synth and vocals (all, lead and backing). Nothing is uploaded.

It converts [MVSEP's 53-stem BS Roformer](https://github.com/ZFTurbo/Music-Source-Separation-Training/releases/tag/v1.0.21) to Core ML. It's for [Markery](https://markery.app), and works without it.

So far there's only the conversion. A Swift package to run the models comes next.

## Speed

On an M1 Max with 32 GB, using the GPU:

| | |
| --- | --- |
| 10 seconds of song | 0.65 s, and about 0.02 s for each stem |
| A minute of song into 14 stems, pieces overlapping by half | 13 s |
| Memory | about 1 GB |
| Size | 51 MB, and 24 MB for each stem |

The first piece takes a few seconds longer. The sound is within -58 dB of the original model's, for the four stems measured.

## Making the models

This needs Python 3.12, and macOS 15 or later to run what it makes.

```
python3.12 -m venv .venv
.venv/bin/pip install -r convert/requirements.txt
.venv/bin/python convert/convert.py <checkpoint.ckpt> <config.yaml> models
```

The checkpoint (1.4 GB) and its config are in the release linked above. `--stems kick snare` makes only those.

## Using them

- `Trunk.mlpackage` takes `spectrum` and gives `features`. Each stem's model takes `features` and gives `mask`, so only the stems you want are loaded and run.
- The spectrum is 10 seconds of stereo at 44.1 kHz: 862 frames of 2,048 samples, 512 apart, with a Hann window. Each frame has 4,100 numbers: for each of 1,025 frequencies, left then right, each real then imaginary.
- A mask is the same shape. Multiply it by the spectrum as complex numbers, and transform back.

`spectrum` and `audio` in [convert/model.py](convert/model.py) do both ends in Python.

## Licences

The code here is [MIT](LICENSE), and follows [lucidrains' BS-RoFormer](https://github.com/lucidrains/BS-RoFormer), also MIT.

The model is MVSEP's, by Roman Solovyev. He has said it's [MIT](LICENSE-model), "as is", and that he doesn't hold the copyright of all the music it was trained on: [what he said](https://github.com/ZFTurbo/Music-Source-Separation-Training/issues/245).
