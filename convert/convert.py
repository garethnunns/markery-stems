"""Makes the Core ML models: one trunk, and a head for each stem.

    python convert/convert.py <checkpoint.ckpt> <config.yaml> models

The checkpoint and its config are MVSEP's 53-stem BS Roformer: see the README.
"""

import argparse
import hashlib
from pathlib import Path

import coremltools as ct
import coremltools.optimize.coreml as smaller
import numpy as np
import torch
import yaml

import model

SHA256 = "c62820893bbf86d4e734f966bd142d9157cfc8bb8e79e9d8f9ea553f3ff3519f"
STEMS = ["drums", "kick", "snare", "hh", "toms", "percussion", "bass", "guitar", "piano", "keys", "synth",
         "lead-vocal", "back-vocal", "vocal"]
# Ten seconds, which is what it was trained on.
FRAMES = 10 * model.RATE // model.HOP + 1


def names(config):
    class Loader(yaml.SafeLoader):
        pass

    Loader.add_constructor("tag:yaml.org,2002:python/tuple", lambda loader, node: loader.construct_sequence(node))
    return yaml.load(Path(config).read_text(), Loader)["training"]["instruments"]


def convert(net, example, input_name, output_name, path, is_full):
    with torch.inference_mode():
        traced = torch.jit.trace(net, example)
    made = ct.convert(
        traced, inputs=[ct.TensorType(input_name, example.shape, dtype=np.float16)],
        outputs=[ct.TensorType(output_name, dtype=np.float16)], compute_precision=ct.precision.FLOAT16,
        minimum_deployment_target=ct.target.macOS15, compute_units=ct.ComputeUnit.CPU_AND_GPU,
        skip_model_load=True)
    if not is_full:
        made = smaller.linear_quantize_weights(
            made, smaller.OptimizationConfig(
                global_config=smaller.OpLinearQuantizerConfig(
                    mode="linear_symmetric", dtype="int8", granularity="per_channel", weight_threshold=2048)))
    made.author = "Roman Solovyev (MVSEP), converted to Core ML for Markery"
    made.license = "MIT"
    made.save(str(path))
    print(path, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("config", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--stems", nargs="*", default=STEMS)
    parser.add_argument("--full", action="store_true", help="16-bit weights rather than 8, so twice the size")
    options = parser.parse_args()
    with open(options.checkpoint, "rb") as file:
        if hashlib.file_digest(file, "sha256").hexdigest() != SHA256:
            raise SystemExit("That isn't the checkpoint this was written for, or it's incomplete.")
    order = names(options.config)
    state = torch.load(options.checkpoint, map_location="cpu", weights_only=True, mmap=True)
    state = state.get("state_dict", state)
    state = {
        name: value.float() for name, value in state.items()
        if not name.startswith("mask_estimators.") or order[int(name.split(".")[1])] in options.stems
    }
    options.out.mkdir(parents=True, exist_ok=True)
    convert(
        model.load_trunk(state, FRAMES), torch.zeros(1, FRAMES, sum(model.WIDTHS)), "spectrum", "features",
        options.out / "Trunk.mlpackage", options.full)
    for stem in options.stems:
        convert(
            model.load_head(state, order.index(stem), FRAMES),
            torch.zeros(len(model.BANDS), FRAMES, model.DIM), "features", "mask", options.out / f"{stem}.mlpackage",
            options.full)


if __name__ == "__main__":
    main()
