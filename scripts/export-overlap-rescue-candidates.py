"""Export vetted overlap rescue checkpoints with explicit fixed tensor contracts.

Developer-only; no network fetch, no manifest or distribution changes.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path
import sys

import numpy as np
import torch


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


class Libri3Graph(torch.nn.Module):
    def __init__(self, components):
        super().__init__()
        self.encoder = components["encoder"]
        self.masknet = components["masknet"]
        self.decoder = components["decoder"]

    def forward(self, mixture):
        coded = self.encoder(mixture)
        masks = self.masknet(coded)
        count = mixture.shape[-1]
        outputs = []
        for index in range(3):
            samples = self.decoder(coded * masks[index]).reshape(-1)
            outputs.append(torch.nn.functional.pad(samples, (0, count - samples.shape[-1]))[:count])
        return tuple(outputs)


def load_libri3(weights):
    from hyperpyyaml import load_hyperpyyaml
    config = weights / "hyperparams.yaml"
    with config.open() as source:
        components = load_hyperpyyaml(source)["modules"]
    files = [config]
    for name, module in components.items():
        path = weights / f"{name}.ckpt"
        module.load_state_dict(torch.load(path, map_location="cpu", weights_only=True), strict=True)
        module.eval()
        files.append(path)
    return Libri3Graph(components), files, ["mix"], ["source_0", "source_1", "source_2"], (32000,)


def load_mossformer(weights, source):
    from types import SimpleNamespace
    import yaml
    sys.path.insert(0, str(source / "clearvoice"))
    from clearvoice.models.av_mossformer2_tse import av_mossformer2 as module
    from clearvoice.models.av_mossformer2_tse.av_mossformer2 import AV_MossFormer2_TSE_16K
    # Upstream overlap_and_add forces its index tensor onto CUDA even for CPU input,
    # and duplicate-index index_add is not safely represented by all ONNX exporters.
    # This graph uses frame_length == 2 * frame_step: add adjacent half-frames
    # explicitly. The checkpoint and all learned computations are unchanged.
    def portable_overlap_and_add(signal, frame_step):
        if signal.shape[-1] != 2 * frame_step:
            raise ValueError("Unexpected MossFormer2 decoder overlap geometry")
        first = signal[..., :frame_step]
        second = signal[..., frame_step:]
        return torch.cat((first[..., :1, :], first[..., 1:, :] + second[..., :-1, :],
                          second[..., -1:, :]), dim=-2).flatten(-2)

    module.overlap_and_add = portable_overlap_and_add
    config = source / "clearvoice" / "clearvoice" / "config" / "inference" / "AV_MossFormer2_TSE_16K.yaml"
    raw = yaml.safe_load(config.read_text(encoding="utf-8"))
    settings = SimpleNamespace(**raw)
    settings.network_audio = SimpleNamespace(**raw["network_audio"])
    settings.network_reference = SimpleNamespace(**raw["network_reference"])
    path = weights / "last_best_checkpoint.pt"
    model = AV_MossFormer2_TSE_16K(settings).model
    state = torch.load(path, map_location="cpu", weights_only=True)
    state = state.get("model", state)
    model.load_state_dict({k.removeprefix("module."): v for k, v in state.items()}, strict=True)
    return model.eval(), [config, path], ["mix", "mouth"], ["target"], (48000, 75, 112, 112)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=["libri3", "mossformer"], required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--source", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.model == "mossformer" and args.source is None:
        parser.error("--source required for MossFormer2")
    torch.set_num_threads(4)
    torch.manual_seed(17)
    args.output.mkdir(parents=True, exist_ok=False)
    start = time.perf_counter()
    graph, sources, input_names, output_names, shapes = (
        load_libri3(args.weights) if args.model == "libri3" else load_mossformer(args.weights, args.source))
    graph.eval()
    mixture = torch.randn((1, shapes[0]), dtype=torch.float32) * .06
    inputs = (mixture,) if len(shapes) == 1 else (mixture, torch.randn((1, *shapes[1:]), dtype=torch.float32))
    with torch.inference_mode():
        outputs = graph(*inputs)
        if isinstance(outputs, torch.Tensor):
            outputs = (outputs,)
        reference = {key: tensor.detach().cpu().numpy() for key, tensor in zip(output_names, outputs, strict=True)}
    np.savez(args.output / "reference.npz", **dict(zip(input_names, (x.numpy() for x in inputs))), **reference)
    onnx_path = args.output / "model.onnx"
    with torch.no_grad():
        torch.onnx.export(graph, inputs, str(onnx_path), input_names=input_names,
                          output_names=output_names, opset_version=17, dynamo=False)
    import onnx
    onnx.checker.check_model(str(onnx_path))
    files = [file for file in args.output.iterdir() if file.name.startswith("model.onnx")]
    report = {"model": args.model, "torch": torch.__version__, "onnx": onnx.__version__,
              "elapsedSeconds": time.perf_counter() - start, "inputs": {
                  key: list(t.shape) for key, t in zip(input_names, inputs)},
              "outputs": {key: list(value.shape) for key, value in reference.items()},
              "inputArtifacts": {p.name: sha(p) for p in sources},
              "exportArtifacts": {p.name: sha(p) for p in files},
              "status": "GraphCheckedNotRuntimeQualified"}
    (args.output / "export-report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
