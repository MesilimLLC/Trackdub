"""Create the qualified CPU pre-encoder and RTX tail for the bundled Sortformer v2.1."""

import argparse
import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory

import onnx
from onnx.utils import Extractor


SOURCE_SHA256 = "82b9c735e1cfc6b36b4ff8a994d9a0573e922d0e80a58a8553b2c58f7aff0c00"
BOUNDARY = ["chunk_pre_encode_embs", "chunk_pre_encode_lengths"]
GRAPHS = (
    ("pre.onnx", ["chunk", "chunk_lengths"], BOUNDARY,
     "3ec27796480ef7526fa1fe81195eeac147abdf21d6ad874f38e3527cb7b4ca7f"),
    ("tail.onnx", BOUNDARY + ["spkcache", "spkcache_lengths", "fifo", "fifo_lengths"],
     ["spkcache_fifo_chunk_preds"],
     "f988ccfeaf36b1da0b6bb1789e6366cb2ee62a665952528675a119b9076bcaa8"),
)


def sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="The bundled Sortformer onnx/model.onnx")
    args = parser.parse_args()
    if onnx.__version__ != "1.20.1":
        parser.error("This export requires onnx==1.20.1")
    if sha256(args.source) != SOURCE_SHA256:
        parser.error("The source graph must match the bundled Sortformer v2.1 SHA-256")

    destination = args.source.parent / "sortformer-rtx-split"
    destination.mkdir(exist_ok=True)
    extractor = Extractor(onnx.load(args.source))
    with TemporaryDirectory(dir=destination) as staging:
        for name, inputs, outputs, expected_hash in GRAPHS:
            graph = extractor.extract_model(inputs, outputs)
            onnx.checker.check_model(graph)
            path = Path(staging) / name
            onnx.save_model(graph, path)
            if sha256(path) != expected_hash:
                raise RuntimeError(f"{name} does not match the qualified export hash")
        for name, _, _, _ in GRAPHS:
            (Path(staging) / name).replace(destination / name)
    print(destination)


if __name__ == "__main__":
    main()
