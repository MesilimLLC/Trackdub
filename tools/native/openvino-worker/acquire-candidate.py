"""Download or verify one complete, immutable OpenVINO candidate on a developer host."""
import argparse
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import tempfile

def file_sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()

def verify_file(path, entry):
    return path.is_file() and path.stat().st_size == entry["bytes"] and file_sha(path) == entry["sha256"]

def needs_upstream_hash(entry):
    suffix = PurePosixPath(entry["path"]).suffix.lower()
    return suffix in {".bin", ".gguf", ".onnx", ".safetensors", ".pt", ".pth"} or entry["bytes"] >= 10 * 1024 * 1024

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--inventory", type=Path, default=Path(__file__).with_name("model-candidates.json"))
    p.add_argument("--model", required=True)
    p.add_argument("--destination", type=Path, required=True)
    p.add_argument("--verify-only", action="store_true")
    args = p.parse_args()
    data = json.loads(args.inventory.read_text(encoding="utf-8-sig"))
    models = [m for m in data["models"] if m["modelId"] == args.model]
    if len(models) != 1:
        p.error("Unknown or ambiguous model ID")
    model = models[0]
    if model["artifactStatus"] != "RoundTripVerified" or not re.fullmatch(r"[0-9a-f]{40}", model["revision"]):
        p.error("Candidate has no complete upstream-verified file set")
    files = model["verifiedFiles"]
    if len(files) != len(model["requiredFiles"]) or {x["path"] for x in files} != set(model["requiredFiles"]):
        p.error("Incomplete or ambiguous file set")
    if any(needs_upstream_hash(f) and f.get("upstreamSha256") != f["sha256"] for f in files):
        p.error("Candidate has an LFS or large file without a matching upstream SHA-256")
    root = args.destination.resolve()
    invalid = []
    for f in files:
        rel = PurePosixPath(f["path"])
        if rel.is_absolute() or ".." in rel.parts or "\\" in f["path"] or not re.fullmatch(r"[0-9a-f]{64}", f["sha256"]):
            p.error("Unsafe or unpinned artifact")
        target = root.joinpath(*rel.parts)
        if not target.resolve().is_relative_to(root):
            p.error("Artifact escapes destination")
        if verify_file(target, f):
            continue
        if args.verify_only:
            invalid.append(str(rel))
            continue
        target.unlink(missing_ok=True)
        root.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix=".openvino-candidate-", dir=root) as temporary_dir:
            staged_root = Path(temporary_dir)
            staged_target = staged_root.joinpath(*rel.parts)
            try:
                from huggingface_hub import hf_hub_download
                hf_hub_download(repo_id=model["modelId"], filename=f["path"],
                                revision=model["revision"], local_dir=str(staged_root), token=False,
                                force_download=True)
            except Exception as error:
                raise SystemExit(f"Artifact download failed for {rel}: {error}") from None
            if not verify_file(staged_target, f):
                raise SystemExit(f"Artifact verification failed; staged download discarded: {rel}")
            target.parent.mkdir(parents=True, exist_ok=True)
            try:
                os.replace(staged_target, target)
            except OSError as error:
                raise SystemExit(f"Could not install verified artifact {rel}: {error}") from None
    if invalid:
        raise SystemExit("Missing or mismatched artifacts: " + ", ".join(invalid))
    print(f"Verified {len(files)} files for {model['modelId']} at {model['revision']}")


if __name__ == "__main__":
    main()
