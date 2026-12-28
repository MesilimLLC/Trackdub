"""Download or verify one complete, immutable OpenVINO candidate on a developer host."""
import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
import re

def file_sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()

def verify_file(path, entry):
    return path.is_file() and path.stat().st_size == entry["bytes"] and file_sha(path) == entry["sha256"]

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
        p.error("Candidate has no complete pinned file set")
    files = model["verifiedFiles"]
    if len(files) != len(model["requiredFiles"]) or {x["path"] for x in files} != set(model["requiredFiles"]):
        p.error("Incomplete or ambiguous file set")
    root = args.destination.resolve()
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
            raise SystemExit(f"Missing or mismatched artifact: {rel}")
        from huggingface_hub import hf_hub_download
        hf_hub_download(repo_id=model["modelId"], filename=f["path"],
                        revision=model["revision"], local_dir=str(root), token=False,
                        force_download=True)
        if not verify_file(target, f):
            target.unlink(missing_ok=True)
            raise SystemExit(f"Artifact verification failed, removed: {rel}")
    print(f"Verified {len(files)} files for {model['modelId']} at {model['revision']}")


if __name__ == "__main__":
    main()
