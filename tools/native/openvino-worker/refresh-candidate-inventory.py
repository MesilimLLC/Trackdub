import argparse
import json
import os
from pathlib import Path, PurePosixPath
import re
import tempfile

def needs_upstream_hash(path, size):
    suffix = PurePosixPath(path).suffix.lower()
    return suffix in {".bin", ".gguf", ".onnx", ".safetensors", ".pt", ".pth"} or size >= 10 * 1024 * 1024

def refresh(inventory, state):
    """Join the candidate lock against verified transfer records by model, revision and exact path."""
    verified = {}
    for file in state["verified"]:
        if file["verified"] is not True:
            continue
        key = file["repo"], file["revision"], file["path"]
        if key in verified:
            raise ValueError(f"Duplicate verified file: {key}")
        path = PurePosixPath(file["path"])
        if path.is_absolute() or ".." in path.parts or "\\" in file["path"]:
            raise ValueError(f"Unsafe path: {file['path']}")
        if not re.fullmatch(r"[0-9a-f]{64}", file["sha256"]) or not isinstance(file["size"], int) or file["size"] < 0:
            raise ValueError(f"Invalid file identity: {key}")
        expected_sha = file.get("expectedSha")
        if expected_sha is not None and (not isinstance(expected_sha, str) or not re.fullmatch(r"[0-9a-fA-F]{64}", expected_sha)):
            raise ValueError(f"Invalid upstream SHA: {key}")
        if needs_upstream_hash(file["path"], file["size"]) and not expected_sha:
            raise ValueError(f"Missing upstream hash: {key}")
        if expected_sha and expected_sha.lower() != file["sha256"]:
            raise ValueError(f"Upstream SHA mismatch: {key}")
        if expected_sha and needs_upstream_hash(file["path"], file["size"]):
            provenance = "upstream-lfs-sha256+private-round-trip"
        elif expected_sha:
            provenance = "upstream-sha256+private-round-trip"
        else:
            provenance = "transfer-status-only"
        verified[key] = {"path": file["path"], "bytes": file["size"], "sha256": file["sha256"],
                         "hashProvenance": provenance}
        if expected_sha:
            verified[key]["upstreamSha256"] = expected_sha.lower()
    for model in inventory["models"]:
        required = model["requiredFiles"]
        if len(set(required)) != len(required):
            raise ValueError("Duplicate candidate path")
        keys = [(model["modelId"], model["revision"], p) for p in required]
        if not any(k in verified for k in keys):
            continue
        merged = {file["path"]: file for file in model.get("verifiedFiles", []) if file["path"] in required}
        for key in keys:
            if key in verified:
                existing = merged.get(key[2])
                replacement = verified[key]
                if model.get("artifactStatus") == "RoundTripVerified" and existing and (
                    existing.get("sha256") != replacement["sha256"] or
                    existing.get("bytes") != replacement["bytes"]
                ):
                    raise ValueError(f"Pinned file changed: {key}")
                merged[key[2]] = verified[key]
        files = [merged[path] for path in required if path in merged]
        model["verifiedFiles"] = files
        if len(files) != len(required):
            model["artifactStatus"] = "Pending"
            continue
        upstream_verified = all(
            not needs_upstream_hash(file["path"], file["bytes"]) or file.get("upstreamSha256") == file["sha256"]
            for file in files
        )
        model["artifactStatus"] = "RoundTripVerified" if upstream_verified else "RoundTripOnly"
        model["shippingStatus"] = "CandidateOnly"
        if sum(x["bytes"] for x in files) != model["totalBytes"]:
            raise ValueError(f"File size total disagrees: {model['modelId']}")
    return inventory

def write_inventory_atomic(path, inventory):
    temporary_path = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=path.parent,
            prefix=f".{path.name}.", suffix=".tmp", delete=False
        ) as stream:
            temporary_path = Path(stream.name)
            stream.write(json.dumps(inventory, indent=2, ensure_ascii=False) + "\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary_path, path)
    except Exception:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)
        raise


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--inventory", type=Path, required=True)
    p.add_argument("--transfer-status", type=Path, required=True)
    args = p.parse_args()
    read = lambda f: json.loads(f.read_text(encoding="utf-8-sig"))
    inventory = refresh(read(args.inventory), read(args.transfer_status))
    write_inventory_atomic(args.inventory, inventory)
    for m in inventory["models"]:
        print(m["modelId"], m["artifactStatus"], len(m["verifiedFiles"]), len(m["requiredFiles"]))
