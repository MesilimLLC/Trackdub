import argparse
import json
from pathlib import Path, PurePosixPath
import re

def refresh(inventory, state, require_upstream_hash=False):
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
        if require_upstream_hash and not file.get("expectedSha"):
            raise ValueError(f"Missing upstream hash: {key}")
        if file.get("expectedSha") and file["expectedSha"].lower() != file["sha256"]:
            raise ValueError(f"Upstream SHA mismatch: {key}")
        verified[key] = {"path": file["path"], "bytes": file["size"], "sha256": file["sha256"]}
    for model in inventory["models"]:
        required = model["requiredFiles"]
        if len(set(required)) != len(required):
            raise ValueError("Duplicate candidate path")
        keys = [(model["modelId"], model["revision"], p) for p in required]
        if not any(k in verified for k in keys):
            continue
        files = [verified[k] for k in keys if k in verified]
        if len(files) != len(required) and model.get("artifactStatus") == "RoundTripVerified":
            continue
        model["verifiedFiles"] = files
        model["artifactStatus"] = "RoundTripVerified" if len(files) == len(required) else "Pending"
        model["shippingStatus"] = "CandidateOnly"
        if model["artifactStatus"] == "RoundTripVerified" and sum(x["bytes"] for x in files) != model["totalBytes"]:
            raise ValueError(f"File size total disagrees: {model['modelId']}")
    return inventory


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--inventory", type=Path, required=True)
    p.add_argument("--transfer-status", type=Path, required=True)
    p.add_argument("--require-upstream-hash", action="store_true",
                   help="fail if any verified file lacks an expectedSha upstream hash")
    args = p.parse_args()
    read = lambda f: json.loads(f.read_text(encoding="utf-8-sig"))
    inventory = refresh(read(args.inventory), read(args.transfer_status), args.require_upstream_hash)
    args.inventory.write_text(json.dumps(inventory, indent=2, ensure_ascii=False)+"\n", encoding="utf-8")
    for m in inventory["models"]:
        print(m["modelId"], m["artifactStatus"], len(m["verifiedFiles"]), len(m["requiredFiles"]))
