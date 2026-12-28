"""Score exact text-matched word boundaries against independently sourced references."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import statistics
import unicodedata


def normalize(text):
    return "".join(c for c in unicodedata.normalize("NFC", text).casefold()
                   if unicodedata.category(c)[0] in "LN" or unicodedata.category(c)[0] == "M")


def _number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def validate_inputs(reference, predicted):
    """Raise ValueError with a descriptive message for malformed reference or prediction shapes."""
    for key in ("fixtureSha256", "sampleRate", "durationSamples", "words"):
        if key not in reference:
            raise ValueError(f"Reference is missing required key: {key}")
    if not isinstance(reference["fixtureSha256"], str):
        raise ValueError("Reference fixtureSha256 must be a string")
    if not isinstance(reference["words"], list):
        raise ValueError("Reference words must be a list")
    if not isinstance(predicted, list):
        raise ValueError("Predicted words must be a list")
    for label, words, keys in (("Reference", reference["words"], ("startSample", "endSample")),
                               ("Predicted", predicted, ("startSeconds", "endSeconds"))):
        for index, w in enumerate(words):
            if not isinstance(w, dict):
                raise ValueError(f"{label} word {index} must be an object")
            if not isinstance(w.get("text"), str):
                raise ValueError(f"{label} word {index} requires string text")
            for key in keys:
                if key not in w:
                    raise ValueError(f"{label} word {index} is missing required key: {key}")
                if not _number(w[key]):
                    raise ValueError(f"{label} word {index} {key} must be numeric")


def score(reference, predicted, fixture_sha):
    if not isinstance(reference, dict):
        raise ValueError("Reference must be a JSON object")
    for key in ("referenceKind", "fixtureSha256", "sampleRate", "durationSamples", "words"):
        if key not in reference:
            raise ValueError(f"Reference missing required key {key!r}")
    if reference.get("referenceKind") not in ("controlled-synthetic-known-placement", "human-adjudicated"):
        raise ValueError("Independent controlled or adjudicated reference required")
    if reference["referenceKind"] == "human-adjudicated":
        # Format-only check: fields must be present and the checksum well-formed.
        # The hash is not verified against a reviewed TSV and the attestation is not
        # validated; the private corpus curator owns that gate.
        if reference.get("reviewStatus") != "gold" or not all(
            isinstance(reference.get(k), str) and reference[k].strip()
            for k in ("reviewerId", "annotationRevision", "attestation", "reviewedTsvSha256")
        ):
            raise ValueError("Human-adjudicated reference requires review provenance")
        digest = reference["reviewedTsvSha256"]
        if len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest.lower()):
            raise ValueError("Invalid reviewed TSV checksum")
    validate_inputs(reference, predicted)
    if reference["fixtureSha256"] != fixture_sha:
        raise ValueError("Fixture SHA mismatch")
    rate, duration = reference["sampleRate"], reference["durationSamples"]
    if not isinstance(rate, int) or rate <= 0 or not isinstance(duration, int) or duration <= 0:
        raise ValueError("Invalid timebase")
    gold = reference["words"]
    if not isinstance(gold, list) or not gold or max(len(gold), len(predicted)) > 2048:
        raise ValueError("Nonempty reference word array required; maximum 2048 words per scored excerpt")
    skipped = []
    def checked(words, is_gold):
        result = []
        previous = 0.0
        for w in words:
            if not isinstance(w, dict) or not isinstance(w.get("text"), str):
                raise ValueError("Word entries must be objects with string text")
            text = normalize(w["text"])
            if not text and not is_gold:
                # Standalone punctuation in a prediction is counted as unmatched
                # (it is never in the reference) instead of aborting scoring.
                skipped.append(w)
                continue
            if is_gold:
                a, b = w.get("startSample"), w.get("endSample")
                if not isinstance(a,int) or not isinstance(b,int): raise ValueError("Gold boundaries must be integer samples")
                a,b = a/rate,b/rate
            else:
                a, b = w.get("startSeconds"), w.get("endSeconds")
                if not isinstance(a,(int,float)) or not isinstance(b,(int,float)):
                    raise ValueError("Predicted boundaries must be numbers")
            if not text or not (math.isfinite(a) and math.isfinite(b) and 0 <= a <= b <= duration/rate + (0 if is_gold else .08)) or a + (.001 if not is_gold else 0) < previous:
                raise ValueError("Invalid word or nonmonotonic/out-of-bounds span")
            previous = b
            result.append((text,a,b))
        return result
    g,p = checked(gold,True),checked(predicted,False)
    # Longest common subsequence of normalized exact tokens. Ties use text
    # order only, never timestamps (which would bias the measured error). The
    # traceback pairs greedily with the earliest equal-text occurrence, so a
    # repeated word (e.g. "the") may pair with an earlier occurrence when
    # another occurrence was omitted. This is intentional and pinned by
    # test_repeated_words.
    n,m=len(g),len(p)
    dp=[[0]*(m+1) for _ in range(n+1)]
    for i in range(n-1,-1,-1):
        for j in range(m-1,-1,-1):
            dp[i][j]=1+dp[i+1][j+1] if g[i][0]==p[j][0] else max(dp[i+1][j],dp[i][j+1])
    i=j=0; pairs=[]
    while i<n and j<m:
        if g[i][0]==p[j][0]:
            pairs.append((i,j)); i+=1; j+=1
        elif dp[i+1][j]>=dp[i][j+1]: i+=1
        else: j+=1
    starts=[abs(g[i][1]-p[j][1])*1000 for i,j in pairs]
    ends=[abs(g[i][2]-p[j][2])*1000 for i,j in pairs]
    errors=starts+ends
    mean=lambda x: statistics.mean(x) if x else None
    return {"schemaVersion":1,"referenceKind":reference["referenceKind"],
            # human-adjudicated is only format-checked above, never verified against a reviewed TSV.
            "reviewVerified":False,"fixtureSha256":fixture_sha,
            "referenceWords":n,"predictedWords":m+len(skipped),"matchedWords":len(pairs),"coverage":len(pairs)/n,
            "unmatchedReferenceWords":n-len(pairs),"unmatchedPredictedWords":m-len(pairs)+len(skipped),
            "startMaeMs":mean(starts),"endMaeMs":mean(ends),"boundaryMaeMs":mean(errors),
            "boundaryMedianMs":statistics.median(errors) if errors else None,
            "boundaryP95Ms":sorted(errors)[math.ceil(.95*len(errors))-1] if len(errors)>=20 else None,
            "within80msFractionAllReferenceBoundaries":sum(e<=80.0000001 for e in errors)/(2*n),
            "matchedBoundaryCount":len(errors)}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--fixture",type=Path,required=True)
    p.add_argument("--reference",type=Path,required=True)
    p.add_argument("--prediction",type=Path,required=True)
    a=p.parse_args()
    read=lambda x:json.loads(x.read_text(encoding="utf-8-sig"))
    result=score(read(a.reference),read(a.prediction)["words"],hashlib.sha256(a.fixture.read_bytes()).hexdigest())
    result["referenceSha256"]=hashlib.sha256(a.reference.read_bytes()).hexdigest()
    result["predictionSha256"]=hashlib.sha256(a.prediction.read_bytes()).hexdigest()
    print(json.dumps(result,indent=2))

if __name__=="__main__": main()