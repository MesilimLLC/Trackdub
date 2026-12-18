# Quality eval starter set

Starter manifest for the `quality-eval` command. One fixture reuses the CC0
[cloud-poc](../cloud-poc/README.md) speech fixture (`../cloud-poc/source.wav`, eSpeak NG
`en-us`, dedicated to the public domain under CC0 1.0) so no new media is checked in here.

- `referenceTranscript` is the cloud-poc fixture text.
- `referenceTranslation` is an eval-set-authored Spanish reference (not a model output).
- `baseline` results equal the references (WER/CER 0, chrF 1); `challenger` results contain a
  word substitution (`noon` -> `midnight`) and a truncated translation so deltas are nonzero.

Run from the repository root:

```sh
dotnet run --project src/Trackdub.Benchmarks -- quality-eval \
  --manifest tests/Fixtures/quality-eval/manifest.json \
  --results /tmp/quality-results.jsonl \
  --evidence /tmp/quality-evidence.json
```

The runner hashes the manifest and, when present, the referenced audio, so evidence provenance
tracks the exact inputs. This starter set proves the harness loop only; it is not model-quality
evidence. Add rights-cleared clips (with reference transcripts and translations) over time, and
keep COMET/DNSMOS in a separate opt-in dev-tooling lane.
