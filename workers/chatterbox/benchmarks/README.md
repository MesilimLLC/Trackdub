# Chatterbox worker baseline

This harness measures the real JSON-lines worker for the `cuda-python` spike. It does not change the production worker or wire protocol. Generated audio is validated and discarded; reports contain timings, sample counts, and memory counters only.

## Run

From `workers/chatterbox`, install the pinned model environment and pass a local `ResembleAI/chatterbox` PyTorch snapshot:

```powershell
uv sync --locked --extra model --python 3.12
uv run --locked --extra model python benchmarks/profile_baseline.py `
  --model C:\path\to\chatterbox-snapshot `
  --output D:\path\to\baseline-output
```

The defaults are 10 cold process starts, 5 warmups per fixture, 30 measured warm requests per fixture, and 5 instrumented phase-profile requests per text fixture. `--prompt-warm-runs` and `--prompt-warmups` allow the more expensive voice-prompt groups to use a smaller screening sample while the default-voice group keeps the full run count. Use `--cold-runs`, `--warm-runs`, `--warmups`, and `--phase-runs` for a smoke run. `--skip-clean` and `--skip-phases` run one half independently. `--skip-cold` and `--prompt-ids` support targeted reruns.

Cold, warm, and phase checkpoints are written after each completed unit. A long model load is allowed to finish; the harness does not impose a wall-clock cutoff.

## Measurements

The clean run starts `worker.py` as a subprocess and times health, load, and inference at the protocol boundary. Each warm voice-prompt group uses a fresh process. Requests are rotated across short, typical, and long text fixtures to reduce ordering bias.

The phase run loads the same production worker handlers through `profile_server.py`. It synchronizes CUDA around `model.generate`, the existing `wav.cpu()` transfer, NumPy conversion, and response-envelope encoding. These instrumented runs are for attribution only; the clean protocol runs provide the headline latency numbers.

Text fixtures are original. Voice prompts derive from the CC0 eSpeak fixture in `tests/Fixtures/cloud-poc`; the long prompt repeats it twice. The harness materializes that prompt in the output directory rather than committing another binary fixture.

## Outputs

`baseline-raw.json` contains configuration, environment, model revision, fixture definitions, every clean sample, phase records, and summaries. `baseline-summary.json` is the compact summary. Worker stderr and materialized prompts stay in the output directory.

Render the Markdown report from a completed run:

```powershell
uv run --locked --extra model python benchmarks/render_report.py `
  --raw D:\path\to\baseline-output\baseline-raw.json `
  --output D:\path\to\baseline-output\README.md `
  --issue-url https://github.com/MesilimLLC/Trackdub/issues/1006
```

The spike's adoption gate is at least 10% improvement in both p50 and p95 end-to-end latency, no more than 5% peak VRAM growth, no fixture regression over 5%, and no output, fallback, packaging, or reliability regression.