# Olive recipe pilot

Trackdub can run [Olive](https://microsoft.github.io/Olive/) **recipe configs** instead of `olive auto-opt`. Today a recipe runs only when it is chosen explicitly through ModelLab (`--olive-recipe-config`). The manifest `recipe_bindings` and `fallback_policy` described below are read by `OliveRecipeResolver`, which is not yet called from the optimization request path, so Model Manager optimization does not select recipes or apply `fallback_policy` automatically.

## Scope

- **Manifest bindings (resolver only, not yet wired into Model Manager):** `recipe_bindings` on any model family declared in `bundled-models.manifest.json` (previously limited to a 3-family pilot of `whisper-genai`, `whisper-onnx`, and `phi-genai`). Once the resolver is connected to optimization requests, these bindings select the recipe.
- **Fallback (resolver policy):** controlled by `optimization.olive.fallback_policy` (or a binding's own `fallback_policy`). With `auto_opt_allowed`, a model with no matching recipe falls back to `auto-opt` (or bundled GenAI folder optimization); with the default `none`, it fails with an explicit error. Families that ran `auto-opt` before recipe routing (sortformer, spleeter, Qwen3 ASR, Nemotron, Parakeet, Madlad) declare `auto_opt_allowed`.
- **Developer override (ModelLab only):** `--olive-recipe-config <path>` runs `olive run --config <path>`.
- **Non-generative EP/NPU authoring:** see [winml-cli-olive-workflow.md](winml-cli-olive-workflow.md) for using `winml-cli` and `auto-optimize` offline to audit and promote non-generative Olive recipes.

End users still choose **execution provider** and **precision** only; there is no recipe picker in Model Manager, and Model Manager optimization currently always uses `auto-opt`.

## Recipes root

Checked-in recipes live under `resources/olive-recipes/` (resolved automatically by `OliveRecipesPathProvider` as a fallback). To override with an external directory, set:

```powershell
$env:TRACKDUB_OLIVE_RECIPES_ROOT = "D:\Dev\olive-recipes"
```

Paths in `bundled-models.manifest.json` are relative to that root (for example `openai-whisper-tiny/cpu/whisper-tiny_cpu_int8.json`).

When the resolver is used: if no recipes root is available, it chooses `auto-opt`. If a binding matches but its config file is missing or escapes the root, the profile's fallback policy decides: `auto_opt_allowed` falls back to `auto-opt` and logs the reason; `none` fails the optimization.

## Manifest bindings

Optional `optimization.olive.recipe_bindings` entries:

| Field | Meaning |
|-------|---------|
| `provider` | `cpu`, `dml`, `cuda`, … (omit for any provider) |
| `precision` | `fp32`, `fp16`, `int8`, `int4`, … (omit for any precision) |
| `config_relative_path` | Path under `TRACKDUB_OLIVE_RECIPES_ROOT` |
| `component` | ONNX component the recipe applies to (omit for any component) |
| `fallback_policy` | Overrides the profile's `fallback_policy` for this binding |

Models with recipe bindings in the bundled manifest include Whisper GenAI (`openai/whisper-tiny`, `openai/whisper-base`), ONNX Whisper (`onnx-community/whisper-*`, `Xenova/whisper-*`), Phi GenAI (`microsoft/Phi-3.5-mini-instruct-onnx`), Qwen instruct, Nemotron ASR, and sortformer.

## ModelLab override

```powershell
dotnet run --project src/Trackdub.Tools -- model-lab --olive-recipe-config "D:\Dev\olive-recipes\microsoft-Phi-3.5-mini-instruct\aitk\phi3_5_dml_config.json" ...
```

Unsupported in Model Manager UI; invalid override paths fail the run with an explicit error.

## Progress

Olive stdout lines matching `Step N/M` are also emitted as `[progress] Step N/M` for structured UI parsing; raw lines are still logged.

## Multi-component GenAI

When no recipe is selected and the model has multiple ONNX components in GenAI builder mode, optimization uses **shared bundled folder** `auto-opt` (`UseSharedComponentCache`) instead of per-component loops.
