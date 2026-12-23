# src/Trackdub.Inference.Onnx/SortFormer

## Purpose

SortFormer wrapper.

## What belongs here

SortFormer ONNX session and speaker mapping.

## What should not go here

Speaker UI.

## Agent guidance

Keep changes scoped to this directory's purpose. If a task requires crossing boundaries, update the relevant architecture note or ADR first.

## Windows TensorRT RTX split

On Windows, selecting TensorRT RTX for Sortformer v2.1 selects the `windows-rtx`
package. Model setup downloads the verified CPU pre-encoder and TensorRT RTX
streaming tail when either is missing. To preinstall the package with the CLI, run:

```powershell
trackdub models download sortformer-4spk --variant windows-rtx
```

Trackdub verifies the source and both generated graph hashes before loading them. The stage reports
the tail provider and records the CPU pre-encoder in its execution summary.
