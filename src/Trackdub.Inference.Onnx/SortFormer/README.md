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

The bundled v2.1 graph can use CPU for the pre-encoder and TensorRT RTX for the
streaming tail. Generate the qualified pair beside the bundled ONNX file with
Python 3.11 or later and `onnx==1.20.1`.

```powershell
python tools/model-lab/split-sortformer-rtx.py path/to/onnx/model.onnx
```

Select TensorRT RTX explicitly for diarization to use the split. Trackdub verifies
the source and both generated graph hashes before loading them. The stage reports
the tail provider and records the CPU pre-encoder in its execution summary.
