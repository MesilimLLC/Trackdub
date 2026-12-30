# Isolated audiovisual controls

These developer tools compare separate audio and visual measurements on short, synchronized, zero-origin 25 fps controls. They are outside the product dependency graph. Do not use their anonymous labels for identity, consent, synthesis or routing. Keep source media, face measurements and results local.

## Run with existing approved assets

Use an existing development environment with NumPy, ONNX Runtime CPU, FFmpeg, ffprobe and .NET 11. No script acquires weights. Verify the rights to every input and checkpoint independently. A hash checks bytes only. Use fresh directories for each run.

1. Run `automatic_av.py --models <mediapipe-root> --output <tracks> <clips...>` for automatic observations. Each four-second MP4 must have a unique stem.
2. Run `measure_synchrony.py --model <sepformer.onnx> --tracks <tracks> --output <measurements.json> <clips...>` for independent audio energy.
3. Run `dotnet run --file scripts/benchmark-kit/associate-speakers.cs -- <measurements.json> <results.json>` from the repository root. For controlled isolated references only, set IsolatedTurn to true and supply one channel. Split at cuts or gaps before scoring. Short tracks abstain.
4. Optionally run `extract_automatic_av.py --model <mossformer.onnx> --tracks <tracks> --output <audio> <clips...>` separately for listening. Never feed visually extracted audio back as independent evidence for that face.

Run `python scripts/benchmark-kit/tests/test_synchrony.py` for synthetic controls without models. The scorer checks both halves, aperture changes and distant circular offsets. A peak is a review signal only. Scores have no probability interpretation.

## Limits of the comparison

The four controlled mixes reuse five source recordings. Compare methods on the same observed intervals using independently aligned references, mismatched sources, one-second circular shifts and the mixed audio. For frame scorers report unscored cells separately. Avoid treating mixed speech as labelled activity of every visible face. Independent speakers, natural cuts and genuine off-screen speech still require qualification.
