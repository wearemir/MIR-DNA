# MIR DNA

**Import. Analyse. Recreate. Produce.**

MIR DNA is a Windows-first, offline sound-design assistant for creating original kick, bass and synth sounds guided by an audio reference. It is designed for lightweight FL Studio workflows and exports WAV files that can be dragged directly into a project.

## Product scope

- Import a local audio reference (WAV recommended).
- Analyse kick, bass and synth characteristics from the reference.
- Generate original sound variations guided by those measurements.
- Audition and export WAV files for use in FL Studio.

No cloud inference, paid APIs, subscriptions, drum loops or percussion-generation features are part of the product.

## v0.5 development focus

The next milestone improves the reference-analysis engine: transient and low-frequency profiling for kick, sustained low-end profiling for bass, and harmonic/brightness profiling for synth material. The app must be honest about what can and cannot be separated from a mixed reference. A mixed track is not the same as isolated stems; reliable stem separation will be an optional, local processing stage once its model/runtime can be made practical for 16 GB RAM and a GTX 1050 Ti, with CPU fallback.

## Hardware target

- Windows 10/11, 64-bit
- Python 3.10+
- 16 GB RAM recommended
- NVIDIA GTX 1050 Ti or CPU-only fallback

## Run

1. Install Python 3.10 or newer.
2. Run `install.bat`.
3. Run `run.bat`.

WAV is the recommended reference format. All generated sounds are original synthesis, not copies of the reference recording.

## Status

Early development. v0.5 is focused on improving analysis and sound-generation relevance; it does not claim perfect source separation or exact sound cloning.