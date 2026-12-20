# DNA by EXODUS

**DNA by EXODUS** is a Windows-first, offline sound-design assistant. Import a reference track, analyse its overall sonic characteristics, generate original kick, bass and synth variations, then export WAV files for FL Studio.

## Scope
- Kick, bass and synth only.
- Local processing; no paid APIs, subscriptions or cloud inference.
- CPU-first design with bounded analysis workloads.
- Original synthesis guided by measurements, not copying the reference recording.
- WAV export to `Documents/DNA by EXODUS/Sound Packs`.

## v0.5
This first code milestone provides a desktop interface, lightweight whole-mix analysis (low/mid/high energy, approximate tonal centre, brightness, transient activity and low-band pulse variation), and basic original kick/bass/synth WAV generation.

**Important limitation:** a mixed track is not isolated stems. These measurements cannot reliably tell the exact kick, bass or synth apart. Local stem separation and per-stem analysis are planned follow-up work and are not claimed as implemented in this build.

## Install
Windows 10/11, Python 3.10+.

1. Run `install.bat`.
2. Run `run.bat`.

WAV is recommended for reference audio. Output files are 24-bit WAV.
