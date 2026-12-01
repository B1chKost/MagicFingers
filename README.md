# MagicFingers

A webcam-controlled virtual musical instrument built with Python, OpenCV, MediaPipe and a custom polyphonic audio synthesizer. Play scale notes and musical intervals in real time using hand gestures, without a physical instrument.

## How it works

```mermaid
flowchart LR
    A[Webcam] --> B[MediaPipe hand landmarks]
    B --> C[Rule-based finger state detection]
    C --> D[Gesture-to-degree and interval mapping]
    D --> E[MIDI note numbers]
    E --> F[NumPy audio synthesizer]
    F --> G[Audio output]
```

MediaPipe provides pretrained hand landmark detection. Finger states are inferred using geometric rules over the landmarks; predefined finger combinations are mapped to musical degrees and intervals. The application does not train a custom ML model.

### Features

- Two-hand gesture input and a live OpenCV overlay.
- Major and natural minor scales, 12 selectable tonics, and octaves 2–5.
- A custom polyphonic synthesizer with ADSR envelopes, multiple oscillators, detuning, a low-pass filter, and soft saturation.
- Seven sound presets: retro lead, soft pad, organ, chiptune, bass, bell, and simple triangle.
- Tkinter settings window for changing key, scale, octave and sound preset.

## Installation

Use **Python 3.12**, a webcam, and a working audio output device. On Linux, Tkinter, PortAudio and desktop OpenCV system libraries may need to be installed separately (for example, `python3-tk`, `libportaudio2` and `libgl1` on Debian-based systems).

Clone or download this repository, open its directory, then create a virtual environment.

Windows PowerShell:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python main.py
```

Linux/macOS (subject to dependency and device availability):

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python main.py
```

The dependency pins are based on the original Windows Python 3.12 environment. A fresh installation and hardware compatibility should be verified on the target machine.

## Controls

The **left hand** selects a degree of the current scale. The **right hand** adds a diatonic interval above it. Keep the palm facing the camera and fingers upright for best results.

| Raised fingers | Left hand | Right hand |
|---|---|---|
| None / fist | Pause | No extra note |
| Index | I | Unison (single note) |
| Index + middle | II | Second |
| Index + middle + ring | III | Third |
| Index + middle + ring + pinky | IV | Fourth |
| All five | V | Fifth |
| Index + pinky | VI | Sixth |
| Thumb + pinky | VII | Seventh |
| Thumb only | Not mapped | Octave |

An unrecognized or missing left-hand gesture stops the notes; an unrecognized or missing right-hand gesture leaves only the base note.

| Key | Action |
|---|---|
| S / Enter | Open settings |
| H | Toggle the overlay |
| Q / Esc | Quit |

## Project structure

```text
main.py                 Webcam loop, landmark tracking and UI
hand_detector.py        Geometric finger-state detection
music_theory.py         Gesture mapping, scales and MIDI note calculation
settings.py             Tkinter settings window
audio/synth.py          Polyphonic audio synthesis and presets
tests/                  Hardware-independent regression tests
requirements.txt        Runtime dependencies
requirements-build.txt Optional packaging dependencies
MagicFingers.spec       PyInstaller configuration
```

## Tests

```bash
python -m unittest discover -s tests -v
```

Tests cover synthetic hand landmarks, gesture mapping, scale and interval calculations, MIDI frequencies, and offline audio rendering with a mocked output stream. They do not measure camera tracking accuracy, end-to-end latency, or real audio-device behavior.

## Optional desktop build

```bash
python -m pip install -r requirements-build.txt
python -m PyInstaller MagicFingers.spec
```

This retains the original PyInstaller configuration; the desktop build has not been revalidated as part of repository cleanup.

## Limitations

- Finger-state rules depend on camera orientation and hand pose, and may fail under occlusion or rotation.
- No custom gesture classifier, temporal smoothing, labeled evaluation dataset, or measured recognition metrics are included.
- Performance and audio latency depend on the hardware and audio configuration; they have not been benchmarked.

Potential next steps include collecting a labeled gesture dataset, comparing a trained classifier with the current rule-based baseline, and measuring accuracy, FPS and end-to-end latency.
