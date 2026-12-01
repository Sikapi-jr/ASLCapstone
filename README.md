# ASL Fingerspelling Recognition

Real-time recognition of American Sign Language (ASL) fingerspelled letters from images and live camera input, designed to eventually run on a Raspberry Pi as part of a ROS 2 robotics system.

> **Status:** Early development. Hand detection and landmark visualization are working. The letter classifier and front-end views are in progress. See [Roadmap](#roadmap).

---

## Overview

The system recognizes letters in two stages:

```
 Image / camera frame
          │
          ▼
┌─────────────────────────┐
│  MediaPipe HandLandmarker │   Pretrained. Detects the hand and returns
│  (pretrained, Google)     │   21 keypoints (x, y, z) per hand.
└─────────────────────────┘
          │  21 × 3 = 63 numbers
          ▼
┌─────────────────────────┐
│  Normalization          │   Wrist-centred, scale-invariant coordinates.
└─────────────────────────┘
          │
          ▼
┌─────────────────────────┐
│  Letter classifier      │   Custom model trained on landmark data.
│  (trained in this repo) │   Outputs a letter and confidence score.
└─────────────────────────┘
          │
          ▼
     "A" (94%)
```

### Why landmarks rather than raw images

| Consideration | Landmark-based (this project) | Image-based CNN |
|---|---|---|
| Sensitivity to background and lighting | Low: only hand geometry is used | High: can learn dataset artifacts |
| Combining datasets from multiple sources | Straightforward | Prone to source bias |
| Model size and inference speed | Very small, fast | Larger, slower |
| Suitability for Raspberry Pi | Strong | Often needs an accelerator |
| Training hardware | CPU is sufficient | GPU recommended |

The main trade-off is that no prediction is possible when MediaPipe fails to detect a hand (for example, under strong backlighting or when the hand occupies a very small part of the frame).

---

## Project Structure

```
asl-project/
├── data/                   # Not tracked by git
│   ├── raw/                # Original downloads, one subfolder per source
│   ├── images/             # Merged and renamed images
│   └── labels.csv          # Image index (see Data Format)
├── models/
│   └── hand_landmarker.task    # Downloaded separately (not tracked)
├── src/
│   ├── drawing.py          # Hand skeleton visualization helpers
│   ├── test_landmarks.py   # Landmark detection on a single image
│   ├── live_camera.py      # Real-time landmark detection from webcam
│   └── download_model.py   # Fetches the MediaPipe model file
├── app/                    # Front-end views (planned)
├── requirements.txt
└── README.md
```

---

## Getting Started

### Prerequisites

- **Python 3.11 or 3.12.** MediaPipe wheels may not yet be available for the newest Python releases.
- A webcam (for the live view)

### Installation

```bash
# 1. Clone the repository
git clone <repository-url>
cd asl-project

# 2. Create and activate a virtual environment
python -m venv .venv
.venv\Scripts\activate          # Windows
source .venv/bin/activate       # macOS / Linux

# 3. Install dependencies
pip install -r requirements.txt

# 4. Download the MediaPipe hand landmark model
python src/download_model.py
```

To download the model manually instead, save the file from:

```
https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task
```

to `models/hand_landmarker.task`.

> **Note:** MediaPipe installs `opencv-contrib-python`. Do not install `opencv-python` alongside it, because the two packages conflict over the `cv2` module.

---

## Usage

Run all commands from the project root so that relative paths such as `models/` resolve correctly.

### Detect landmarks in a single image

```bash
python src/test_landmarks.py
```

Displays the image with the detected hand skeleton and numbered landmarks overlaid.

### Live webcam detection

```bash
python src/live_camera.py
```

Press **`q`** to quit.

---

## Hand Landmarks Reference

MediaPipe returns 21 landmarks per hand, in this fixed order:

| Index | Point | Index | Point |
|---|---|---|---|
| 0 | Wrist | 11 | Middle finger DIP |
| 1 | Thumb CMC | 12 | Middle finger tip |
| 2 | Thumb MCP | 13 | Ring finger MCP |
| 3 | Thumb IP | 14 | Ring finger PIP |
| 4 | Thumb tip | 15 | Ring finger DIP |
| 5 | Index finger MCP | 16 | Ring finger tip |
| 6 | Index finger PIP | 17 | Pinky MCP |
| 7 | Index finger DIP | 18 | Pinky PIP |
| 8 | Index finger tip | 19 | Pinky DIP |
| 9 | Middle finger MCP | 20 | Pinky tip |
| 10 | Middle finger PIP | | |

`x` and `y` are normalized to `[0, 1]` relative to image width and height. `z` is depth relative to the wrist; smaller values are closer to the camera.

---

## Data

### Sources

| Dataset | Notes |
|---|---|
| [ASL Finger Spelling Dataset (Pugeault & Bowden)](https://empslocal.ex.ac.uk/people/staff/np331/index.php?section=FingerSpellingDataset) | 24 static letters, multiple signers |
| [ASL Fingerspelling Images (GTS.ai)](https://gts.ai/dataset-download/asl-fingerspelling-images-high-quality-dataset/) | |
| [IEEE dataset](https://ieeexplore.ieee.org/document/10054667) | Paid access; under consideration |

Datasets are not included in this repository because of their size and licensing. Download them into `data/raw/<source-name>/`.

### Data Format

All images are merged into `data/images/` and indexed by `data/labels.csv`:

| Column | Description |
|---|---|
| `filename` | Path relative to `data/`, e.g. `images/img_0001.jpg` |
| `label` | Letter (`A`–`Y`, excluding `J` and `Z`) |
| `split` | `train`, `val`, or `test` |
| `width`, `height` | Image dimensions in pixels |
| `source` | Originating dataset |
| `signer` | Signer identifier, used for person-independent splits |
| `notes` | Free-text notes (lighting, background, etc.) |

Splits are assigned **by signer, not at random**, so that evaluation reflects performance on people the model has never seen.

---

## Known Limitations

- **J and Z are not supported.** Both letters involve motion and cannot be recognized from a single static frame.
- **Lighting sensitivity.** Strong backlighting (for example, signing in front of a window) significantly reduces hand detection rates.
- **Hand size in frame.** Hands that occupy a small part of the image may not be detected, especially closed-fist shapes (A, E, M, N, S, T).
- **Single hand.** The system processes one hand at a time.

---

## Roadmap

- [x] Environment setup and MediaPipe integration
- [x] Landmark visualization on images and live video
- [ ] Merge datasets and build `labels.csv`
- [ ] Extract landmarks for the full dataset
- [ ] Train and evaluate the letter classifier
- [ ] Shared `predict()` inference module
- [ ] Front end: image upload / paste view
- [ ] Front end: live camera view
- [ ] Deploy to Raspberry Pi as a ROS 2 node
- [ ] Support for J and Z (motion-based recognition)

---

## Acknowledgements

- [MediaPipe](https://ai.google.dev/edge/mediapipe) by Google, for hand landmark detection
- N. Pugeault and R. Bowden, for the ASL Finger Spelling Dataset
