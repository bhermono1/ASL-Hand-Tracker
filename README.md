# ASL Hand Tracker

A real-time American Sign Language (ASL) letter detector that runs entirely on your webcam. It uses MediaPipe's hand landmark model to track 21 points on each hand and classifies them into ASL alphabet letters using geometric rules — no machine learning training required.

![Tracker screenshot](screenshot.png)

## How it works

The app captures webcam frames, runs MediaPipe's hand landmarker on each frame, and extracts features like which fingers are extended, the angle of the hand and thumb, and how spread apart the fingers are. Those features are fed into a rule-based classifier that maps hand shapes to ASL letters.

Detected letters are committed to a running buffer at the top of the screen after you hold the sign steady for ~20 frames. A backspace key lets you delete the last letter.

### Supported letters

A B C D E F G H I K L M N O P Q R S T U V W X Y

> Letters J and Z require motion and are not currently supported.

![ASL alphabet](asl_alphabet.png)

## Requirements

- Python 3.9+
- A webcam
- macOS, Linux, or Windows

## Setup

```bash
pip install -r requirements.txt
```

The `hand_landmarker.task` model file must be in the same folder as `hand_tracker.py`. It is included in this repo.

## Run

```bash
python hand_tracker.py
```

| Key         | Action                  |
|-------------|-------------------------|
| `q`         | Quit                    |
| `Backspace` | Delete last letter      |

## Troubleshooting

**Webcam not opening** — on macOS, go to System Settings > Privacy & Security > Camera and grant access to your terminal or editor.

**Wrong handedness label** — MediaPipe's Left/Right labels are from the subject's perspective. The display is mirrored so it feels natural, but the classifier accounts for this automatically.
