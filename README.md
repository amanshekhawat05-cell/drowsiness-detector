# Driver Drowsiness Detector

Watches your eyes through a webcam and sounds an alarm if they stay closed for 1.5 seconds. It also counts yawns. It runs offline and needs no training data.

## Features
- Loud alarm and red "WAKE UP!" screen
- Yawn detection
- Adjusts to each person's eyes at the start
- Saves alarms and yawns with the time to `events.csv`

## How it works
1. MediaPipe Face Mesh finds points around the eyes and mouth.
2. The **eye aspect ratio (EAR)** is eye height divided by eye width. It drops when the eye closes.
3. For the first 3 seconds the program measures your normal open eyes. Below 70% of that counts as closed.
4. A normal blink is too short to trigger the alarm. Only 1.5 seconds of closed eyes does.
5. A mouth that stays wide open for 1.5 seconds is counted as a yawn.

## Setup
Use Python 3.10, 3.11 or 3.12 (64-bit). Commands are for Windows.

```
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
python drowsy.py
```

Keep your eyes open and look at the camera for the first 3 seconds.

| Key | Action |
|---|---|
| C | calibrate again |
| Q | quit |

## Limitations
- Needs good light. Dark glasses and turning your head away reduce accuracy
- This is a learning project, **not a safety device**. Do not test it while driving or rely on it to stay awake
