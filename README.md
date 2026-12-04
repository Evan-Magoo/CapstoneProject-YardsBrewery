# Yards Brewery — AI Can Inspection System

An edge-AI machine vision system developed as part of a Penn State engineering capstone collaboration with Yards Brewery. The system is designed to inspect beverage cans on a conveyor, identify visible defects, and provide real-time quality-control feedback through a local touchscreen and a browser-based dashboard.

Built around a Raspberry Pi 5 and Hailo-8 AI accelerator, the project combines computer vision, embedded hardware control, machine learning, and production monitoring in a single application.

![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white) ![Raspberry Pi](https://img.shields.io/badge/Raspberry%20Pi-5-A22846?logo=raspberrypi&logoColor=white) ![OpenCV](https://img.shields.io/badge/OpenCV-Vision-5C3EE8?logo=opencv&logoColor=white) ![Hailo](https://img.shields.io/badge/Hailo-8-008080) ![Streamlit](https://img.shields.io/badge/Streamlit-Dashboard-FF4B4B?logo=streamlit&logoColor=white)

## Features

- **Real-time inspection:** high-frame-rate camera acquisition, contour-based can tracking, and centered image capture.
- **Hardware-accelerated classification:** six-class AI inference using a compiled Hailo HEF model.
- **Dual-rim analysis:** independent inner and outer rim detection, circularity measurement, and center alignment.
- **Adjustable grading:** combined defect confidence, good-can acceptance, and empty-frame thresholds.
- **Touchscreen interface:** live inspection results, counters, adjustable vision settings, and motorized camera height controls.
- **Remote monitoring:** unified Streamlit dashboard accessible over a trusted local network.
- **Inspection history:** SQLite logging, session reporting, and optional image collection for model improvement.
- **Hardware integration:** GPIO stack lights, stepper motor control, and UDP rejection requests to the external controller.
- **Persistent configuration:** inspection parameters and camera presets stored in JSON.

## System architecture

```mermaid
flowchart TD
    A[USB global-shutter camera] --> B[Frame capture]
    B --> C[OpenCV rim detection and tracking]
    C --> D[Centered ROI capture]
    D --> E[Grayscale preprocessing]
    E --> F[Hailo-8 AI inference]
    F --> G[Confidence-based grading]
    C --> G
    G --> H[OpenCV touchscreen]
    G --> I[SQLite inspection history]
    G --> J[Stack lights and UDP rejection request]
    I --> K[Streamlit dashboard]
    H --> L[Camera height controller]
    H --> M[Persistent settings]
```

Capture, vision processing, inference, display, and database writing are separated to reduce interference between time-sensitive operations. Each tracked can receives its own inspection identity, helping prevent duplicate counts when the conveyor stops or changes speed.

## Hardware and software

| Component | Configuration |
|---|---|
| Computer | Raspberry Pi 5 |
| AI accelerator | Hailo-8 |
| Camera | ELP USB 3 global-shutter camera |
| Camera acquisition | 1920 × 1080, MJPEG, 120 FPS requested |
| AI input | 640 × 640, grayscale replicated across three channels for the current HEF |
| Display | Local touchscreen / graphical desktop |
| Camera positioning | Stepper motor with HR8825 driver |
| Operating system | Ubuntu on Raspberry Pi |
| Software | Python 3.12, OpenCV, NumPy, HailoRT, lgpio, Streamlit, SQLite |

The requested camera frame rate is not a guarantee of achieved throughput. Actual performance depends on camera settings, USB bandwidth, processing load, and the deployed model.

## AI classification

The classifier distinguishes six categories:

| Class | Description |
|---|---|
| `crushed_can` | Severely crushed can |
| `damaged_can_body` | Visible body damage |
| `damaged_rim` | Damaged rim |
| `deformed_rim` | Misshapen rim |
| `good_cans` | Acceptable-looking can |
| `no_cans` | Empty or invalid capture |

Instead of relying exclusively on the highest-scoring class, the application sums the scores of the four defect classes. This allows a can to be identified as defective even when the classifier is uncertain about the specific defect type.

### Default grading thresholds

| Setting | Default |
|---|---:|
| Combined defect confidence | 75% |
| Good-can confidence | 60% |
| No-can confidence | 80% |

A confident empty-frame decision takes precedence, followed by combined defects and then good-can acceptance. The highest-scoring defect supplies the rejection reason. Uncertain classifications are marked for review and currently follow the failure path rather than being automatically accepted. An independent circularity check can also flag a failure.

All three thresholds can be adjusted from **Settings → AI decision** without retraining the model. Individual class scores and combined defect confidence are available in terminal diagnostics.

> Model confidence is not measured accuracy or a guarantee of seal integrity. Thresholds must be validated against labeled production samples before use for automatic quality-control decisions.

## Getting started

### Prerequisites

- Raspberry Pi 5 with Ubuntu, Python 3.12, and a graphical desktop.
- Compatible Hailo-8 PCIe driver, HailoRT runtime, and Python 3.12 ARM64 bindings.
- USB camera and appropriate GPIO permissions for the normal desktop user.
- A compatible six-class `can_grading_model.hef` file in the project root.
- Latest versions of the project scripts, including the unified launcher.

### Installation

Clone or download the repository, open a terminal in its root directory, and run:

```bash
chmod +x setup.sh launch_all.sh
./setup.sh
```

The setup script creates a shared `.venv` for the inspection application and dashboard. If the Hailo Python bindings are not available through the system installation, supply the wheel matching the installed native HailoRT runtime:

```bash
YARDS_HAILORT_WHEEL=/absolute/path/to/hailort.whl ./setup.sh
```

Verify accelerator detection before starting inspection:

```bash
ls /dev/hailo0
hailortcli scan
```

### Run the application

```bash
./launch_all.sh
```

The launcher starts the local inspection interface and the unified Streamlit dashboard. Run as the normal desktop user, not with `sudo`. Open the dashboard at `http://localhost:8501`, or `http://<PI_IP_ADDRESS>:8501` from another device on the same reachable local network.

```bash
# Dashboard only (without the inspection process)
./launch_all.sh --dashboards-only

# Save model input images for later analysis
./launch_all.sh --save-images

# Stop the application and dashboard
./launch_all.sh --stop
```

You can also stop the running station using Ctrl+C, Q in the inspection window, or the touchscreen EXIT button. Keep the dashboard on a trusted local network; do not expose it directly to the public internet.

### Camera diagnostics

With the normal inspection process stopped:

```bash
.venv/bin/python can_inspector.py --camera-test
```

Optional camera configuration:

```bash
./launch_all.sh --camera-size 1920x1080 --camera-fps 120
```

Only one inspection process should own the camera and GPIO pins at a time.

## Camera height control

The camera can be jogged up and down from the touchscreen, with adjustable speed and step count. Default presets are 12 oz (0 steps), 16 oz (3300 steps), and 19.2 oz (6600 steps).

Positioning is open-loop: confirm a physical reference before using presets. Commanded steps do not establish actual motor position if the motor stalls or misses steps. Verify travel limits and direction on the installed hardware before operating.

## GPIO configuration

BCM GPIO numbering:

| Function | GPIO |
|---|---:|
| Red stack light | 26 |
| Yellow stack light | 6 |
| Green stack light | 5 |
| Camera 2 enable | 4 |
| Camera 2 step | 18 |
| Camera 2 direction | 24 |
| Driver microstep pins M0 / M1 / M2 | 21 / 22 / 27 |

The stack lights use active-low logic in the inspection application. Motor power and industrial outputs require suitable external drivers and electrical interfaces. Verify wiring, enable polarity, and mechanical limits before connecting equipment.

## Project structure

```text
.
├── can_inspector.py          # Vision, inference, touchscreen, grading and integration
├── camera_height.py          # Camera motor control and persistent settings
├── can_grading_model.hef     # Compatible compiled Hailo model (required for inference)
├── streamlit_app.py          # Browser-based monitoring dashboard
├── dashboard/                # Dashboard components
├── inspections_db.py         # Database helpers
├── inspection_preview.py     # Preview publication helpers
├── settings.json             # Saved station configuration
├── requirements.txt          # Python dependencies
├── setup.sh                  # Environment setup
├── launch_all.sh             # Application supervisor
└── README.md
```

Runtime data includes the SQLite database (`inspections.db`), shared preview files, session reports, and optional inspection images. Avoid committing production data, private network configuration, virtual environments, or proprietary model weights without permission.

## Documentation

`can_inspector.py` supports Python's built-in Pydoc. Importing the module does not initialize the camera, claim GPIO pins, activate Hailo, or start background workers.

```bash
# Read documentation in the terminal
.venv/bin/python -m pydoc can_inspector

# Generate can_inspector.html
.venv/bin/python -m pydoc -w can_inspector
```

## Validation and limitations

Before deployment, verify camera throughput and image alignment, the HEF class order and preprocessing, inspection counts during conveyor stop/start cycles, grading thresholds against labeled cans, motor travel, and communication with the external rejection controller. A software FAIL or a UDP request does not confirm physical rejection of a can.

The system is an engineering prototype. Production readiness, defect detection accuracy, and physical rejection reliability require on-site validation.

## Acknowledgments

Developed through a Penn State engineering capstone collaboration with Yards Brewery, combining embedded systems, machine vision, AI acceleration, and industrial automation.
