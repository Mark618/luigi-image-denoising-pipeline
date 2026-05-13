# Image Denoising Pipeline

A production pipeline for automated detection and removal of horizontal line noise from document images (JPG/TIF). Built on Luigi for task orchestration and Watchdog for real-time file monitoring.

---

## Overview

This pipeline monitors an input folder for incoming images, moves them through a staging area, runs line detection, and outputs denoised images along with structured anomaly logs. It is designed to run continuously as a background service and supports both batch and real-time processing modes.

The core anomaly types tracked are:

- **Line** — horizontal line artefacts crossing document content (front and rear camera feeds)
- **Stamp** — missing or low-quality stamp impressions

---

## Project Structure

```
project/
├── main.py               # Entry point; Luigi task graph and orchestration
├── utils.py              # Core CV logic: line detection, denoising, stamp detection, border removal
├── init.py               # Folder setup, Luigi config generation, SQLite database initialisation
│
├── config/               # Auto-generated Luigi config (luigi.cfg)
├── landing/              # Drop zone for incoming images
├── transform/            # Staging area for validated images awaiting processing
├── output/               # CSV results from inference runs
├── complete/             # Processed images, archived by date
├── temp_log/             # Log files, organised by date
├── database/             # SQLite database (data.db)
└── model/                # YOLO model weights
```

---

## Pipeline Flow

```
landing/          →     transform/        →     output/           →     complete/
(raw images)            (validated)             (CSV results)           (archived)
     │                       │
WatchDog /              CheckFilesTask
LandCheckFile           (wait for files)
     │                       │
 StagingFlow         LineDetectionTask
 (move files)         (detect & denoise)
```

1. **File Ingestion** — `WatchDogMonitor` (real-time) or `LandCheckFile` (polling) watches the `landing/` folder for valid `.jpg`, `.tif`, or `.tiff` images.
2. **Staging** — Valid images are moved to `transform/` via `StagingFlow`.
3. **Line Detection & Denoising** — `LineDetectionTask` runs the CV pipeline on each image and appends results to a dated CSV in `output/`.
4. **Archival** — Processed images are moved to `complete/<YYYYMMDD>/`.

---

## Core Components

### `init.py` — Initialisation

`InitProgram` handles all startup tasks:

- Creates required directories (`landing`, `transform`, `output`, `complete`, `temp_log`, `config`, `database`) if they do not exist.
- Generates `config/luigi.cfg` for Luigi logging configuration.
- Initialises the SQLite database (`database/data.db`) and seeds it with default anomaly records.

`DatabaseFunction` manages all SQLite operations including table creation and initial record insertion.

### `utils.py` — Computer Vision Utilities

**`lineDetection`** — Detects horizontal line artefacts in grayscale images using a multi-stage pipeline:

- Canny edge detection + Hough Line Transform for candidate line identification
- Column-wise cumulative voting (CCV) with local thresholding for refinement
- Two filter modes: `m1` (standard) and `m4` (KMeans-based, for denser noise)
- Tuning offset correction to snap detections to true line centres
- Outputs: annotated image, line Y-coordinates, thickness, and start/end extents

**`lineDenoising`** — Removes detected lines from images:

- Replaces line pixels with interpolated background values
- Applies a cross-text filter to avoid removing lines that overlap meaningful content
- Runs two denoising iterations for thoroughness

**`blk_border`** — Removes black border artefacts from JPG and TIF image pairs:

- Uses Otsu thresholding + contour detection to locate the document region
- Translates JPG crop coordinates to TIF coordinates via aspect ratio scaling
- Handles paired (JPG + TIF) and single-image modes

**`stampDetection`** — YOLO-based stamp presence classifier:

- Detects stamps
- Returns annotated image and a boolean presence flag

**`notification`** — Sliding-window alert logic:

- Reads detection history from a JSON state file and CSV log
- Increments a step-confirmation counter when line detections exceed confidence thresholds
- Triggers a notification flag after 5 consecutive confirmed detections

### `main.py` — Luigi Task Graph

| Task | Type | Description |
|---|---|---|
| `WatchDogMonitor` | Event handler | Real-time file system monitoring via Watchdog |
| `StagingFlow_dog` | Luigi Task | Watchdog-based staging (continuous mode) |
| `LandCheckFile` | Luigi Task | Polls `landing/` until minimum file count is met |
| `StagingFlow` | Luigi WrapperTask | Orchestrates file validation and move to `transform/` |
| `CheckFilesTask` | Luigi Task | Polls `transform/` until files are available |
| `LineDetectionTask` | Luigi WrapperTask | Runs line detection and writes results to CSV |
| `NotifyCheckNumRecord` | Luigi Task | Counts processed records in the output CSV |
| `NotificationTask` | Luigi WrapperTask | Wraps the record count check |

---

## Database Schema

The SQLite database tracks anomalies, features, inference history, and alert state across sessions.

| Table | Purpose |
|---|---|
| `Anomaly` | Anomaly types (Line, Stamp) and notification flags |
| `AnomalyFeature` | Individual features per anomaly (e.g. `existLine_front`) |
| `AnomalyFeature_History` | Historical log of feature status changes |
| `Alert_History` | Alert events with timestamps and inversion tracking |
| `Version` | Model version records per anomaly type |
| `Inferencing_1_front_jpg` | Per-image inference results, front camera |
| `Inferencing_1_rear_jpg` | Per-image inference results, rear camera |
| `Inferencing_History` | General inference history |
| `LineProfile_History` | Line profile scores over time |
| `temp_lineprofile_front` | Temporary line profile buffer, front camera |
| `temp_lineprofile_rear` | Temporary line profile buffer, rear camera |

---

## Requirements

```
python >= 3.8
opencv-python
numpy
Pillow
luigi
watchdog
ultralytics
scikit-learn
pandas
psutil
```

Install dependencies:

```bash
pip install opencv-python numpy Pillow luigi watchdog ultralytics scikit-learn pandas psutil
```

---

## Usage

Place images (`.jpg`, `.tif`, `.tiff`) in the `landing/` folder, then run:

```bash
python main.py
```

On first run, the pipeline will automatically:

1. Create all required folders
2. Generate `config/luigi.cfg`
3. Initialise the SQLite database with default records
4. Start the Luigi task graph

Output CSVs are written to `output/<YYYYMMDD>.csv` with columns: `ID`, `Filename`, `DateTime`, `Anomaly_ID`, `Description`.

Logs are written to `temp_log/<YYYYMMDD>/log.txt`.

---

## Configuration

Luigi configuration is stored in `config/luigi.cfg`. The default configuration sets log level to `INFO`. Additional Luigi settings (worker count, scheduler URL, etc.) can be added to this file. Refer to the [Luigi documentation](https://luigi.readthedocs.io/) for available options.

The number of CPU cores used by the pipeline is currently fixed at 4 (cores 0–3) and can be adjusted in `main.py`:

```python
num_cpu_use = [i for i in range(4)]  # Change range to adjust core count
```

---

## Notes

- The `lineDetection` class supports two modes — `m1` (default, general-purpose) and `m4` (KMeans-based, suited for denser or more complex line patterns). The mode is set at instantiation: `lineDetection('m1')`.
- The pipeline currently runs the `StagingFlow` task only. The `LineDetectionTask` Luigi call is commented out in `main.py` and can be re-enabled when the full inference flow is required.
- CPU affinity is set via `psutil` to limit the process to a defined set of cores; adjust or remove this if running in a containerised or restricted environment.

---
