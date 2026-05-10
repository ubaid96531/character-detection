# Project Antigravity - OEL Lab AI Assignment

**Complete implementation of both OEL Lab AI tasks with proper ML pipelines.**

## Project Structure

```
openended AI/
├── main.py                          # Main entry point
├── run_task1.py                     # Task 1 runner
├── run_task2.py                     # Task 2 runner
├── requirements.txt                 # Dependencies
├── README.md                        # This file
│
├── task1_character_detection/       # Task 1 Implementation
│   ├── detector.py                  # YOLO11 person detection
│   ├── transforms.py                # "Antigravity" distortion effects
│   └── pipeline.py                  # Complete Task 1 pipeline
│
├── task2_trailer_generator/         # Task 2 Implementation
│   ├── features/                    # Feature extraction
│   │   ├── visual.py               # Optical flow, CNN embeddings
│   │   ├── audio.py                # MFCC, energy analysis
│   │   ├── objects.py              # YOLO11 object detection
│   │   └── combined.py             # Feature aggregation
│   ├── train_classifier.py         # SVM/Logistic Regression training
│   ├── clip_selector.py            # Top 5 clip selection
│   ├── creepy_effects.py           # Horror visual effects
│   ├── captions.py                 # BLIP + creepy caption generation
│   └── evaluate.py                 # Trailer evaluation
│
├── utils/                          # Common utilities
│   └── video_io.py                 # Video reading/writing
│
└── outputs/                        # Generated outputs
    ├── task1/                      # Task 1 results
    ├── task2/                      # Task 2 results
    │   ├── clips/                  # Extracted clips
    │   ├── models/                 # Trained classifiers
    │   └── trailers/               # Generated trailers
    └── models/                     # Saved models
```

---

## Installation

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Download YOLO Model (auto-downloaded on first run)

The code uses `yolo11n.pt` by default. It will auto-download on first use.

---

## Task 1: Character Detection & ROI Processing

### What It Does
1. **Detection**: Uses YOLO11 to detect people in video frames
2. **ROI Extraction**: Crops detected person regions
3. **"Antigravity" Distortion**: Applies creepy horizontal distortion
   - **Parabolic**: Progressive stretch (center wider than edges)
   - **Sine**: Wave-based displacement
   - **Simple**: Uniform horizontal stretch
   - **Bulge**: Center expansion effect
4. **Re-insertion**: Blends distorted ROI back with edge smoothing

### Usage

```bash
# Basic usage
python main.py --task 1 --input horizon.mp4

# With specific distortion method
python main.py --task 1 --input horizon.mp4 --method parabolic --stretch 1.8

# Direct runner
python run_task1.py --input horizon.mp4 --output outputs/task1
```

### Options
- `--method`: parabolic | sine | simple | bulge
- `--stretch`: Stretch factor (default: 1.8)
- `--confidence`: Detection threshold (default: 0.5)
- `--draw-bbox`: Show bounding boxes

### Output
- `{input}_antigravity.mp4`: Processed video with creepy distortion
- `{input}_debug.mp4`: Side-by-side comparison

---

## Task 2: Intelligent Movie Trailer Generation

### What It Does

**Complete ML Pipeline:**

1. **Feature Extraction** (multimodal):
   - **Visual**: ResNet50 embeddings + Optical flow (motion) + Brightness/Contrast + Edge density
   - **Audio**: MFCC coefficients + Energy spikes + Spectral features + Tempo
   - **Objects**: YOLO11 detection counts (persons, vehicles, etc.)

2. **Classification Model Training**:
   - Auto-labeling via feature clustering
   - Cross-validation (k-fold)
   - L2 Regularization (prevent overfitting)
   - Options: SVM, Logistic Regression, Random Forest, Gradient Boosting

3. **Clip Selection** (5 clips):
   - Score all clips with trained model
   - Diversity-aware selection (avoid similar scenes)
   - Narrative arrangement: Build-up → Climax → Resolution hint

4. **Creepy Visual Effects**:
   - Background desaturation (objects stay in color)
   - Face darkening + red glowing eyes
   - Sepia tone + vignette
   - Random flicker/glitch effects
   - Blood-red tint overlay

5. **NLP Caption Generation**:
   - BLIP for base image captioning
   - Rule-based creepy refinement
   - Text overlay on video

6. **Evaluation**:
   - Frame-by-frame impact scoring
   - Timeline visualization (matplotlib)
   - Statistical report

### Usage

```bash
# Basic usage (single video)
python main.py --task 2 --input lotr.mp4

# Multiple videos for better trailer
python main.py --task 2 --input lotr.mp4 uncharted.mp4 need_for_speed.mp4

# With specific classifier
python main.py --task 2 --input *.mp4 --model-type svm

# Longer clips
python main.py --task 2 --input *.mp4 --clip-duration 5.0

# Direct runner
python run_task2.py --input lotr.mp4 uncharted.mp4 --output outputs/task2
```

### Options
- `--model-type`: svm | logistic | random_forest | gradient_boost
- `--clip-duration`: Seconds per clip (default: 3.0)
- `--yolo-model`: YOLO model variant
- `--skip-features`: Use cached features
- `--skip-training`: Use saved model

### Outputs
```
outputs/task2/
├── clips/                    # Extracted 3-second clips
├── models/
│   └── impact_classifier.pkl # Trained classifier
├── trailers/
│   ├── creepy_trailer_base.mp4
│   └── final_creepy_trailer.mp4  # With captions
├── clips_with_captions/      # Individual captioned clips
├── extracted_features.pkl    # Saved features
├── selection_justification.txt
├── captions.txt
├── evaluation_report.txt
└── impact_timeline.png       # Evaluation graph
```

---

## Quick Start Examples

### Run Task 1 on horizon.mp4
```bash
python main.py --task 1 --input horizon.mp4
```

### Run Task 2 on all available videos
```bash
python main.py --task 2 --input horizon.mp4 lotr.mp4 uncharted.mp4 need_for_speed.mp4
```

### Run Task 2 with Logistic Regression
```bash
python main.py --task 2 --input *.mp4 --model-type logistic
```

---

## Implementation Details

### Task 1: "Antigravity" Transformation

**Mathematical Approach:**
```python
# Parabolic stretch - progressive widening toward center
weight = 1 + (center_weight - 1) * (1 - norm_x^2)
new_x = center + (norm_x * width / 2) * weight
```

**Features:**
- Edge-blended re-insertion (Gaussian blur)
- Multiple distortion modes
- Real-time processing

### Task 2: ML Pipeline

**Features (per clip):**
- Visual: 2064 dimensions (CNN + optical flow + statistics)
- Audio: ~25 dimensions (MFCC + spectral features)
- Objects: ~15 dimensions (detection counts + statistics)
- **Total: ~2100 dimensions**

**Classification:**
- 5-fold cross-validation
- Train/Val/Test split: 60/20/20
- StandardScaler normalization
- L2 regularization (C=1.0)

**Clip Selection Criteria:**
1. Impact score (model confidence)
2. Diversity penalty (cosine similarity)
3. Narrative flow (chronological + impact arc)

---

## Requirements Met

### Task 1 Requirements
- ✅ YOLO11 for detection
- ✅ Bounding boxes drawn
- ✅ ROI extraction
- ✅ Transformation applied
- ✅ Re-insertion with blending

### Task 2 Requirements
- ✅ **High-impact scene identification**: Multimodal features (visual, audio, object)
- ✅ **Justification**: Documented criteria for each feature type
- ✅ **Classification model**: Trained with proper ML practices
- ✅ **No hardcoding**: Auto-labeled via clustering
- ✅ **Overfitting prevention**: Cross-validation + regularization
- ✅ **5 clips only**: Exactly 5 clips selected
- ✅ **Creepy effects**: Background desat, red eyes, flicker, sepia, vignette
- ✅ **NLP captions**: BLIP + creepy refinement
- ✅ **Evaluation**: Timeline plot + statistical report

---

## Dependencies

### Core
- `opencv-python` - Video processing
- `ultralytics` - YOLO11
- `torch`, `torchvision` - Deep learning
- `transformers` - BLIP for captioning

### Audio
- `librosa` - Audio feature extraction
- `soundfile` - Audio I/O

### ML
- `scikit-learn` - SVM, Logistic Regression
- `numpy`, `scipy` - Numerical computing

### Video
- `moviepy` - Video editing
- `imageio` - Video I/O

### Visualization
- `matplotlib` - Plots and graphs

---

## Troubleshooting

### CUDA out of memory
```bash
# Use CPU for feature extraction
# Edit: task2_trailer_generator/features/combined.py
# Set device='cpu' in CombinedFeatureExtractor
```

### YOLO model download fails
```bash
# Manually download from:
# https://github.com/ultralytics/assets/releases/tag/v8.3.0
# Place in project root directory
```

### Missing audio
```bash
# Install ffmpeg:
# Windows: choco install ffmpeg
# Ubuntu: sudo apt install ffmpeg
# macOS: brew install ffmpeg
```

---

## Credits

**OEL Lab - AI Lab Spring 2026**  
Designed by: Mariam bint Imran & Ali Hamza

**Implementation:**
- Task 1: Character detection with "Antigravity" distortion
- Task 2: End-to-end ML pipeline for intelligent trailer generation

---

## License

Academic use only - OEL Lab Assignment
