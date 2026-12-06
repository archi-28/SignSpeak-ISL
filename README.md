q# SignSpeak — Indian Sign Language to Text and Speech

An educational, local Python prototype for isolated ISL word recognition. A webcam frame sequence is converted to normalized MediaPipe hand landmarks, a small scikit-learn classifier predicts one trained word, and optional offline `pyttsx3` speech speaks a stable result. This is not a complete ISL translator and does not claim coverage beyond the words represented in a user's training set.

## Status of data and results

The supplied Amrita SLR archive has been extracted to `data/raw/amrita/`: 978 video files in 49 observed class folders (the archive labels skip number 49). The current Extra Trees classifier was trained from all 978 clips. The MediaPipe Hand Landmarker asset is available at `models/hand_landmarker.task`. The Amrita dataset page describes 50 signs, about 16 samples per class and CC BY 4.0, so the actual archive's 49 folders should be noted in the project report. The INCLUDE-50 metadata remains supported: it includes `label`, `video_path`, and `include_50`, while videos are stored separately on Zenodo.

The requested `manojkumarcs/INCLUDE_Dataset` page is accessible but the canonical AI4Bharat INCLUDE card is more specific about metadata columns, split files, download procedure and license. The Amrita archive supplied here is the active dataset. ISLTranslate has roughly 30–31k sentence/phrase video and English pairs, with CSV plus video and holistic-pose archives; it follows CC BY-NC and is designed for continuous sentence translation, not word labels for this classifier.

Dataset sources: [INCLUDE card](https://huggingface.co/datasets/ai4bharat/INCLUDE), [requested INCLUDE page](https://huggingface.co/datasets/manojkumarcs/INCLUDE_Dataset), [ISLTranslate](https://github.com/Exploration-Lab/ISLTranslate), [Amrita SLR](https://data.mendeley.com/datasets/dtg9s785v8/1).

## Architecture

```mermaid
flowchart LR
  A[Webcam video] --> B[MediaPipe hand landmarks]
  B --> C[12-frame normalized sequence]
  C --> D[scikit-learn Extra Trees]
  D --> E{confidence threshold}
  E -->|stable prediction| F[English word on screen]
  F --> G[offline pyttsx3 speech]
  H[INCLUDE metadata + local videos] --> I[landmark preparation]
  I --> J[train and held-out evaluation]
  J --> D
```

## Setup on Windows PowerShell

From the project directory:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python app.py
```

Press `q` in the camera window to stop and release the webcam. Stable confident predictions are spoken once per held sign. Press `s` to repeat the latest label and `p` to toggle speech. Press `[` / `]` to lower or raise the confidence threshold by 0.02; lowering it can also increase incorrect predictions. The on-screen status distinguishes missing hands, the frame warm-up, low scores, and stabilization. With no model, keys `1`, `2`, and `3` explicitly select the demo examples HELLO, THANK YOU, and HELP; the screen marks each as a selected example, not a recognition.

## Add data and train

1. The supplied Amrita archive is already extracted under `data/raw/amrita/sign project/`. `data/README.md` records the observed class and file counts.
2. Prepare landmarks from the class folders:

```powershell
python -m src.prepare_dataset --dataset-root "data/raw/amrita" --per-class-limit 0 --task-model models/hand_landmarker.task
python -m src.train_model
python -m src.evaluate_model
python app.py
```

By default, preparation uses eight deterministically selected videos per class, rotating across filename source groups where available; set `--per-class-limit 0` to process all videos as in the current trained model. On all 978 clips, held-out accuracy was **66.33%** and macro F1 **65.56%** over 49 classes (196 test videos, about four per class). The stratified split is video-level and may put clips from the same signer in both splits, so this is not signer-independent performance. Detailed metrics are saved in `models/metrics.json`. The live confidence is the Extra Trees forest's class vote score, not a calibrated probability; a 0.20 gate accepted 131/196 held-out clips at 75.6% accuracy in this split. The app smooths over five predictions and requires three to agree. The extractor samples 12 frames and uses two wrist-relative, scale-normalized hands (126 values/frame) so movement is represented over time; live inference uses the last 36 detected frames, sampled down to 12. Re-run app from project root after training.

## Controls and limitations

- OpenCV desktop interface: live image and landmark overlay appear when a model and MediaPipe asset are available. No model means honest DEMO MODE with explicitly selected example words. Start and stop are opening and closing the app; `q` releases the camera.
- Recognition score threshold defaults to 0.20 in `src/predictor.py`; 36 consecutive hand-detected camera frames (sampled down to 12) form the live sequence, and 3 of the last 5 accepted outputs must agree. Prediction requires hands and a trained model. This remains a limited word classifier with imperfect generalization, not a full sentence decoder.
- Speech runs on a worker thread; speech failures leave text display available. `s` repeats the most recent accepted result. Voice availability depends on Windows installed voices and audio configuration.
- Only English gloss/word labels are emitted. No grammar, facial expression, body pose, non-manual markers, two-person conversation, or continuous sentence translation is handled.
- Webcam camera index is 0 in `app.py`; change it if needed. Allow desktop camera access in Windows Privacy settings. If OpenCV opens a black screen, close other camera apps and try index 1. If MediaPipe has wheel conflicts, use a fresh virtual environment with a Python version supported by the installed MediaPipe wheel. If PowerShell blocks activation, run `Set-ExecutionPolicy -Scope Process RemoteSigned` for that terminal. pyttsx3 needs a usable Windows SAPI voice; initialization failed in this environment because no voice was available, so the app marks speech unavailable while preserving text output.

## Important files

- `app.py`: webcam loop, overlay, key controls and guaranteed camera cleanup.
- `src/dataset_loader.py`: checks INCLUDE metadata and resolves local paths.
- `src/extract_landmarks.py`: samples video frames into temporal hand features.
- `src/prepare_dataset.py`: extracts labeled sequences into a compressed NumPy file.
- `src/train_model.py`: trains the Extra Trees classifier and records held-out metrics.
- `src/evaluate_model.py`: prints the stored report.
- `src/predictor.py`: model loading, hand landmark overlay, confidence gate.
- `src/speech.py`: background offline speech worker.

## Presentation summary

The prototype demonstrates a pipeline from camera frames to hand keypoints, sequence classification, confidence-gated word display, and offline speech. It is an isolated-sign recognition project whose vocabulary and accuracy depend on the licensed dataset subset and training. A true continuous ISL-to-English translator must model sign segmentation, ISL grammar and context, and sentence-level translation; ISLTranslate is relevant research data for that distinct task.
