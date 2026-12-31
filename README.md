documentation.ipynb   analysis notebook (data checks, plots, result tables)

# Sign Language Word Recognition

Recognize 15 isolated signs from LSA64. The app uses hand landmarks (MediaPipe) and a Random Forest. A GRU model is trained for comparison.

## Files

```
src/        scripts and the Gradio app
data/       split.csv and keypoints.npz (raw videos are ignored)
models/     Random Forest, GRU, MediaPipe hand model
results/    metrics_rf.json, metrics_gru.json, confusion_rf_test.png
```

## Setup

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Download the MediaPipe Hand Landmarker model and save it as `models/hand_landmarker.task`.

## Run

```powershell
python src\make_split.py              # build data/split.csv
python src\extract_keypoints.py all   # build data/keypoints.npz (needs raw videos)
python src\train_rf.py                # train Random Forest -> models/rf_baseline.joblib
python src\evaluate_rf.py             # test metrics -> results/metrics_rf.json
python src\train_gru.py               # train GRU baseline (comparison) -> results/metrics_gru.json
python src\report_numbers.py          # print report numbers
python src\best_clips.py              # list clean test clips for the demo
python src\app.py                     # start the app at http://127.0.0.1:7860
```

The app has two tabs: **Upload video** and **Live webcam**. Press **Stop camera** before you switch tabs or stop the app.

## Notebook

`documentation.ipynb` shows the data checks, plots and result tables.

```powershell
pip install notebook
python -m notebook

## Results

- Random Forest: test accuracy 0.887 on all 150 test clips (15 words, test signers 009 and 010). Macro F1 0.885.
- GRU: test accuracy 0.760, macro F1 0.753. Comparison only. The app uses the Random Forest.
- The app shows a word only if confidence is >= 0.50 and at least 10% of frames have a hand. Both limits were set on validation data only.
- App rule at 0.50 on the 150 test clips: accepted 71.3% (107 of 150), accuracy among accepted 0.991 (106 of 107), correct accepted / all 0.707 (106 of 150).
- Validation (75 supported clips) at 0.50: kept 64.0% (48 of 75), accuracy among kept 0.958 (46 of 48), correct kept / all 0.613 (46 of 75). All 5 Patience validation clips are rejected.

## Limitations

- Words only, no sentence translation.
- Only 15 words from LSA64.
- Training videos show gloves. Webcam videos show bare hands. Accuracy drops on webcam.
- Live webcam is not tested at scale. In one webcam test (about 79 s), 57 Dance and 36 Music were recognized correctly. A part with no hand got top confidence 0.52; it now shows "No clear sign" because the hand rule rejects it.
- Weak words: 50 Accept (recall 0.50), 28 Where (0.70), 59 Buy (recall 0.80, F1 0.73).
- Light and background change the confidence. Dim light gives lower confidence.
- 13 clips have no detected hand.

## Ethics and citation

- Signs are from Argentinian Sign Language. People who use it are the first users. This tool is a class project, not a product for deaf people.
- The dataset is CC BY-NC-SA 4.0. Do not use it commercially. Keep the same license for derived data.

If you use this dataset, cite:

> Ronchetti, F., Quiroga, F., Estrebou, C., Lanzarini, L., & Rosete, A. (2016). LSA64: An Argentinian Sign Language Dataset. XXII Congreso Argentino de Ciencias de la Computación (CACIC 2016), 794-803.
