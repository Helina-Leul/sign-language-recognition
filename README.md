```
src/        scripts and the Gradio app
data/       split.csv and keypoints.npz (raw videos are ignored)
models/     Random Forest, GRU, MediaPipe hand model
results/    metrics_rf.json, confusion_rf_test.png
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
python src\make_split.py          # build data/split.csv
python src\extract_keypoints.py   # build data/keypoints.npz (needs raw videos)
python src\train_rf.py            # train Random Forest -> models/rf_baseline.joblib
python src\evaluate_rf.py         # test metrics -> results/metrics_rf.json
python src\train_gru.py           # train GRU baseline (comparison)
python src\report_numbers.py      # print report numbers
python src\best_clips.py          # list clean test clips for the demo
python src\app.py                 # start the app at http://127.0.0.1:7860
```

The app has two tabs: **Upload video** and **Live webcam**. Press **Stop camera** before you switch tabs or stop the app.

## Limitations

- Words only, no sentence translation.
- Only 15 words from LSA64.
- Training videos show gloves. Webcam videos show bare hands. Accuracy drops on webcam.
- Weak words: 50 Accept (recall 0.50), 28 Where (0.70), 59 Buy (0.73).
- Light and background change the confidence. Dim light gives lower confidence.
- 13 clips have no detected hand.

## Ethics and citation

- Signs are from Argentinian Sign Language. People who use it are the first users. This tool is a class project, not a product for deaf people.
- The dataset is CC BY-NC-SA 4.0. Do not use it commercially. Keep the same license for derived data.

If you use this dataset, cite:

> Ronchetti, F., Quiroga, F., Estrebou, C., Lanzarini, L., & Rosete, A. (2016). LSA64: An Argentinian Sign Language Dataset. XXII Congreso Argentino de Ciencias de la Computación (CACIC 2016), 794-803.
