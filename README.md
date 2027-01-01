# Peugeot 206 Detector

A beginner-friendly deep learning project that classifies car photos as **Peugeot 206** or **other**, using a **from-scratch CNN** (no pretrained MobileNet / ImageNet weights) and a simple **Streamlit** web app.

Training images are collected from [bama.ir](https://bama.ir) listing photos via the included scrapers.

---


## Screenshots

| Start page | Peugeot 206 detected | Other car detected |
|------------|----------------------|--------------------|
| ![Start page](docs/screenshots/01-home.png) | ![Peugeot 206 prediction](docs/screenshots/02-peugeot-206-prediction.png) | ![Other car prediction](docs/screenshots/03-other-car-prediction.png) |

The sample photos come from Wikimedia Commons.

---

## Features

- Scrape Peugeot 206 and other common Iranian car images from Bama
- Train a small custom CNN with data augmentation, early stopping, and learning-rate scheduling
- Upload a photo in Streamlit and get class probabilities

---

## Project layout

```text
app/                 Streamlit UI (upload + predict)
scrapers/            Bama API scrapers
  scrape.py          Peugeot 206 images → images/peugeot_206/
  scrape_other.py    Other cars → images/other/
training/
  train.py           Load images, train CNN, save model + plots
models/
  peugeot_206_model.keras   Trained model (included)
outputs/             Accuracy / loss / confusion-matrix plots
requirements.txt     Python dependencies
```

---

## Model summary

| Item | Value |
|------|--------|
| Task | Binary classification (`other` / `peugeot_206`) |
| Input | RGB image, resized to **128×128**, normalized `/255` |
| Architecture | Conv blocks + BatchNorm + Dropout + **GlobalAveragePooling** + Dense |
| Approx. test accuracy | **~79%** (best checkpoint ~84% train / ~83% val) |
| Framework | TensorFlow / Keras 2.10 |

Training uses mild geometric augmentation, `ReduceLROnPlateau`, and saves the best validation-accuracy weights.

Example plots after training:

- `outputs/accuracy.png`
- `outputs/history.png`
- `outputs/confusion_matrix.png`

---

## Requirements

- Python 3.10+
- Git

---

## Setup

Linux / macOS:

```bash
python3 -m venv venv
source venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Windows (PowerShell):

```powershell
python -m venv venv
.\venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

---

## 1) Scrape images

Create folders and run scrapers (writes into `images/`):

```powershell
mkdir images\peugeot_206, images\other -Force
python scrapers\scrape.py
python scrapers\scrape_other.py
```

Notes:

- Scrapers call Bama’s public search/detail APIs and download listing photos.
- Be polite with rate limits; you can stop early once you have enough samples.
- Corrupt images are skipped automatically during training.
- The `images/` folder is **not** committed (keeps the repo small). Re-scrape or use your own photos before training.

---

## 2) Train

```powershell
python training\train.py
```

This will:

1. Load `images/other` and `images/peugeot_206`
2. Train/validate/test split
3. Fit the CNN with augmentation
4. Save the best model to `models/peugeot_206_model.keras`
5. Write plots under `outputs/`

---

## 3) Run the app

```bash
streamlit run app/app.py
```

Open the local URL shown in the terminal (usually **http://localhost:8501**), upload a car photo, and view the prediction.

A pretrained `models/peugeot_206_model.keras` is included so you can try the app without scraping/training first.

---

## Labels

| Index | Class |
|------:|-------|
| 0 | `other` |
| 1 | `peugeot_206` |

---

## Tips / limitations

- Listing photos of similar hatchbacks/sedans can be hard for a small CNN; ~80% test accuracy is a realistic baseline without transfer learning.
- For better results: more diverse data, stronger cleaning of mislabeled listings, or longer training with careful early stopping.

---

## License

MIT — see [LICENSE](LICENSE).

## Author

**Mmrzjavv**
