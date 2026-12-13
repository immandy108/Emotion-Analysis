# Emotion Analysis — Text Classification with XGBoost & Random Forest

This repository contains two text-based emotion classification pipelines trained on `combined_emotion.csv` (422,746 labeled sentences across 6 emotion classes), along with their Jupyter notebooks and exported `.pkl` model artifacts.

---

## Project Structure

```text
emotion_analysis/
├── combined_emotion.csv          # Dataset (422,746 sentences, 6 emotion labels)
├── xgboost.ipynb                 # Training & evaluation notebook for XGBoost
├── xgboost_model.pkl             # Trained XGBoost classifier (~1.52 MB)
├── count_vectorizer.pkl          # Fitted CountVectorizer (20,000 unigram/bigram features)
├── label_encoder.pkl             # Fitted LabelEncoder for the 6 emotion classes
└── rf_model/
    ├── rf.ipynb                  # Training & evaluation notebook for Random Forest
    ├── random_forest_model.pkl   # Saved Random Forest pickle (see note below)
    ├── tfidf_vectorizer.pkl      # Fitted TfidfVectorizer (20,000 unigram/bigram features)
    └── label_encoder.pkl         # Copy of the fitted LabelEncoder
```

---

## Dataset Overview (`combined_emotion.csv`)

The dataset has two columns (`sentence` and `emotion`) with **422,746** rows, **393,822** unique sentences, and no missing values.

| Emotion | Sample Count | Share | Encoded Label |
| --- | ---: | ---: | :---: |
| `joy` | 143,067 | ~33.8% | `2` |
| `sad` | 121,187 | ~28.7% | `4` |
| `anger` | 59,317 | ~14.0% | `0` |
| `fear` | 49,649 | ~11.7% | `1` |
| `love` | 34,554 | ~8.2% | `3` |
| `suprise` | 14,972 | ~3.5% | `5` |

> **Note:** The label `suprise` is spelled without the first `r` in the source CSV and in both `label_encoder.pkl` files. Keep that spelling in mind if you map labels downstream.

### Text Preprocessing

Both notebooks apply the same `clean_text` helper before vectorization:
- Lowercases all text
- Strips URLs (`http...` / `www...`)
- Removes HTML tags (`<.*?>`)
- Collapses extra whitespace

---

## Notebooks (`.ipynb`)

### 1. `xgboost.ipynb` — XGBoost + Bag of Words (`CountVectorizer`)

This notebook builds a complete multi-class emotion classifier from scratch in Google Colab:

1. **EDA & Visualization:** Checks dataset shape, nulls, and class balance with a count plot and pie chart.
2. **Encoding & Cleaning:** Fits `LabelEncoder` on `emotion` and cleans `sentence` with `clean_text`.
3. **Train/Test Split:** Stratified **70/30** split (`random_state=42`) yielding **295,922** training samples and **126,824** test samples.
4. **Feature Extraction:** `CountVectorizer(max_features=20000, ngram_range=(1, 2), dtype='int32')` fit on `X_train` and applied to `X_test`.
5. **Model Training:** `XGBClassifier` (`objective='multi:softprob'`, 6 classes).
6. **Evaluation:** Confusion matrix heatmap, per-class precision/recall/F1 bar chart, and train vs. test accuracy comparison.
7. **Export:** Saves `count_vectorizer.pkl`, `xgboost_model.pkl`, and `label_encoder.pkl`.

**Recorded Results (`xgboost.ipynb`):**
- **Training Accuracy:** `91.29%` (`0.9129`)
- **Testing Accuracy:** `90.14%` (`0.9014`)
- **Macro Precision:** `85.33%` (`0.8533`)
- **Macro Recall:** `89.82%` (`0.8982`)
- **Macro F1-Score:** `87.19%` (`0.8719`)

---

### 2. `rf_model/rf.ipynb` — Random Forest + TF-IDF (`TfidfVectorizer`)

This notebook experiments with a Random Forest pipeline using TF-IDF features:

1. **EDA & Cleaning:** Loads `combined_emotion.csv`, plots class distributions, and cleans text with `clean_text`.
2. **Label Loading:** Reuses the saved `label_encoder.pkl` to transform `emotion`.
3. **Feature Extraction:** `TfidfVectorizer(max_features=20000, ngram_range=(1, 2), dtype=np.float32)` fit on the cleaned sentences.
4. **Train/Test Split:** Stratified **80/20** split (`random_state=42`).
5. **Model & Tuning Setup:** Initializes `RandomForestClassifier` (with a commented-out `RandomizedSearchCV` block for tuning `n_estimators`, `max_depth`, `min_samples_split`, `min_samples_leaf`, `max_features`, and `class_weight`).
6. **Evaluation & Export:** Prints weighted train/test metrics and classification reports, then pickles the model, vectorizer, and label encoder into `rf_model/`.

**Things to check before re-running `rf.ipynb`:**
- **Google Drive paths:** Both notebooks currently read from `/content/drive/MyDrive/emotion_analysis/...`. Update those paths to local relative paths (e.g., `combined_emotion.csv`) if running locally outside Google Colab.
- **Unfinished / mismatched cells in `rf.ipynb`:**
  - Cell 16 has a typo in the parameter name (`n_estimator=10` instead of `n_estimators=10`).
  - Cell 20 saves predictions to `X_train_pred` and `X_test_pred`, whereas the metric cells (Cells 23–24) expect `y_train_pred` and `y_test_pred`.
  - In `rf_model/random_forest_model.pkl`, the pickled `RandomForestClassifier` is only **982 bytes** and has an empty `estimators_` list (`[]`), so it does not contain trained decision trees. Re-run `rf.ipynb` (fixing the variable/parameter typos above) to generate a usable Random Forest pickle.

---

## Saved Model & Artifact Files (`.pkl`)

All scikit-learn artifacts in this repo were serialized with **scikit-learn `1.6.1`** (pickle protocol 4). Using a matching environment avoids unpickling warnings or compatibility issues.

| File | Object Type | Size | Role | Status |
| --- | --- | ---: | --- | --- |
| `xgboost_model.pkl` | `xgboost.XGBClassifier` | 1.52 MB | Multi-class emotion classifier (20,000 features, 6 classes) | Ready for inference |
| `count_vectorizer.pkl` | `sklearn.feature_extraction.text.CountVectorizer` | 617 KB | Unigram + bigram vectorizer (20,000 vocab) for XGBoost | Ready for inference |
| `label_encoder.pkl` | `sklearn.preprocessing.LabelEncoder` | 287 B | Maps class IDs `0–5` back to emotion names | Ready for inference |
| `rf_model/tfidf_vectorizer.pkl` | `sklearn.feature_extraction.text.TfidfVectorizer` | 697 KB | Unigram + bigram TF-IDF vectorizer (20,000 vocab) | Ready for inference |
| `rf_model/label_encoder.pkl` | `sklearn.preprocessing.LabelEncoder` | 287 B | Copy of the 6-class label encoder | Ready for inference |
| `rf_model/random_forest_model.pkl` | `sklearn.ensemble.RandomForestClassifier` | 982 B | Random Forest estimator | Empty `estimators_` — needs retraining in `rf.ipynb` |

---

## Quick Start: Running Inference

### Environment Setup

```bash
pip install numpy pandas scikit-learn==1.6.1 xgboost matplotlib seaborn
```

### Predicting Emotions with the XGBoost Pipeline

```python
import pickle
import re

def clean_text(text: str) -> str:
    text = str(text).lower()
    text = re.sub(r"http\S+|www\S+", "", text)
    text = re.sub(r"<.*?>", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text

with open("count_vectorizer.pkl", "rb") as f:
    cv = pickle.load(f)

with open("xgboost_model.pkl", "rb") as f:
    xgb_model = pickle.load(f)

with open("label_encoder.pkl", "rb") as f:
    le = pickle.load(f)

samples = [
    "i just feel really helpless and heavy hearted",
    "ive been smiling all morning after getting the good news",
]

cleaned = [clean_text(s) for s in samples]
features = cv.transform(cleaned)
preds = xgb_model.predict(features)
emotions = le.inverse_transform(preds)

for text, emotion in zip(samples, emotions):
    print(f"{emotion:>8} | {text}")
```

### Predicting with the Random Forest Pipeline (after retraining `rf.ipynb`)

Swap `count_vectorizer.pkl` and `xgboost_model.pkl` for `rf_model/tfidf_vectorizer.pkl`, `rf_model/random_forest_model.pkl`, and `rf_model/label_encoder.pkl` using the same `clean_text` preprocessing function.
