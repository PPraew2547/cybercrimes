# Zero-Day-Resistant Phishing Email Detector  
### Using XGBoost + DBSCAN Clustering

This project implements a machine-learning phishing detection system using a hybrid approach:
- **XGBoost** for supervised classification  
- **DBSCAN** for semantic-aware clustering to help with zero-day generalization  
- Feature extraction from the *full email body*
- for comparision we also have create a generic demo of naive bayes and logistic regression 
---
## Dataset
The system was tested on multiple datasets: CEAS_08 + Nazario > Shuffle > divided by 2 > test and train dataset
Both datasets contain email content and labels, and share matching column structures.
---
## Features Extracted
The preprocessing script handles:
- Raw email text parsing  
- HTML stripping  
- Tokenization with NLTK  
- TF-IDF vectorization  
- URL feature extraction (e.g., domain, path, entropy)  
- Numeric + semantic metadata  
---
## Model Pipeline
1. **Load and clean datasets**  
2. **Extract features** using TF-IDF and custom metadata  
3. **Apply DBSCAN** to form cluster labels  
4. **Train XGBoost classifier**  
5. **Evaluate** using accuracy, confusion matrix, ROC-AUC  
6. **Export model** for future real-world testing
---
### Saved Artifacts and Their Purpose
During training, the following 7 artifacts are saved so the model can be used on new datasets.

1. **ceas08_xgb_model.pkl** — XGBoost Model: The main trained classifier. Predicts phishing vs ham.
2. **ceas08_vectorizer.pkl** — TF-IDF Vectorizer: Converts cleaned email text into numerical TF‑IDF vectors. Must be identical between training and testing.
3. **ceas08_scaler.pkl** — StandardScaler: Normalizes numeric features (URL stats, body length, centroid distance) to match training scale.
4. **ceas08_pca.pkl** — PCA Model: Reduces semantic embedding dimensions (typically to 20). Ensures test data maps to the same embedding space.
5. **ceas08_dbscan.pkl** — DBSCAN Model: Semantic clustering model used to create clusters. Stored for reproducibility and inspection.
6. **ceas08_sender_map.pkl** — Sender Domain Mapping: Maps sender email domains to numeric IDs so that the model sees them in the same encoded format.
7. **ceas08_dbscan_centroids.pkl** — Cluster Centroids: DBSCAN cannot predict new cluster labels, so cluster centroids are saved to assign new emails to the nearest cluster

These features help generalize to zero‑day (unknown) phishing styles.
---
## Why DBSCAN Matters
DBSCAN provides:
- Density-based clustering  
- Ability to label unusual or unseen patterns as “noise”  
- Added protection against **zero-day phishing emails**, which may not match known training patterns

---

## Running the Project

### download the "Hybrid_model.ipynb" and execute.
### All 3 baseline AI models are within AI_trainer folder

### 1. Install requirements:
```bash
pip install -r requirements.txt


