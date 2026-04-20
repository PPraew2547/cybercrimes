import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
from sklearn.model_selection import train_test_split
import joblib
import matplotlib.pyplot as plt
import seaborn as sns

# ============================
# 1. LOAD DATA
# ============================
df = pd.read_csv("dataset/merged_ceas_nazario.csv")

X = df["body"].astype(str)
y = df["label"]

# ============================
# 2. BASIC TF-IDF
# ============================
tfidf = TfidfVectorizer(
    max_features=5000,
    stop_words="english"
)

X_tfidf = tfidf.fit_transform(X)

# ============================
# 3. TRAIN/TEST SPLIT
# ============================
X_train, X_test, y_train, y_test = train_test_split(
    X_tfidf, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# ============================
# 4. GENERIC LOGISTIC REGRESSION
# ============================
logreg = LogisticRegression(
    max_iter=500,
    n_jobs=-1,
    solver='lbfgs'
)

logreg.fit(X_train, y_train)

# ============================
# 5. EVALUATION
# ============================
y_pred = logreg.predict(X_test)
y_prob = logreg.predict_proba(X_test)[:, 1]

print("=== RESULTS (LOGISTIC REGRESSION) ===")
print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

print("\nClassification Report:")
print(classification_report(y_test, y_pred, digits=4))

print("\nROC-AUC Score:", roc_auc_score(y_test, y_prob))

cm = confusion_matrix(y_test, y_pred)
roc_auc = roc_auc_score(y_test, y_prob)

# Plot confusion matrix
plt.figure(figsize=(6,4))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
plt.xlabel('Predicted')
plt.ylabel('Actual')
plt.title('LR Training')
# Add ROC-AUC text on the plot
plt.text(0.5, -0.3, f'ROC-AUC: {roc_auc:.6f}', ha='center', va='center', fontsize=12, transform=plt.gca().transAxes)
# Save figure
plt.tight_layout()
plt.savefig('confusion/LR_training_confusion_matrix.png', dpi=300)
plt.close()
# ============================
# 6. SAVE MODEL + TF-IDF
# ============================
joblib.dump(logreg, "LR_model/logreg_model.pkl")
joblib.dump(tfidf, "LR_model/tfidf.pkl")

print("\n✔ Saved to LR_model/")
