import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
from sklearn.model_selection import train_test_split
import joblib
import os
import matplotlib.pyplot as plt
import seaborn as sns

# ============================
# 0. MAKE OUTPUT FOLDER
# ============================
os.makedirs("bayes_model", exist_ok=True)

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
# 4. MULTINOMIAL NAIVE BAYES
# ============================
nb = MultinomialNB()
nb.fit(X_train, y_train)

# ============================
# 5. EVALUATION
# ============================
y_pred = nb.predict(X_test)

# NB uses predict_proba for ROC-AUC
y_prob = nb.predict_proba(X_test)[:, 1]

print("=== RESULTS (Naive Bayes) ===")
print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

print("\nClassification Report:")
print(classification_report(y_test, y_pred, digits=4))

print("\nROC-AUC Score:", roc_auc_score(y_test, y_prob))

cm = confusion_matrix(y_test, y_pred)
roc_auc = roc_auc_score(y_test, y_prob)

plt.figure(figsize=(6,4))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
plt.xlabel('Predicted')
plt.ylabel('Actual')
plt.title('Naive Bayes Training')
plt.figtext(0.5, -0.3, f'ROC-AUC: {roc_auc:.6f}', ha='center', fontsize=12,transform=plt.gca().transAxes)
plt.savefig('Confusion/bayes_training_confusion_matrix.png', dpi=300, bbox_inches='tight')
plt.close()

# ============================
# 6. SAVE MODEL + TF-IDF
# ============================
joblib.dump(nb, "bayes_model/naive_bayes_model.pkl")
joblib.dump(tfidf, "bayes_model/tfidf.pkl")

print("\n✔ Saved model and tfidf to bayes_model/")
