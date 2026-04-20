import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
from xgboost import XGBClassifier
import joblib
import matplotlib.pyplot as plt
import seaborn as sns

# Load data
df = pd.read_csv("dataset/merged_ceas_nazario.csv")
X = df["body"].astype(str)
y = df["label"]

# TF-IDF
tfidf = TfidfVectorizer(max_features=5000, stop_words='english')
X_tfidf = tfidf.fit_transform(X)

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X_tfidf, y, test_size=0.2, random_state=42, stratify=y
)

# Dumb XGBoost
xgb_dumb = XGBClassifier(
    n_estimators=50,      
    max_depth=3,          
    learning_rate=0.1,    
    use_label_encoder=False,
    eval_metric='logloss',
    random_state=42
)

xgb_dumb.fit(X_train, y_train)

# Evaluation
y_pred = xgb_dumb.predict(X_test)
y_prob = xgb_dumb.predict_proba(X_test)[:,1]

print("=== RESULTS (XGBoost) ===")
print("\nConfusion Matrix:\n", confusion_matrix(y_test, y_pred))
print("\nClassification Report:\n", classification_report(y_test, y_pred))
print("\nROC-AUC Score:", roc_auc_score(y_test, y_prob))

cm = confusion_matrix(y_test, y_pred)
roc_auc = roc_auc_score(y_test, y_prob)

# Plot confusion matrix
plt.figure(figsize=(6,4))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
plt.xlabel('Predicted')
plt.ylabel('Actual')
plt.title('XG Training')

# Add ROC-AUC text on the plot
plt.text(0.5, -0.3, f'ROC-AUC: {roc_auc:.6f}', ha='center', va='center', fontsize=12, transform=plt.gca().transAxes)
# Save figure
plt.tight_layout()
plt.savefig('confusion/XG_training_confusion_matrix.png', dpi=300)
plt.close()

# Save model & tfidf
joblib.dump(xgb_dumb, "XGB_model/xgb.pkl")
joblib.dump(tfidf, "XGB_model/tfidf.pkl")
