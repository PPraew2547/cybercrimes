import tkinter as tk
from tkinter import scrolledtext
from tkinter import messagebox

import re
import joblib
import numpy as np
from sentence_transformers import SentenceTransformer
from urllib.parse import urlparse

# =====================================================
# LOAD ARTIFACTS
# =====================================================
xgb = joblib.load("artifacts_improved/xgb_model.pkl")
tfidf = joblib.load("artifacts_improved/tfidf_improved.pkl")
pca = joblib.load("artifacts_improved/pca_improved.pkl")
centroids = joblib.load("artifacts_improved/db_centroids.pkl")
scaler = joblib.load("artifacts_improved/scaler.pkl")
sender_map = joblib.load("artifacts_improved/sender_map.pkl")

embedder = SentenceTransformer("all-mpnet-base-v2")

# =====================================================
#   PREPROCESSING + PIPELINE FUNCTIONS
# =====================================================

def clean_email_content_with_links(email_body):
    email_body = "" if email_body is None else str(email_body)

    urls = re.findall(
        r'http[s]?://(?:[a-zA-Z]|[0-9]|[$-_@.&+]|[!*\\(\\),]|(?:%[0-9a-fA-F]{2}))+',
        email_body
    )

    for i, url in enumerate(urls):
        email_body = email_body.replace(url, f"*URL_{i}*")

    email_body = re.sub(r'[^a-zA-Z0-9\s*URL_\d*]', '', email_body)
    email_body = re.sub(r'\s+', ' ', email_body).strip()

    return email_body, urls

def get_domain_from_url(url):
    try:
        return urlparse(url).netloc
    except:
        return ""

def count_special_chars(url):
    return len(re.findall(r'[@%&*#$?+!]', url))

def is_url_shortened(url):
    shorteners = ["bit.ly", "tinyurl.com", "goo.gl"]
    dom = get_domain_from_url(url)
    return 1 if any(s in dom for s in shorteners) else 0

def extract_url_features_from_list(urls):
    if len(urls) == 0:
        return [0, 0, 0, 0, 0, 0]

    suspicious_keywords = [
        'login', 'bank', 'security', 'account', 'verify', 'click',
        'verify now', 'account update', 'confirm', 'secure', 'update', 'password'
    ]

    avg_url_length = sum(len(u) for u in urls) / len(urls)
    num_special_chars = sum(count_special_chars(u) for u in urls)
    num_query_params = sum(u.count("?") for u in urls)
    has_https = sum(1 for u in urls if "https://" in u)
    has_short = sum(is_url_shortened(u) for u in urls)
    num_suspicious = sum(any(k in u for k in suspicious_keywords) for u in urls)

    return [
        avg_url_length,
        num_special_chars,
        has_short,
        num_query_params,
        has_https,
        num_suspicious
    ]

def assign_cluster(emb_vec, centroids):
    min_dist = float("inf")
    chosen = -1
    for lab, c in centroids.items():
        d = np.linalg.norm(emb_vec - c)
        if d < min_dist:
            min_dist = d
            chosen = lab
    return chosen

def compute_dist_to_centroid(emb_vec, label, centroids):
    if label == -1:
        return 0
    return float(np.linalg.norm(emb_vec - centroids[label]))

# =====================================================
#   RUN MODEL PREDICTION
# =====================================================

def run_prediction(sender, body):

    cleaned, urls = clean_email_content_with_links(body)

    domain = sender.split("@")[-1] if "@" in sender else "unknown"
    sender_id = sender_map.get(domain, -1)

    X_text = tfidf.transform([cleaned]).toarray()

    url_feats = np.array(extract_url_features_from_list(urls)).reshape(1, -1)

    emb = embedder.encode([cleaned])
    emb_pca = pca.transform(emb)

    cluster_label = assign_cluster(emb_pca[0], centroids)
    dist_to_centroid = compute_dist_to_centroid(emb_pca[0], cluster_label, centroids)

    numeric_vec = np.array([
        len(urls),
        sender_id,
        len(cleaned),
        cluster_label,
        dist_to_centroid
    ]).reshape(1, -1)

    numeric_scaled = scaler.transform(np.concatenate([url_feats, numeric_vec], axis=1))

    X_final = np.concatenate([X_text, numeric_scaled], axis=1)

    proba = xgb.predict_proba(X_final)[0][1]
    label = 1 if proba > 0.94 else 0

    return label, proba, cluster_label, dist_to_centroid


# =====================================================
# GUI WINDOW
# =====================================================

window = tk.Tk()
window.title("Zero-Day Phishing Detector")
window.geometry("680x600")
window.configure(bg="#f4f4f8")


title = tk.Label(window, text="Zero-Day Phishing Detector", font=("Arial", 20, "bold"), bg="#f4f4f8")
title.pack(pady=10)

frame = tk.Frame(window, bg="#ffffff", bd=2, relief="groove")
frame.pack(pady=10, padx=20, fill="both", expand=True)

lbl_sender = tk.Label(frame, text="Sender Email:", font=("Arial", 12), bg="white")
lbl_sender.pack(anchor="w", padx=10, pady=5)

entry_sender = tk.Entry(frame, font=("Arial", 12), width=50)
entry_sender.pack(padx=10)

lbl_body = tk.Label(frame, text="Email Body:", font=("Arial", 12), bg="white")
lbl_body.pack(anchor="w", padx=10, pady=5)

text_body = scrolledtext.ScrolledText(frame, font=("Arial", 12), height=12)
text_body.pack(padx=10, pady=5, fill="both", expand=True)

# Result area
result_label = tk.Label(window, text="", font=("Arial", 18, "bold"), bg="#f4f4f8")
result_label.pack(pady=10)

details_label = tk.Label(window, text="", font=("Arial", 12), bg="#f4f4f8")
details_label.pack(pady=5)


def on_scan():
    sender = entry_sender.get().strip()
    body = text_body.get("1.0", tk.END).strip()

    if not sender or not body:
        messagebox.showwarning("Missing Input", "Please input both sender and email body.")
        return

    label, proba, cluster_label, dist = run_prediction(sender, body)

    if label == 1:
        result_label.config(text="⚠️ PHISHING", fg="red")
    else:
        result_label.config(text="🟢 LEGITIMATE", fg="green")

    details_label.config(
        text=f"Confidence: {proba*100:.2f}%    |    Cluster: {cluster_label}    |    Distance: {dist:.4f}"
    )

    
btn_scan = tk.Button(window, text="Scan Email", font=("Arial", 14, "bold"),
                     command=on_scan, bg="#2563eb", fg="white", width=20)
btn_scan.pack(pady=10)

window.mainloop()
