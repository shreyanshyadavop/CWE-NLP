"""
Colab Export Helper Snippets
----------------------------
Apne respective Colab notebooks ke end mein relevant block run karein aur
downloaded files ko `cve-desk/models/` folder mein copy kar dein.
"""

# ==========================================
# 1. LABEL MAPPING (Common for all 5 models)
# ==========================================
# import json
# id2label = {int(i): str(cwe) for i, cwe in enumerate(le.classes_)}
# with open("id2label.json", "w", encoding="utf-8") as f:
#     json.dump(id2label, f, indent=2)


# ==========================================
# 2. CLASSICAL ML (TF-IDF + Linear SVM + Logistic Regression)
# ==========================================
# import joblib
# joblib.dump(tfidf, "tfidf_vectorizer.joblib")
# joblib.dump(svm_model, "linear_svm.joblib")
# joblib.dump(lr_model, "logreg.joblib")


# ==========================================
# 3. CYSECBERT (Hugging Face Trainer / PyTorch)
# ==========================================
# trainer.save_model("cysecbert")
# tokenizer.save_pretrained("cysecbert")
# # Zip karke download karein aur models/cysecbert/ mein extract karein:
# # !zip -r cysecbert.zip cysecbert/


# ==========================================
# 4. DISTILBERT (Hugging Face Trainer / PyTorch)
# ==========================================
# trainer.save_model("distilbert")
# tokenizer.save_pretrained("distilbert")
# # !zip -r distilbert.zip distilbert/


# ==========================================
# 5. GRU (TensorFlow / Keras)
# ==========================================
# model.save("gru_model.keras")
# with open("gru_tokenizer.json", "w", encoding="utf-8") as f:
#     f.write(tokenizer.to_json())
