Place your exported trained model artifacts in this folder:

Required for Live Inference:
1. id2label.json                 -> LabelEncoder mapping {"0": "CWE-79", ...}
2. tfidf_vectorizer.joblib       -> Fitted TF-IDF vectorizer
3. linear_svm.joblib             -> Trained Linear SVM model
4. logreg.joblib                 -> Trained Logistic Regression model
5. cysecbert/                    -> config.json, model.safetensors (or pytorch_model.bin), tokenizer files
6. distilbert/                   -> config.json, model.safetensors (or pytorch_model.bin), tokenizer files
7. gru_model.keras (or .h5)      -> Trained GRU model
8. gru_tokenizer.json            -> Keras Tokenizer JSON

Note: Even if only 1 or 2 models are present, the app will automatically run live
inference on whichever models are found here. If none are present, it runs in UI Preview Mode.
