# SMS Spam Detection

Text classification project that labels SMS messages as **Spam** or **Ham (Not Spam)** using NLTK-based text preprocessing, TF-IDF vectorization, and Logistic Regression.

## Dataset

[SMS Spam Collection Dataset](https://archive.ics.uci.edu/dataset/228/sms+spam+collection) — 5,572 labeled SMS messages (4,825 ham / 747 spam).

## Approach

1. **Dataset Exploration** — class distribution, most common words in spam messages
2. **Text Preprocessing (NLTK)** — lowercasing, URL/punctuation removal, tokenization, stopword removal, lemmatization
3. **Feature Engineering** — TF-IDF vectorization (unigrams + bigrams, `sublinear_tf`, `min_df=3`)
4. **Model** — Logistic Regression (`class_weight="balanced"`, `C=15`, `solver="liblinear"`)
5. **Evaluation** — Accuracy, Precision, Recall, F1-score, Confusion Matrix

## Results

| Metric | Score |
|---|---|
| Accuracy | 98.48% |
| Precision (Spam) | 96.48% |
| Recall (Spam) | 91.95% |
| F1-score (Spam) | 94.16% |

Confusion matrix and top-spam-words chart are saved in the `outputs/` folder (`outputs/confusion_matrix.png`, `outputs/top_spam_words.png`, `outputs/class_distribution.png`).

![Confusion Matrix](outputs/confusion_matrix.png)
![Top Spam Words](outputs/top_spam_words.png)
![Class Distribution](outputs/class_distribution.png)

## How to Run

```bash
pip install -r requirements.txt
jupyter notebook SMS_Spam_Detection.ipynb
```

## Files

| File | Description |
|---|---|
| `SMS_Spam_Detection.ipynb` | Main notebook — full pipeline, already executed with outputs |
| `spam.csv` | Dataset |
| `requirements.txt` | Python dependencies |
| `outputs/class_distribution.png` | Spam vs ham class balance |
| `outputs/top_spam_words.png` | Most frequent words in spam messages |
| `outputs/confusion_matrix.png` | Model's prediction errors on the test set |
