# TenderLens: NLP-Based Healthcare Tender Opportunity Intelligence for MedTech Commercial Analytics

Individual project for **MAI 656 Natural Language Processing**, by Maryam Alblooshi.

TenderLens finds and categorises medical-technology (MedTech) sales opportunities in EU public tender notices published on TED (Tenders Electronic Daily). It compares a keyword alert, TF-IDF models (logistic regression, linear SVM, complement naive Bayes) and a fine-tuned multilingual transformer (XLM-RoBERTa).

## What the notebook does

1. Downloads healthcare notices (2023–2026) from the official [TED Search API v3](https://docs.ted.europa.eu/api/latest/search.html). Free, no API key needed.
2. Cleans the text (language selection, title-prefix removal, privacy cleaning, deduplication).
3. Labels notices by mapping buyer-assigned CPV codes to 12 MedTech categories (weak supervision).
4. Task 1, relevance: is the notice a MedTech opportunity?
5. Task 2, category: which of the 12 product categories?
6. Task 3, extraction: contract duration and estimated value, using multilingual rules.
7. Evaluates on the newest 20% of notices (temporal split), with macro-F1, a paired bootstrap, McNemar's test and per-language results, then produces commercial analytics charts.

## How to run

1. Open `TenderLens_MedTech_Tender_NLP.ipynb` in [Google Colab](https://colab.research.google.com/).
2. Choose **Runtime → Change runtime type → T4 GPU**.
3. Choose **Runtime → Run all** (about 40–60 minutes; set `FAST_MODE = True` in the config cell for a 10-minute trial).
4. Results, tables and figures are saved to `results/` and downloaded as `results.zip`.

The notebook in this repository is saved with the outputs of the run reported in the project report.

## Key results (test set: 4,397 notices, Jan–Mar 2026)

| Model | Relevance macro-F1 | Category macro-F1 |
|---|---|---|
| Keyword alert | 0.596 | – |
| TF-IDF + Logistic Regression | 0.919 | 0.565 |
| TF-IDF + Linear SVM | 0.919 | **0.585** |
| XLM-R (fine-tuned) | **0.937** | 0.567 |

## Data

Data comes from the public TED Search API: https://docs.ted.europa.eu/api/latest/search.html (Publications Office of the European Union). The notebook downloads it at run time; contact e-mails and links are removed before modelling.
