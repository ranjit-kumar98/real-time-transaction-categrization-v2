# real-time-transaction-categrization-v2
# Real-Time Transaction Categorization Engine (v2)

This project is a **machine learning microservice** that classifies bank and card
transactions into categories like **Groceries, Dining, Gas & Fuel, Utilities, Paycheck** etc.

It is designed to look and behave like a real fintech ML system (Stripe / Visa / banking app).

---

## 1. Problem

Banks and card networks do **not** send clean categories with each transaction.
They send free-text descriptions like:

- `STARBUCKS COFFEE #0421`
- `UBER *TRIP 234234`
- `WHOLE FOODS MARKET #2094`
- `NETFLIX.COM`
- `BIWEEKLY PAYCHECK`

We want a model that can automatically map these descriptions to categories:

- Coffee Shops / Dining  
- Transportation  
- Groceries  
- Entertainment  
- Paycheck / Income  
- etc.

---

## 2. Data

I combined two small but realistic personal-finance datasets (about ~1000 rows total):

- Dataset A: `bank_transaction_categorization_sample.csv`  
  - Columns: `description, merchant_name, category, subcategory, ...`
- Dataset B: `personal_transactions.csv`  
  - Columns: `Date, Description, Amount, Transaction Type, Category, ...`

Then I unified them into:

`data/processed/transactions_combined_v3.csv` with:

- `text`: merchant + description (input to model)
- `category_clean`: cleaned category label

> Note: Data is small and limited to a few merchants, so the model works best on
> transaction-like text that looks similar to the training set.

---

## 3. Model

Baseline model (v3):

- Text features: **TF-IDF**, unigrams + bigrams (`max_features=15000`)
- Classifier: **LinearSVC** with **CalibratedClassifierCV** for probability estimates
- Multi-class classification over ~20 categories

Training script:

- `src/data/prepare_dataset_v3.py` – merges & cleans datasets
- `src/models/baseline_tfidf_v3.py` – trains and evaluates the model

Validation metrics (20% hold-out, stratified):

- **Accuracy:** ~0.93
- **Macro F1:** ~0.91

Because merchant names are very informative (e.g. `Starbucks`, `Uber`, `Shell`),
a classical TF-IDF + SVM model performs very well.

---

## 4. Example predictions

```python
Starbucks Coffee                 -> Dining          (conf ≈ 0.83)
Uber ride to airport             -> Transportation  (conf ≈ 0.79)
Whole Foods Market #2094         -> Groceries       (conf ≈ 0.80)
Netflix subscription Feb         -> Entertainment   (conf ≈ 0.78)
Biweekly Paycheck                -> Paycheck        (conf ≈ 0.83)
Shell gas station fuel           -> Gas & Fuel      (conf ≈ 0.50)
Power Company electricity bill   -> Utilities       (conf ≈ 0.87)
