# 🚗 Car Selling Price Predictor

A machine-learning project that predicts the **resale price of a used car** (in Lakhs ₹) using
**Linear Regression** and **Lasso Regression**, with a desktop GUI built in Tkinter.

---

## 📁 Project Structure

```
REGRESSION/
├── regression_project.py   # Main script — training, evaluation, and GUI
├── cardata.csv             # Dataset (301 used-car listings)
└── README.md               # This file
```

---

## 📊 Dataset

| Column | Type | Description |
|---|---|---|
| `Car_Name` | string | Model name (dropped before training) |
| `Year` | int | Year of manufacture |
| `Selling_Price` | float | **Target** — resale price in Lakhs |
| `Present_Price` | float | Current ex-showroom price in Lakhs |
| `Kms_Driven` | int | Total kilometres driven |
| `Fuel_Type` | string | Petrol / Diesel / CNG |
| `Seller_Type` | string | Dealer / Individual |
| `Transmission` | string | Manual / Automatic |
| `Owner` | int | Number of previous owners (0–3) |

**301 rows, no missing values.**

---

## 🔬 Methodology

### 1. Exploratory Data Analysis (EDA)

Before touching any model we first called `.info()`, `.isnull().sum()`, and
`value_counts()` on every categorical column.

**Why?**
- `.info()` confirms dtypes — crucial because sklearn estimators require numeric input.
  Spotting object columns early tells us exactly which columns need encoding.
- `.isnull().sum()` verifies there are no missing values. Had there been any, we would
  have needed an imputation step before encoding/scaling.
- `value_counts()` on each categorical column reveals class imbalance (e.g. Petrol: 239
  vs CNG: 2). This informed the fixed category order we passed to `OrdinalEncoder` and
  set expectations on how well the model can generalise for rare classes.

---

### 2. Feature Selection — Dropping `Car_Name`

```python
car_dataset.drop(['Car_Name', 'Selling_Price'], axis=1)
```

`Car_Name` was dropped because it is a **high-cardinality free-text field** (dozens of
unique model strings). Encoding it would either:
- explode dimensionality (one-hot), or
- assign arbitrary ordinal meaning (ordinal encoding).

Neither approach would produce a meaningful signal, so it was cleaner to remove it
entirely. The car's intrinsic value is already captured indirectly through
`Present_Price` (the current ex-showroom price of that model).

---

### 3. Train / Test Split

```python
train_test_split(..., test_size=0.2, random_state=2)
```

- **80 / 20 split** — standard practice for a small dataset (301 rows). Giving 80 % to
  training maximises the signal the model can learn from, while 20 % (≈60 rows) is enough
  to get a reliable estimate of generalisation error.
- **`random_state=2`** — fixes the random seed so results are fully reproducible across
  runs.
- The split is performed **before any preprocessing**. This is intentional — if we scaled
  or encoded the entire dataset first, information from the test set would leak into the
  training distribution (data leakage), giving an optimistically biased evaluation score.

---

### 4. Preprocessing — `ColumnTransformer`

```python
transformer = ColumnTransformer(
    transformers=[
        ('tnf1', OrdinalEncoder(categories=[...]), categorical_cols),
        ('tnf2', MinMaxScaler(), ['Year', 'Present_Price', 'Kms_Driven'])
    ],
    remainder='passthrough'
)
transformer.fit(x_train)          # ← fit ONLY on training data
x_train = transformer.transform(x_train)
x_test  = transformer.transform(x_test)
```

#### Why `ColumnTransformer` instead of transforming columns separately?

`ColumnTransformer` lets us apply **different transformations to different columns in a
single, pipeable step**. Doing this manually (e.g. `df['col'] = encoder.fit_transform(...)`)
is error-prone — column order can silently shift, and it is easy to accidentally
`fit_transform` the test set (leakage). `ColumnTransformer` enforces a clean,
reproducible transformation strategy.

#### Why `OrdinalEncoder` for categorical columns?

The three categorical columns (`Fuel_Type`, `Seller_Type`, `Transmission`) are
**low-cardinality** (2–3 unique values each). For linear models, both one-hot encoding
and ordinal encoding generally work, but ordinal encoding keeps the feature matrix
**dense and compact** — no extra columns are created. We explicitly pass the full ordered
category list:

```python
categories=[
    ['Petrol', 'Diesel', 'CNG'],
    ['Dealer', 'Individual'],
    ['Manual', 'Automatic']
]
```

Fixing the order manually (rather than letting the encoder infer it from the data)
ensures that the same integer is always assigned to the same category, even if a
particular category happens to be absent from the training split.

#### Why `MinMaxScaler` for numeric columns?

`Year`, `Present_Price`, and `Kms_Driven` live on **very different scales**
(e.g. Year ≈ 2003–2018, Kms_Driven ≈ 500–500 000). Linear regression finds
coefficients by minimising squared error — when features have wildly different
magnitudes, the optimisation landscape is skewed and coefficients become hard to
interpret and compare. `MinMaxScaler` compresses each column to **[0, 1]**, which:

- Puts all numeric features on an equal footing.
- Is especially helpful for Lasso, whose L1 penalty is scale-sensitive — without
  scaling, the penalty would disproportionately shrink coefficients of large-scale
  features.

#### Why `remainder='passthrough'`?

The `Owner` column (integer, already numeric, no scaling needed) is not listed in
either transformer. `remainder='passthrough'` tells `ColumnTransformer` to
**keep it as-is** rather than dropping it silently.

---

### 5. Models

#### Linear Regression

```python
lr = LinearRegression()
lr.fit(x_train, y_train)
```

Ordinary Least Squares (OLS) — finds the set of coefficients that minimise the
**sum of squared residuals**. Chosen as the baseline because it is interpretable,
fast to train on small datasets, and has no hyperparameters to tune.

#### Lasso Regression (`alpha=0.01`)

```python
ls = Lasso(alpha=0.01)
ls.fit(x_train, y_train)
```

Lasso adds an **L1 penalty** (sum of absolute coefficient values) to the OLS loss:

```
Loss = MSE + alpha × Σ|wᵢ|
```

- The L1 penalty can drive some coefficients **exactly to zero**, performing implicit
  feature selection.
- `alpha=0.01` is a small penalty — we are not expecting many features to be irrelevant,
  but we want slight regularisation to reduce variance (overfitting).
- Lasso is compared against plain Linear Regression to see whether regularisation
  actually helps on this dataset.

---

### 6. Evaluation — R² Score

```python
metrics.r2_score(y_true, y_pred)
```

R² (coefficient of determination) measures the **proportion of variance in the target
that the model explains**:

- R² = 1.0 → perfect predictions
- R² = 0.0 → model is no better than always predicting the mean
- R² < 0   → model is worse than the mean (should never happen on training data)

Both models scored **~0.88 on training and ~0.84 on test data**, indicating good fit
with no severe overfitting (the train/test gap is small).

---

### 7. Visualisations

| Plot | Purpose |
|---|---|
| **4 × Scatter (Actual vs Predicted)** | A well-fitted model should show points clustered tightly around the diagonal y = x. Deviations reveal where the model struggles (usually high-priced cars). |
| **Residual Histograms (LR vs Lasso)** | Residuals should be roughly normally distributed and centred at 0. A skewed or heavy-tailed distribution signals systematic bias. |

Each scatter plot is created with its own `plt.figure()` so they appear as **four
separate windows** rather than overlapping on the same axes.

---

### 8. Interactive Prediction GUI (Tkinter)

After all training and visualisation code runs, a desktop window is launched:

```
launch_ui()   →   root.mainloop()
```

The GUI reuses the **already-fitted** `transformer` and `lr` objects — no retraining
happens at prediction time. When the user clicks *Predict Selling Price*:

1. Input values are collected into a single-row `pd.DataFrame` with the same column
   names the `transformer` expects.
2. `transformer.transform(row)` applies the exact same encoding and scaling that was
   applied to training data.
3. `lr.predict(transformed)` returns the estimated selling price in Lakhs.

Using `transformer.transform()` (not `fit_transform()`) at inference time is critical —
it applies the statistics learned from the training data (min/max values, category
mappings) rather than computing new ones from the single input row.

---

## ▶️ How to Run

### Prerequisites

```bash
pip install pandas scikit-learn matplotlib seaborn
```

> Tkinter ships with the standard Python installer on Windows — no extra install needed.

### Run

```bash
cd D:\PYTHON\ML\REGRESSION
python regression_project.py
```

**Execution flow:**
1. Dataset is loaded and inspected.
2. Both models are trained and R² scores are printed.
3. **6 matplotlib windows** open (4 scatter plots + 1 residual histogram panel).
4. Close all plot windows → the **Tkinter prediction GUI** launches.

---

## 📈 Results Summary

| Model | Train R² | Test R² |
|---|---|---|
| Linear Regression | ~0.884 | ~0.840 |
| Lasso (α = 0.01) | ~0.883 | ~0.872 |

Both models generalise well. The small train/test gap confirms no significant
overfitting on this 301-sample dataset.
