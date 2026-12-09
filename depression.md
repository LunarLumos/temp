# Depression Level Prediction: Kaggle notebook, cell by cell

**কীভাবে ব্যবহার করবে:** Kaggle-এ নতুন notebook খোলো। ডান পাশে **Add Input** থেকে এই dataset যোগ করো:
https://www.kaggle.com/datasets/332cdf7082d17db9e07e2c3f79e7078007c1dc1d1f9b7531860535a185f18e2a
তারপর নিচের প্রতিটা cell ক্রম অনুযায়ী কপি করো। `[Markdown]` লেখা cell-গুলো markdown cell, `[Code]` লেখাগুলো code cell।
Dataset-এর folder-এর নাম আমার জানা নেই, তাই Cell 5 নিজেই `/kaggle/input`-এর ভেতরে file-টা খুঁজে নেবে।

---

### Cell 1 [Markdown]
```markdown
# Depression Level Prediction of University Students

**Course:** CIS313L - Artificial Intelligence Lab (Lab Final, Fall 2026)

**Name:** A. Islam (Aadil)

**Student ID:** 242-16-025

**Dataset:** Depressive Symptoms of University Students (Kaggle)
```

### Cell 2 [Markdown]
```markdown
# 1. Problem Understanding

**Goal:** Predict the depression level of a university student from their answers to a survey.

**Input features:** age, gender, academic year, department, answers to 20 questions (q1 to q20, each 0 to 3) and the main source of stress (q21).

**Target:** `depression_level` with 4 classes: Minimal or No, Mild, Moderate and Severe.

**Problem type:** Supervised learning, multi-class classification.
```

### Cell 3 [Markdown]
```markdown
# 2. Import Libraries
```

### Cell 4 [Code]
```python
import os

# Data handling
import numpy as np
import pandas as pd

# Charts
import matplotlib.pyplot as plt
import seaborn as sns

# Machine learning
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, confusion_matrix, classification_report)
```

### Cell 5 [Code]
```python
# Find the csv file inside /kaggle/input
for folder, subfolders, files in os.walk("/kaggle/input"):
    if "DepressiveSympton.csv" in files:
        data_path = os.path.join(folder, "DepressiveSympton.csv")

print("Reading:", data_path)
df = pd.read_csv(data_path)

df.head()
```

### Cell 6 [Markdown]
```markdown
# 3. Dataset Exploration

### Dataset shape
```

### Cell 7 [Code]
```python
rows, columns = df.shape

print("Rows   :", rows)
print("Columns:", columns)
```

### Cell 8 [Markdown]
```markdown
### Data types
```

### Cell 9 [Code]
```python
df.info()
```

### Cell 10 [Markdown]
```markdown
### Summary statistics
```

### Cell 11 [Code]
```python
df.describe().round(2)
```

### Cell 12 [Markdown]
```markdown
Now I see the text columns.
```

### Cell 13 [Code]
```python
# Number of students in each category
text_cols = ["gender", "academic_year", "department", "q21"]

for col in text_cols:
    print(df[col].value_counts())
    print()
```

### Cell 14 [Markdown]
```markdown
### Class distribution
```

### Cell 15 [Code]
```python
# Number and percentage of students in each class
class_order = ["Minimal or No Depression", "Mild Depression",
               "Moderate Depression", "Severe Depression"]

class_counts = df["depression_level"].value_counts().reindex(class_order)
class_percent = (class_counts / len(df) * 100).round(1)

pd.DataFrame({"Students": class_counts, "Percent": class_percent})
```

### Cell 16 [Code]
```python
sns.countplot(data=df, x="depression_level", order=class_order)
plt.title("Class distribution of the target")
plt.xlabel("Depression level")
plt.ylabel("Number of students")
plt.xticks(rotation=15)
plt.show()
```

### Cell 17 [Markdown]
```markdown
Moderate is the largest class and Minimal is the smallest (only about 4%). The classes are not balanced, so I will also use the macro F1-score, not only accuracy.
```

### Cell 18 [Markdown]
```markdown
# 4. Data Cleaning and Preprocessing

## 4.1 Missing values and duplicates
```

### Cell 19 [Code]
```python
print("Missing values in each column:")
print(df.isnull().sum())
print()
print("Duplicate rows:", df.duplicated().sum())
```

### Cell 20 [Code]
```python
# Remove duplicate rows (if any)
df = df.drop_duplicates()
print("Shape:", df.shape)
```

### Cell 21 [Markdown]
```markdown
## 4.2 Check the total score (data leakage)

I think `ces_d_total` is the sum of q1 to q20. I check it.
```

### Cell 22 [Code]
```python
question_cols = [f"q{i}" for i in range(1, 21)]

question_sum = df[question_cols].sum(axis=1)
print("ces_d_total equals the sum of q1 to q20:", (question_sum == df["ces_d_total"]).all())
```

### Cell 23 [Code]
```python
# Range of the total score in each class
df.groupby("depression_level")["ces_d_total"].agg(["min", "max"]).reindex(class_order)
```

### Cell 24 [Markdown]
```markdown
`ces_d_total` is the sum of q1 to q20, and the depression level is made directly from it:
0-15 Minimal, 16-23 Mild, 24-31 Moderate, 32+ Severe.

If I keep `ces_d_total`, the model only needs to copy this rule and gets almost 100% accuracy. This is **data leakage**. So I drop `ces_d_total`.
```

### Cell 25 [Code]
```python
df = df.drop(columns=["ces_d_total"])
print("Shape after dropping ces_d_total:", df.shape)
```

### Cell 26 [Markdown]
```markdown
## 4.3 Detect outliers
```

### Cell 27 [Code]
```python
sns.boxplot(y=df["age"])
plt.title("Age")
plt.show()

q1 = df["age"].quantile(0.25)
q3 = df["age"].quantile(0.75)
iqr = q3 - q1
lower = q1 - 1.5 * iqr
upper = q3 + 1.5 * iqr

is_outlier = (df["age"] < lower) | (df["age"] > upper)
print(f"Age: range {lower} to {upper}, outliers = {is_outlier.sum()}")
```

### Cell 28 [Markdown]
```markdown
All ages are between 18 and 26, which is normal for university students, so I keep them. The answers q1 to q20 can only be 0, 1, 2 or 3, so they have no outliers.
```

### Cell 29 [Markdown]
```markdown
# 5. Exploratory Data Analysis

## 5.1 Depression level by group
```

### Cell 30 [Code]
```python
# Percentage of each depression level inside each group
for col in ["gender", "academic_year"]:
    table = pd.crosstab(df[col], df["depression_level"], normalize="index") * 100
    print(table[class_order].round(1))
    print()
```

### Cell 31 [Code]
```python
fig, axes = plt.subplots(1, 2, figsize=(16, 5))

sns.countplot(data=df, x="gender", hue="depression_level", hue_order=class_order, ax=axes[0])
axes[0].set_title("Gender vs depression level")

sns.countplot(data=df, x="academic_year", hue="depression_level", hue_order=class_order,
              order=["1st Year", "2nd Year", "3rd Year", "4th Year"], ax=axes[1])
axes[1].set_title("Academic year vs depression level")

plt.tight_layout()
plt.show()
```

### Cell 32 [Code]
```python
# Main source of stress
plt.figure(figsize=(10, 5))
sns.countplot(data=df, y="q21", order=df["q21"].value_counts().index)
plt.title("Main source of stress (q21)")
plt.xlabel("Number of students")
plt.ylabel("")
plt.show()
```

### Cell 33 [Markdown]
```markdown
## 5.2 Correlation matrix
```

### Cell 34 [Code]
```python
# Target as a number in order: 0 = Minimal, 1 = Mild, 2 = Moderate, 3 = Severe
level_map = {"Minimal or No Depression": 0, "Mild Depression": 1,
             "Moderate Depression": 2, "Severe Depression": 3}
df["level_code"] = df["depression_level"].map(level_map)

corr_matrix = df[["age"] + question_cols + ["level_code"]].corr()

plt.figure(figsize=(14, 11))
sns.heatmap(corr_matrix, annot=True, fmt=".1f", cmap="coolwarm", vmin=-1, vmax=1)
plt.title("Correlation matrix")
plt.show()
```

### Cell 35 [Code]
```python
# Correlation of each feature with the target
corr_matrix["level_code"].drop("level_code").sort_values(ascending=False).round(3)
```

### Cell 36 [Markdown]
```markdown
**Findings:** (write here after you run the cells: which questions have the highest correlation, which groups have more severe depression, and the most common stress source.)
```

### Cell 37 [Markdown]
```markdown
# 6. Encode Categorical Variables

- `gender`: one-hot (3 values, no order)
- `academic_year`: 1, 2, 3, 4 (it has an order)
- `department` and `q21`: one-hot (no order)
- Target: already in `level_code` (0 to 3)
```

### Cell 38 [Code]
```python
df_encoded = df.copy()

# Academic year has an order, so I use numbers
year_map = {"1st Year": 1, "2nd Year": 2, "3rd Year": 3, "4th Year": 4}
df_encoded["academic_year"] = df_encoded["academic_year"].map(year_map)

# Columns without order -> one-hot encoding
df_encoded = pd.get_dummies(df_encoded, columns=["gender", "department", "q21"], dtype=int)

# Drop the text target (I keep level_code)
df_encoded = df_encoded.drop(columns=["depression_level"])

print("Shape after encoding:", df_encoded.shape)
df_encoded.head()
```

### Cell 39 [Markdown]
```markdown
# 7. Train and Test Split
```

### Cell 40 [Code]
```python
X = df_encoded.drop(columns=["level_code"])
y = df_encoded["level_code"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y)

print("Training set:", X_train.shape)
print("Testing set :", X_test.shape)
```

### Cell 41 [Markdown]
```markdown
`stratify=y` keeps the same share of each class in both sets. This is important because the Minimal class is small.

I fit the scaler only on the training set, so no test information leaks into training.
```

### Cell 42 [Code]
```python
scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)   # learn from the training set
X_test_scaled = scaler.transform(X_test)         # use the same scaler on the test set
```

### Cell 43 [Markdown]
```markdown
# 8. Build the Models
```

### Cell 44 [Code]
```python
models = {
    "Logistic Regression": LogisticRegression(max_iter=1000),
    "KNN": KNeighborsClassifier(n_neighbors=5),
    "Decision Tree": DecisionTreeClassifier(max_depth=6, random_state=42),
    "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42),
}

for name, model in models.items():
    model.fit(X_train_scaled, y_train)
    print(name, "is trained")
```

### Cell 45 [Markdown]
```markdown
# 9. Model Evaluation

The data has 4 classes, so I use `average="macro"`. It gives every class the same weight, so the small Minimal class is not ignored.
```

### Cell 46 [Code]
```python
results = []
predictions = {}

for name, model in models.items():
    y_pred = model.predict(X_test_scaled)
    predictions[name] = y_pred

    results.append({
        "Model": name,
        "Train accuracy": model.score(X_train_scaled, y_train),
        "Test accuracy": accuracy_score(y_test, y_pred),
        "Precision": precision_score(y_test, y_pred, average="macro"),
        "Recall": recall_score(y_test, y_pred, average="macro"),
        "F1-score": f1_score(y_test, y_pred, average="macro"),
    })

results_df = pd.DataFrame(results).set_index("Model").round(3)
results_df
```

### Cell 47 [Code]
```python
results_df[["Test accuracy", "Precision", "Recall", "F1-score"]].plot(kind="bar", figsize=(11, 5))
plt.title("Model comparison on the test set")
plt.ylabel("Score")
plt.ylim(0, 1.05)
plt.xticks(rotation=0)
plt.legend(loc="lower right")
plt.show()
```

### Cell 48 [Markdown]
```markdown
## 9.1 Best model
```

### Cell 49 [Code]
```python
best_model_name = results_df["F1-score"].idxmax()
best_pred = predictions[best_model_name]

print("Best model based on macro F1-score:", best_model_name)
print()
print(classification_report(y_test, best_pred, target_names=class_order))
```

### Cell 50 [Code]
```python
cm = confusion_matrix(y_test, best_pred)

short_names = ["Minimal", "Mild", "Moderate", "Severe"]

plt.figure(figsize=(7, 5))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=short_names, yticklabels=short_names)
plt.title(f"Confusion matrix - {best_model_name}")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.show()
```

### Cell 51 [Markdown]
```markdown
## 9.2 Cross-validation

One split can be lucky, so I also use 5-fold cross-validation on the training set.
```

### Cell 52 [Code]
```python
cv_results = []

for name, model in models.items():
    scores = cross_val_score(model, X_train_scaled, y_train, cv=5, scoring="f1_macro")
    cv_results.append({"Model": name, "CV mean F1": scores.mean(), "CV std": scores.std()})

pd.DataFrame(cv_results).set_index("Model").round(3)
```

### Cell 53 [Markdown]
```markdown
## 9.3 Feature importance (Random Forest)
```

### Cell 54 [Code]
```python
importance = pd.Series(models["Random Forest"].feature_importances_, index=X.columns)
top_15 = importance.sort_values(ascending=False).head(15)

plt.figure(figsize=(8, 6))
sns.barplot(x=top_15.values, y=top_15.index, color="seagreen")
plt.title("Top 15 important features (Random Forest)")
plt.xlabel("Importance")
plt.show()
```

### Cell 55 [Markdown]
```markdown
# 10. Extra: Can we predict without the survey answers?

The level is made from q1 to q20, so a model that sees them can learn the sum. Here I check how well a model works with only age, gender, year, department and stress source.
```

### Cell 56 [Code]
```python
X_small = X.drop(columns=question_cols)

Xs_train, Xs_test, ys_train, ys_test = train_test_split(
    X_small, y, test_size=0.2, random_state=42, stratify=y)

rf_small = RandomForestClassifier(n_estimators=100, random_state=42)
rf_small.fit(Xs_train, ys_train)
ys_pred = rf_small.predict(Xs_test)

print("Accuracy without q1-q20:", round(accuracy_score(ys_test, ys_pred), 3))
print("Macro F1 without q1-q20:", round(f1_score(ys_test, ys_pred, average="macro"), 3))
```

### Cell 57 [Markdown]
```markdown
# 11. Conclusion

(write here after you run the notebook)

- Best model and its accuracy and macro F1-score:
- Which class is hardest to predict and why:
- Most important questions:
- Result without q1-q20:
- Limitations: small Minimal class, survey answers are self-reported, the level comes from a fixed score rule.
```

---

## Viva-র জন্য মনে রাখো (বাংলায়)

- **কেন `ces_d_total` বাদ দিলে?** এটা q1–q20-এর যোগফল, আর level সরাসরি এর থেকেই বানানো। রাখলে model শুধু নিয়মটা কপি করবে। এটা data leakage।
- **Accuracy অনেক বেশি এলে কী বলবে?** q1–q20 থেকে model যোগফলটা প্রায় শিখে ফেলে, তাই accuracy বেশি। Cell 56-এ প্রশ্নের উত্তর বাদ দিয়ে দেখিয়েছি, তখন কতটা কমে।
- **`average="macro"` কেন?** Class ৪টা আর balanced না। Macro প্রতিটা class-কে সমান গুরুত্ব দেয়, তাই ছোট Minimal class হারিয়ে যায় না।
- **Academic year কেন 1–4, কিন্তু department কেন one-hot?** Year-এর একটা ক্রম আছে (1st < 4th)। Department-এর কোনো ক্রম নেই।
- **Scaler কেন শুধু train-এ fit?** Test-এর তথ্য যাতে training-এ না ঢোকে (data leakage)।

### আমি চালিয়ে যা পেয়েছি (সংখ্যা Kaggle-এও একই আসা উচিত)
| Model | Test accuracy | Macro F1 |
|---|---|---|
| Logistic Regression | 0.987 | 0.965 |
| Random Forest | 0.749 | 0.703 (train 1.000, overfit) |
| Decision Tree | 0.596 | 0.519 |
| KNN | 0.571 | 0.510 |
| q1–q20 ছাড়া (Random Forest) | 0.371 | 0.230 |

- **LR কেন এত ভালো, tree কেন খারাপ?** Level আসে q1 থেকে q20-এর যোগফল থেকে। যোগফল একটা রৈখিক (linear) জিনিস, আর LR ঠিক এটাই শেখে: প্রতিটা প্রশ্নে weight দিয়ে যোগ। Tree একবারে একটা feature দিয়ে ভাগ করে (যেমন q5 > 1), তাই ২০টা প্রশ্নের যোগফল শিখতে তার অনেক ভাগ লাগে।
- **Random Forest overfit:** Train 100%, test 74.9%।
- **প্রশ্নের উত্তর ছাড়া:** Accuracy নেমে 37.1%। এটা সবসময় "Moderate" বলার (প্রায় 48%) চেয়েও কম। মানে বয়স, লিঙ্গ, বর্ষ, department আর stress-এর কারণ দিয়ে depression level প্রায় বোঝা যায় না। আসল তথ্য আছে প্রশ্নের উত্তরে।
- **সবচেয়ে কঠিন class:** Minimal (recall 0.82), কারণ test-এ মাত্র 28 জন।
