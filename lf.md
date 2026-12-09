# Lab Final: Depression Screening - Kaggle notebook (copy cell by cell)

Kaggle-এ **Add Input** দিয়ে dataset যোগ করো। তারপর নিচের প্রতিটা cell ক্রমে কপি করো:
`[Markdown]` হলে Kaggle-এ **+ Markdown** cell, `[Code]` হলে **+ Code** cell। ``` চিহ্নগুলো কপি করবে না, শুধু ভেতরের লেখা।

---

### Cell 1 [Markdown]
```markdown
# Depression Level Prediction as an Early Screening Tool

**Course:** CIS313L - Artificial Intelligence Lab (Lab Final, Fall 2026)

**Name:** A. Islam (Aadil) | **Student ID:** 242-16-025

**Dataset:** DepressiveSympton.csv (the supplied Kaggle dataset only)
```

### Cell 2 [Markdown]
```markdown
## 1. Problem

**Goal:** Use a short survey to find students who may be depressed, early, so that they can be sent to a counsellor.

- **Input:** age, gender, academic year, department, answers to 20 questions (q1 to q20, each 0 to 3) and the main source of stress (q21).
- **Target:** `depression_level` with 4 classes: Minimal or No, Mild, Moderate, Severe.
- **Type:** Supervised learning, multi-class classification.

For screening, the worst mistake is to miss a student who is really depressed. So I look mostly at **recall**, especially for the **Severe** class, and not only at accuracy.
```

### Cell 3 [Markdown]
```markdown
## 2. Import libraries and fix the random state
```

### Cell 4 [Code]
```python
import os

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, recall_score, f1_score,
                             confusion_matrix, classification_report)

# One fixed random state for every step, so the results are the same in every run
RANDOM_STATE = 42
```

### Cell 5 [Markdown]
```markdown
## 3. Load the dataset
```

### Cell 6 [Code]
```python
# Find the supplied csv file inside /kaggle/input
for folder, subfolders, files in os.walk("/kaggle/input"):
    if "DepressiveSympton.csv" in files:
        data_path = os.path.join(folder, "DepressiveSympton.csv")

print("Reading:", data_path)
df = pd.read_csv(data_path)

print("Shape:", df.shape)
df.head()
```

### Cell 7 [Markdown]
```markdown
**Interpretation:** The dataset has 3168 students and 27 columns. One row is one student. The last two columns are `ces_d_total` (a total score) and `depression_level` (the target).
```

### Cell 8 [Markdown]
```markdown
## 4. Data types, missing values and duplicates
```

### Cell 9 [Code]
```python
df.info()
```

### Cell 10 [Code]
```python
print("Missing values:", df.isnull().sum().sum())
print("Duplicate rows:", df.duplicated().sum())
```

### Cell 11 [Markdown]
```markdown
**Interpretation:** There are no missing values and no duplicate rows, so I do not need to fill or delete anything. 22 columns are numbers and 5 are text. The text columns must be changed to numbers later.
```

### Cell 12 [Markdown]
```markdown
## 5. Check the value ranges (outliers)
```

### Cell 13 [Code]
```python
question_cols = [f"q{i}" for i in range(1, 21)]

df[["age"] + question_cols].agg(["min", "max"])
```

### Cell 14 [Markdown]
```markdown
**Interpretation:** Age is between 18 and 26, which is normal for university students. Every answer is between 0 and 3, which is the allowed scale. So there are no wrong values or outliers to remove.
```

### Cell 15 [Markdown]
```markdown
## 6. Class distribution
```

### Cell 16 [Code]
```python
class_order = ["Minimal or No Depression", "Mild Depression",
               "Moderate Depression", "Severe Depression"]

class_counts = df["depression_level"].value_counts().reindex(class_order)
class_percent = (class_counts / len(df) * 100).round(1)

print(pd.DataFrame({"Students": class_counts, "Percent": class_percent}))

sns.countplot(data=df, x="depression_level", order=class_order)
plt.title("Number of students in each depression level")
plt.xlabel("")
plt.xticks(rotation=15)
plt.show()
```

### Cell 17 [Markdown]
```markdown
**Interpretation:** Moderate is the biggest class (48.4%) and Minimal is very small (4.4%). Severe is 18.3%. The classes are not balanced, so:
- I use `stratify` in the split, so every class keeps the same share in train and test.
- I compare models with **macro recall** and **macro F1**, which give every class the same weight.
```

### Cell 18 [Markdown]
```markdown
## 7. Check `ces_d_total` (data leakage)
```

### Cell 19 [Code]
```python
question_sum = df[question_cols].sum(axis=1)
print("ces_d_total = q1 + ... + q20 for every student:", (question_sum == df["ces_d_total"]).all())

df.groupby("depression_level")["ces_d_total"].agg(["min", "max"]).reindex(class_order)
```

### Cell 20 [Markdown]
```markdown
**Interpretation:** `ces_d_total` is just the sum of q1 to q20, and the level is made directly from it: 0-15 Minimal, 16-23 Mild, 24-31 Moderate, 32 and more Severe.

**Decision:** I drop `ces_d_total`. If I keep it, the model only copies this rule and the result means nothing. This is **data leakage**. The model must learn from the answers themselves.
```

### Cell 21 [Code]
```python
df = df.drop(columns=["ces_d_total"])
print("Shape after dropping ces_d_total:", df.shape)
```

### Cell 22 [Markdown]
```markdown
## 8. Which answers are related to depression?
```

### Cell 23 [Code]
```python
# Target as a number in order: 0 = Minimal, 1 = Mild, 2 = Moderate, 3 = Severe
level_map = {"Minimal or No Depression": 0, "Mild Depression": 1,
             "Moderate Depression": 2, "Severe Depression": 3}
df["level_code"] = df["depression_level"].map(level_map)

correlation = df[question_cols + ["age", "level_code"]].corr()["level_code"].drop("level_code")
correlation = correlation.sort_values()

correlation.plot(kind="barh", figsize=(7, 7))
plt.title("Correlation with depression level")
plt.xlabel("Correlation")
plt.show()
```

### Cell 24 [Markdown]
```markdown
**Interpretation:** Every question has a positive correlation: a higher answer means a higher depression level. q18, q14 and q6 are the strongest (about 0.38 to 0.39). q16 (0.09) is the weakest. Age has almost no relation (0.02).

So the survey answers carry the main information for screening.
```

### Cell 25 [Code]
```python
# Percentage of students with Moderate or Severe depression in each group
for col in ["gender", "academic_year", "q21"]:
    rate = (df.groupby(col)["level_code"].apply(lambda s: (s >= 2).mean()) * 100).round(1)
    print(rate)
    print()
```

### Cell 26 [Markdown]
```markdown
**Interpretation:** In every group about 64% to 72% of students have Moderate or Severe depression. The groups are close to each other, so gender, year and stress source give only a little extra information. I still keep them, because they are cheap to collect and the model can ignore them if they do not help.
```

### Cell 27 [Markdown]
```markdown
## 9. Encode the text columns

- `academic_year` has an order (1st < 4th), so I change it to 1, 2, 3, 4.
- `gender`, `department` and `q21` have no order, so I use **one-hot encoding**. Plain numbers like 0, 1, 2 would make the model think one department is "bigger" than another.
- The target is already in `level_code`, so I drop the text column `depression_level`.
```

### Cell 28 [Code]
```python
df_encoded = df.drop(columns=["depression_level"])

year_map = {"1st Year": 1, "2nd Year": 2, "3rd Year": 3, "4th Year": 4}
df_encoded["academic_year"] = df_encoded["academic_year"].map(year_map)

df_encoded = pd.get_dummies(df_encoded, columns=["gender", "department", "q21"], dtype=int)

print("Shape after encoding:", df_encoded.shape)
df_encoded.head()
```

### Cell 29 [Markdown]
```markdown
**Interpretation:** Now all 46 columns are numbers: 45 input features and 1 target.
```

### Cell 30 [Markdown]
```markdown
## 10. Train and test split
```

### Cell 31 [Code]
```python
X = df_encoded.drop(columns=["level_code"])
y = df_encoded["level_code"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y)

print("Training set:", X_train.shape)
print("Testing set :", X_test.shape)
print("Students per class in test set:", y_test.value_counts().sort_index().tolist())
```

### Cell 32 [Markdown]
```markdown
**Interpretation:** 2534 students (80%) are for training and 634 (20%) for testing. The test set has 28 Minimal, 183 Mild, 307 Moderate and 116 Severe students, the same shares as the full data, because of `stratify=y`. The model never sees the test students during training.
```

### Cell 33 [Markdown]
```markdown
## 11. Scale the features
```

### Cell 34 [Code]
```python
scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)   # learn mean and std from the training set only
X_test_scaled = scaler.transform(X_test)         # use the same values on the test set
```

### Cell 35 [Markdown]
```markdown
**Decision:** Age (18-26) and the other features (0-3 or 0/1) have different ranges. Logistic Regression learns weights, so it works better when all features are on the same scale. I fit the scaler **only on the training set**, so no information from the test set leaks into training. Trees do not need scaling, but using the same input for all models keeps the comparison fair.
```

### Cell 36 [Markdown]
```markdown
## 12. Train the models

- **Logistic Regression:** gives a weight to each answer and adds them. The level comes from a sum of answers, so this simple model fits the problem well.
- **Decision Tree:** easy to explain with yes/no rules. I set `max_depth=6` so that it does not memorise the training data.
- **Random Forest:** many trees voting together, usually stronger than one tree.
```

### Cell 37 [Code]
```python
models = {
    "Logistic Regression": LogisticRegression(max_iter=1000, random_state=RANDOM_STATE),
    "Decision Tree": DecisionTreeClassifier(max_depth=6, random_state=RANDOM_STATE),
    "Random Forest": RandomForestClassifier(n_estimators=100, random_state=RANDOM_STATE),
}

for name, model in models.items():
    model.fit(X_train_scaled, y_train)
    print(name, "is trained")
```

### Cell 38 [Markdown]
```markdown
## 13. Compare the models
```

### Cell 39 [Code]
```python
SEVERE = 3
results = []
predictions = {}

for name, model in models.items():
    y_pred = model.predict(X_test_scaled)
    predictions[name] = y_pred

    results.append({
        "Model": name,
        "Train accuracy": model.score(X_train_scaled, y_train),
        "Test accuracy": accuracy_score(y_test, y_pred),
        "Macro recall": recall_score(y_test, y_pred, average="macro"),
        "Macro F1": f1_score(y_test, y_pred, average="macro"),
        "Severe recall": recall_score(y_test, y_pred, labels=[SEVERE], average=None)[0],
    })

results_df = pd.DataFrame(results).set_index("Model").round(3)
results_df
```

### Cell 40 [Markdown]
```markdown
**Interpretation:**
- **Logistic Regression is the best:** test accuracy 98.7%, macro F1 0.965 and Severe recall 0.991. Its train (99.6%) and test accuracy are close, so it is not overfitting.
- **Random Forest overfits:** 100% on training but only 74.9% on test, and it finds only 49% of Severe students.
- **Decision Tree is the weakest** (59.6%).

The trees are weak because the level comes from the **sum** of 20 answers. A tree splits on one answer at a time, so it needs many splits to copy a sum. Logistic Regression adds weighted answers, which is exactly this kind of rule.

**Decision:** I choose **Logistic Regression** because it has the highest Severe recall and macro F1, which matter most for screening.
```

### Cell 41 [Markdown]
```markdown
## 14. Detailed result of the best model
```

### Cell 42 [Code]
```python
best_name = "Logistic Regression"
best_pred = predictions[best_name]

print(classification_report(y_test, best_pred, target_names=class_order, digits=3))

short_names = ["Minimal", "Mild", "Moderate", "Severe"]
cm = confusion_matrix(y_test, best_pred)

sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=short_names, yticklabels=short_names)
plt.title(f"Confusion matrix - {best_name}")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.show()
```

### Cell 43 [Markdown]
```markdown
**Interpretation:** Rows are the real level and columns are the predicted level.
- **Severe:** 115 of 116 found. Only 1 was predicted as Moderate, so this student would still be flagged for help.
- **Moderate:** all 307 found.
- **Minimal:** 23 of 28 correct. 5 were predicted as Mild. For screening this mistake is safe: a healthy student is only checked once more.
- No depressed student was called Minimal. All mistakes are only one level away.
```

### Cell 44 [Markdown]
```markdown
## 15. Cross-validation (is the result just lucky?)
```

### Cell 45 [Code]
```python
scores = cross_val_score(models[best_name], X_train_scaled, y_train, cv=5, scoring="f1_macro")

print("Macro F1 in each fold:", scores.round(3))
print("Mean:", round(scores.mean(), 3), "| Std:", round(scores.std(), 3))
```

### Cell 46 [Markdown]
```markdown
**Interpretation:** In 5-fold cross-validation the macro F1 is between 0.942 and 0.969, with a mean of 0.956 and a small spread (0.012). This is close to the test score (0.965), so the result is stable and not from one lucky split.
```

### Cell 47 [Markdown]
```markdown
## 16. Using the model for screening
```

### Cell 48 [Code]
```python
# The first 10 students of the test set: real level vs the model's screening result
sample = pd.DataFrame({
    "Real level": [short_names[i] for i in y_test[:10]],
    "Predicted level": [short_names[i] for i in best_pred[:10]],
})
sample["Send to counsellor?"] = np.where(best_pred[:10] >= 2, "Yes", "No")
sample
```

### Cell 49 [Markdown]
```markdown
**Interpretation:** This is how the tool works in practice. A student fills the 20-question survey, the model predicts the level in a second, and students predicted as Moderate or Severe are sent to a counsellor first.
```

### Cell 50 [Markdown]
```markdown
## 17. Conclusion

- I removed `ces_d_total` because it leaks the answer.
- **Logistic Regression** is the best screening model: **98.7% accuracy, 0.965 macro F1** and it found **115 of 116 Severe students**.
- The survey answers carry the main information. Age, gender, year and stress source differ only a little between groups.
- **Limitations:** the Minimal class is small (140 students), the answers are self-reported, and the levels come from a fixed score rule. The model is only a first check: a counsellor must make the final decision.
```
