# Presentation Script: Heart Disease Prediction (CIS313L Lab Project)

মোট সময় প্রায় ৪ মিনিট। ৫টা slide।
বড় হাতের **bold** শব্দে একটু জোর দিয়ে বলো। `[ ]`-এর ভেতরের লেখা বলবে না, ওটা কী করবে তার নির্দেশ।
দুই version-এর PDF-এর (Lab_Project folder আর presentation folder) জন্যই এই script চলবে।

---

## Slide 1: Title (≈ 20 সেকেন্ড)

> Assalamu Alaikum, sir. I am A. Islam Aadil, ID 242-16-025, Section A1.
>
> My lab project is **Heart Disease Prediction Using Machine Learning**.
> I want to predict heart disease from **11 values** that we get in a normal check-up,
> so that high-risk patients can see a heart doctor first.

---

## Slide 2: The Problem (≈ 40 সেকেন্ড)

> Heart disease is the **number one killer** in the world.
> In 2022, about **19.8 million** people died from cardiovascular disease.
> That is about **32%** of all deaths. This number is from the WHO.
>
> There are three problems.
> First, many of these deaths can be stopped if the disease is found **early**.
> Second, a hospital **cannot test everyone**. A full check-up needs costly tests and specialist doctors.
> Third, a **missed patient is dangerous**. If the model calls a sick patient healthy,
> the patient goes home without treatment. So in my project, **recall** is as important as accuracy.
>
> So my goal is: predict heart disease early, from 11 check-up values.

---

## Slide 3: The Approach (≈ 70 সেকেন্ড)

> I followed the full data science pipeline in four steps.
>
> **Step 1, Explore.** I used the Heart Failure Prediction dataset from Kaggle.
> It has **918 patients** and **11 input features**, like age, cholesterol, chest pain type and max heart rate.
> 508 patients have heart disease and 410 are normal, so the data is **balanced**.
>
> **Step 2, Clean.** There were no empty cells, but **172 patients had cholesterol equal to zero**.
> That is not possible for a living person, so these are hidden missing values.
> I replaced them with the **median**. I kept the outliers, because they are real medical values.
> I used one-hot encoding for the text columns, and I scaled the data
> **only on the training set**, to avoid data leakage.
>
> **Step 3, Engineer.** I made a new feature, **HR_Ratio**. It is max heart rate divided by 220 minus age.
> Then I kept only the features with correlation of **0.1 or more** with the target.
> So **15 of 20** features were kept.
> [Fig. 3 দেখাও] Here you can see ST slope, chest pain and Oldpeak are the strongest.
>
> **Step 4, Model.** I split the data 80 to 20: **734 patients for training and 184 for testing**.
> I trained four models: **Logistic Regression, KNN, Decision Tree and Random Forest**.
> I also used 5-fold cross-validation and tuned Random Forest with GridSearchCV.

---

## Slide 4: The Impact / Results (≈ 70 সেকেন্ড)

> The best model is **Logistic Regression**. I chose it by **F1-score**.
>
> [টেবিল বা Fig. 4 দেখাও]
> It has **89.1% accuracy**, **91.2% recall**, **0.903 F1-score** and **0.933 ROC-AUC**.
> It is the best of the four models on all five metrics.
>
> [Confusion matrix, Fig. 6 দেখাও]
> In the test set there were 102 heart patients. The model found **93 of them**.
> It missed **9** patients and gave only **11 false alarms** out of 82 healthy patients.
>
> Random Forest got 100% training accuracy but only 84.8% testing accuracy, so it was **overfitting**.
> I think the simple model won because the dataset is small.
>
> In real life, this model is **fast and easy to explain**.
> High-risk patients can go to the heart doctor first. But the **doctor makes the final decision**.
> The model only helps.
>
> There are some **limits**. The data is small, **79% of patients are male**,
> and the records are old, from the USA and Europe. It also still missed 9 patients.
>
> **Next**, I want to use more local and female patient data, lower the threshold to catch more patients,
> and make a simple web app for doctors.

---

## Slide 5: Thank You (≈ 10 সেকেন্ড)

> That is all from my side. The dataset is from Kaggle, and my notebook is on Kaggle. You can scan the QR code to see it.
> Thank you, sir. I am ready for your questions.

---

## মনে রাখার টিপস

- **ধীরে বলো।** নার্ভাস হলে মানুষ দ্রুত বলে। প্রতিটা slide-এর পরে এক সেকেন্ড থামো।
- **সংখ্যাগুলো মুখস্থ রাখো**: 918, 172, 15/20, 734/184, 89.1%, 91.2%, 0.933, 93/102, 9 missed, 11 false alarms।
- লেখা পুরো মুখস্থ না হলেও চলবে। প্রতিটা slide-এর **মূল কথা** মনে রাখো:
  1. কে আমি, কী project
  2. সমস্যা কেন বড়, recall কেন জরুরি
  3. ৪ ধাপ: Explore, Clean, Engineer, Model
  4. LR সেরা, 93/102, limits আর next
  5. ধন্যবাদ
- শেষে প্রশ্ন আসবে। সম্ভাব্য ৩৫টা প্রশ্ন ও উত্তর আছে:
  `/Users/aifeeaadil/7th/AI/Lab/LabFinal_Prep/LabFinal_VIVA_Prep.md` (অংশ ক)।
- যে প্রশ্নের উত্তর জানো না, বানিয়ে বলবে না। বলো: *"Sorry sir, I am not sure about that. I will check it."*

### প্রায় নিশ্চিত আসবে এমন ৫টা প্রশ্ন (ইংরেজিতে ছোট উত্তর)
1. **Why Logistic Regression is best?** *It has the highest F1 and recall. The data is small, so a simple model does not overfit.*
2. **Why recall?** *Missing a sick patient is the most dangerous mistake. Recall tells how many sick patients we found.*
3. **Why median for cholesterol?** *Median is not affected much by outliers. Deleting 172 rows would lose 19% of the data.*
4. **Why scale after the split?** *So the scaler learns only from training data. Otherwise test information leaks into training.*
5. **What is overfitting?** *The model memorises the training data. Random Forest got 100% on training but 84.8% on test.*
