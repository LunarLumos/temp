# CIS313L Lab Final: প্রস্তুতি

Marking (40): Understanding 10 · Implementation 15 · Accuracy 10 · Task Efficiency 5।
মানে exam-এ সম্ভবত একটা task দেবে, কোড লিখে চালাতে হবে, তারপর viva।

পড়ার ক্রম:
1. **অংশ ক**: Lab Project (Heart Disease) viva। এটা সবচেয়ে জরুরি।
2. **অংশ খ**: Lab Performance (GBFS + SA)। পুরোটা আছে `LAB_Performance/CIS313L_Solution/VIVA_preparation.md`-এ, এখানে শুধু মূল কথা।
3. **অংশ গ**: হাতে লেখার মতো কোড। `practice_code.py` একবার নিজে টাইপ করে চালাও।
4. **অংশ ঘ**: Lecture থেকে ছোট theory প্রশ্ন।

---

## ক. Lab Project: Heart Disease Prediction

### মুখস্থ রাখার সংখ্যা
| বিষয় | মান |
|---|---|
| Dataset | Kaggle Heart Failure Prediction (fedesoriano), 918 row × 12 column |
| Target | `HeartDisease` (1 = রোগ, 0 = normal), **binary classification** |
| Class | 508 রোগী (55.3%), 410 normal (44.7%), প্রায় balanced |
| লুকানো missing | Cholesterol = 0: 172টা, RestingBP = 0: 1টা → NaN → median দিয়ে পূরণ |
| Duplicate | 0টা |
| Encoding | Sex, ExerciseAngina → 0/1; ChestPainType, RestingECG, ST_Slope → one-hot |
| নতুন feature | `HR_Ratio` = MaxHR / (220 − Age), `HighCholesterol` = Cholesterol > 240 |
| Feature selection | \|correlation\| ≥ 0.1 → 15টা রাখা, 5টা বাদ (HighCholesterol বাদ, HR_Ratio রাখা) |
| PCA | 2 component, মোট ~37% তথ্য; শুধু ছবির জন্য, training-এ না |
| Split | 80/20 (734 / 184), `random_state=42`, `stratify=y` |
| Model | Logistic Regression, KNN (k=5), Decision Tree (depth 4), Random Forest (100 tree) |
| **সেরা** | **Logistic Regression**: accuracy 89.1%, recall 91.2%, F1 0.903, AUC 0.933 |
| Confusion (LR) | 102 রোগীর 93 জন ধরা (TP), 9 জন miss (FN), 11 false alarm (FP), 184-এ 164 ঠিক |
| Overfitting | RF: train 100%, test 84.8% |
| Tuning (GridSearchCV) | RF best: max_depth 8, n_estimators 200 → train 96.6%, test 85.9% |
| 5-fold CV | LR 84.6%; LR, KNN, RF প্রায় সমান (১%-এর মধ্যে) |

### সম্ভাব্য প্রশ্ন ও উত্তর

**সমস্যা ও data**
1. **এটা কোন ধরনের সমস্যা?** Supervised learning, binary classification। Output 0 বা 1।
2. **কেন এই dataset?** হৃদরোগ পৃথিবীর এক নম্বর মৃত্যুর কারণ (বছরে ~1.79 কোটি, WHO)। আগে ধরা গেলে জীবন বাঁচে। Model screening tool, ডাক্তারকে সাহায্য করে, বদলায় না।
3. **Balanced কি না কীভাবে বুঝলে?** 55% বনাম 45%, খুব কাছাকাছি। তাই accuracy অর্থবহ, তবু F1 আর recall-ও দেখেছি।
4. **কোন feature সবচেয়ে গুরুত্বপূর্ণ?** ST_Slope, ChestPainType, ExerciseAngina, Oldpeak (+0.40), MaxHR (−0.40)। সবচেয়ে দুর্বল RestingECG, RestingBP, Cholesterol।
5. **ASY chest pain মানে?** Asymptomatic, ব্যথা নেই। অথচ এদের 79% রোগী। তাই "ব্যথা নেই মানে নিরাপদ" ভুল।

**Preprocessing**
6. **`isnull()` 0 দেখাল, তাহলে missing পেলে কীভাবে?** Cholesterol আর BP 0 হতে পারে না জীবিত মানুষের। এগুলো লুকানো missing value।
7. **Row মুছে ফেলোনি কেন?** 172 row = ~19% data হারাতাম।
8. **Mean না median কেন?** Median outlier-এ কম বদলায়। Cholesterol-এ বড় outlier আছে।
9. **Median দিয়ে পূরণের সমস্যা?** Histogram-এ 237-এর কাছে একটা লম্বা বার তৈরি হয়েছে। ১৭২ জনকে একই মান দেওয়া হয়েছে, এটা limitation।
10. **Outlier কীভাবে খুঁজলে?** Boxplot, IQR rule (Q1 − 1.5·IQR থেকে Q3 + 1.5·IQR-এর বাইরে), আর z-score > 3।
11. **Outlier রেখে দিলে কেন?** এগুলো আসল medical মান। উচ্চ মান থেকেই model রোগ চিনবে। ভুল মান (0) আগেই ঠিক করেছি।
12. **One-hot কেন, label encoding না?** 0,1,2,3 দিলে model ভাববে 3 > 0, যার কোনো মানে নেই। দুই মানের column-এ 0/1 যথেষ্ট।
13. **Scaling কেন?** Cholesterol 600 পর্যন্ত, Oldpeak 6 পর্যন্ত। KNN দূরত্ব মাপে, LR weight শেখে, তাই বড় range-এর feature প্রাধান্য পেত। StandardScaler: z = (x − mean) / std → mean 0, std 1।
14. **Split-এর পরে scale কেন?** Scaler শুধু training data থেকে mean/std শিখবে। আগে করলে test data-র তথ্য training-এ ঢুকত (**data leakage**)। তাই `fit_transform(train)`, `transform(test)`।
15. **Tree model-এ scaling লাগে?** না, tree threshold দিয়ে ভাগ করে। তবু সব model-কে একই input দেওয়ার জন্য করেছি।

**Feature engineering**
16. **HR_Ratio কেন বানালে?** 220 − age = প্রত্যাশিত সর্বোচ্চ heart rate। Normal রোগী ~87% পর্যন্ত পৌঁছায়, রোগী ~78%। তাই কাজের feature।
17. **Selection কীভাবে?** Target-এর সাথে correlation, চিহ্ন বাদে 0.1 বা বেশি হলে রাখা। কম ও শক্ত feature = সহজ model।
18. **PCA কী?** অনেক feature মিলিয়ে কয়েকটা নতুন axis (principal component) বানায়, যারা সবচেয়ে বেশি variance ধরে। আমি 2-এ নামিয়ে শুধু plot করেছি; 63% তথ্য হারায় বলে training-এ ব্যবহার করিনি।

**Model**
19. **Logistic Regression কীভাবে কাজ করে?** প্রতিটা feature-এ weight, যোগফল sigmoid-এ দিয়ে 0–1 probability। 0.5-এর বেশি হলে class 1। নাম regression হলেও classification।
20. **KNN?** নতুন রোগীর সবচেয়ে কাছের 5 জন (Euclidean distance) দেখে majority class। Training-এ কিছু শেখে না (lazy learner)।
21. **Decision Tree?** হ্যাঁ/না প্রশ্নের flowchart। Gini বা entropy দিয়ে সেরা split বাছে। max_depth=4 দিয়েছি যাতে overfit না হয়।
22. **Random Forest?** অনেক tree, প্রতিটা আলাদা random sample (bootstrap) আর random feature-এ। শেষে majority vote।
23. **Overfitting কী? কীভাবে বুঝলে?** Training data মুখস্থ করা, নতুন data-য় খারাপ। RF train 100% কিন্তু test 84.8%, বড় ফারাক।
24. **কীভাবে কমালে?** GridSearchCV দিয়ে max_depth সীমিত করলাম। Train 96.6%, test 85.9%, ফারাক কমেছে।
25. **সরল LR কেন জিতল?** Data ছোট (918)। জটিল model ছোট data-য় সহজে overfit করে।

**Evaluation**
26. **Accuracy যথেষ্ট না কেন?** Medical সমস্যায় রোগী miss করা (FN) সবচেয়ে বিপজ্জনক। তাই recall জরুরি।
27. **Precision vs Recall?** Precision = TP/(TP+FP): "রোগী বললাম যাদের, তাদের কতজন সত্যি রোগী"। Recall = TP/(TP+FN): "আসল রোগীদের কতজন ধরলাম"। LR: precision 93/104 ≈ 0.894, recall 93/102 ≈ 0.912।
28. **F1?** Precision আর recall-এর harmonic mean: 2PR/(P+R)। দুটোর ভারসাম্য।
29. **ROC-AUC?** বিভিন্ন threshold-এ TPR বনাম FPR-এর curve। নিচের area: 1 = perfect, 0.5 = অনুমান। LR 0.933।
30. **Confusion matrix পড়ো।** Row = আসল, column = predicted। LR: TN 71, FP 11, FN 9, TP 93।
31. **Cross-validation কেন?** একটা split ভাগ্যক্রমে ভালো হতে পারে। 5-fold: 5 ভাগ, 4-এ train, 1-এ test, 5 বার, গড়। LR CV 84.6% vs test 89.1%, তাই নতুন রোগীতে ~85–89% আশা।
32. **`stratify=y` কেন?** Train আর test দুটোতেই রোগীর অনুপাত একই থাকে।
33. **`random_state=42` কেন?** প্রতিবার একই split, ফল আবার পাওয়া যায় (reproducible)।
34. **Limitation?** Data ছোট, 19% cholesterol একই median দিয়ে পূরণ, একটা মাত্র উৎস।
35. **আরো ভালো করতে কী করতে?** বেশি data, LR-এর threshold কমিয়ে recall বাড়ানো, XGBoost চেষ্টা, KNN-এর k tune।

---

## খ. Lab Performance: GBFS + Simulated Annealing (সংক্ষেপে)

বিস্তারিত ৩৭টা প্রশ্ন: `LAB_Performance/CIS313L_Solution/VIVA_preparation.md`। মূল কথা:

- **GBFS**: f(n) = h(n)। Priority queue (`heapq`), visited set। Complete (finite graph-এ), **optimal না**। তোমার ফল: 8.3 km পেয়েছে, অথচ 6.5 km-এর পথ আছে। কারণ h(Mohakhali) = 4.02 < h(Farmgate) = 4.39, কিন্তু g দেখে না। Expanded node 3।
- **Heuristic**: Straight-line distance, নিচের দিকে round, তাই admissible (কখনো বেশি অনুমান করে না)।
- **SA**: State = ১০টা stop-এর ক্রম, neighbour = দুটো stop swap, cost = মোট দূরত্ব। ΔE ≤ 0 হলে নাও, নাহলে P = e^(−ΔE/T)। T0 = 25, প্রতি ১০০ move-এ T = αT। Seed 25।
- **ফল (৩০ run)**: α 0.90 → 36.7%, 0.70 → 20%, 0.50 → 10%, Hill Climbing → 6.7%। Optimum 33.9 km (10! ক্রম পরীক্ষা করে)।
- **α বড় মানে** ধীরে ঠান্ডা, বেশি explore, local minimum থেকে বেরোতে পারে।

---

## গ. Exam-এ লিখতে হতে পারে এমন কোড

পুরো কোড `practice_code.py`-তে, চালিয়ে পরীক্ষা করা। একই graph-এ ফল:

```
BFS  : path = ['A', 'B', 'D', 'G'], cost = 12
DFS  : path = ['A', 'C', 'E', 'G'], cost = 14
GBFS : path = ['A', 'C', 'E', 'G'], cost = 14   <- optimal না
A*   : path = ['A', 'B', 'D', 'G'], cost = 12   <- optimal
Hill Climbing      : f = 8.545   <- local minimum-এ আটকে গেছে
Simulated Annealing: f = 0.818
```
এই output নিজেই একটা ভালো viva উত্তর: "GBFS শুধু h দেখে C নিয়েছে (h=5 < 6), তাই 14 খরচের পথ; A* g+h দেখে 12 পেয়েছে।"

### একটা কাঠামো মনে রাখলেই চারটা search লেখা যায়
| Algorithm | Frontier | কী অনুযায়ী বের করে | Optimal? |
|---|---|---|---|
| BFS | `deque`, `popleft()` | আগে ঢুকেছে যে (FIFO) | হ্যাঁ, যদি সব edge সমান |
| DFS | list, `pop()` | পরে ঢুকেছে যে (LIFO) | না |
| GBFS | `heapq` | h(n) | না |
| A* | `heapq` | g(n) + h(n) | হ্যাঁ, h admissible হলে |
| UCS/Dijkstra | `heapq` | g(n) | হ্যাঁ |

A*-এর মূল লাইন:
```python
new_g = g[node] + cost
if nb not in g or new_g < g[nb]:
    g[nb] = new_g
    parent[nb] = node
    heapq.heappush(frontier, (new_g + h[nb], nb))
```

SA-এর মূল লাইন:
```python
dE = f(new) - f(x)
if dE < 0 or random.random() < math.exp(-dE / T):
    x = new
T = T * alpha
```

### ML task দিলে ধাপগুলো (Task Efficiency-র জন্য এই ক্রমে)
1. `pd.read_csv` → `shape`, `info()`, `isnull().sum()`, `value_counts()`
2. Missing পূরণ (median/mode), duplicate বাদ
3. Text column encode (`map` বা `pd.get_dummies`)
4. `X`, `y` আলাদা → `train_test_split(..., test_size=0.2, random_state=42, stratify=y)`
5. `StandardScaler`: train-এ `fit_transform`, test-এ `transform`
6. ২–৩টা model `fit` → `predict`
7. `accuracy_score`, `confusion_matrix`, `classification_report`
8. এক লাইনে বলো কোনটা সেরা আর কেন

Exam-এ কাজে লাগার টিপস:
- আগে ছোট অংশ চালিয়ে দেখো, তারপর বাড়াও। শেষে একবারে পুরোটা চালালে error খুঁজতে সময় যায়।
- Random-এর জন্য seed দাও (`random.seed(...)`, `random_state=42`), যাতে ফল বদলে না যায়।
- Output-এ path, cost, accuracy পরিষ্কার print করো। Accuracy-র ১০ নম্বর এখান থেকেই।

---

## ঘ. Lecture থেকে ছোট theory প্রশ্ন

**Search**
- **Agent**: পরিবেশ দেখে (percept) কাজ করে (action)।
- **Search problem-এর অংশ**: initial state, actions, transition model, goal test, path cost।
- **Uninformed vs informed**: Informed search heuristic h(n) ব্যবহার করে (GBFS, A*); uninformed করে না (BFS, DFS)।
- **Admissible**: h(n) কখনো আসল খরচের বেশি না। **Consistent**: h(n) ≤ c(n, n') + h(n')।
- **Minimax**: দুই খেলোয়াড়ের খেলা; MAX সর্বোচ্চ, MIN সর্বনিম্ন মান বাছে। **Alpha-beta pruning**: যে শাখা ফল বদলাতে পারবে না সেটা বাদ, ফল একই কিন্তু দ্রুত।

**Knowledge**
- **Propositional logic**: ¬ (not), ∧ (and), ∨ (or), → (implication), ↔ (biconditional)।
- **Model checking**: সব truth assignment পরীক্ষা করে দেখা KB ⊨ α কি না।
- **Entailment** (KB ⊨ α): KB সত্য হলে যেখানে যেখানে, α-ও সেখানে সত্য।
- **Inference rule**: Modus Ponens (P → Q আর P থাকলে Q)। **Resolution**: CNF-এ নিয়ে বিপরীত literal বাদ দেওয়া।

**Uncertainty**
- **Bayes' rule**: P(A|B) = P(B|A)·P(A) / P(B)।
- **Conditional probability**: P(A|B) = P(A ∧ B) / P(B)।
- **Bayesian network**: নোড = random variable, তীর = নির্ভরতা।
- **Markov chain**: পরের অবস্থা শুধু এখনকার অবস্থার উপর নির্ভর করে। **HMM**: আসল অবস্থা লুকানো, শুধু observation দেখা যায়।

**Optimization**
- **Local search**: পুরো পথ না, শুধু এখনকার state রাখে।
- **Hill climbing-এর সমস্যা**: local maximum/minimum, plateau, ridge। সমাধান: random restart, SA।
- **Linear programming**: রৈখিক cost কমানো, রৈখিক constraint-এর মধ্যে।
- **CSP**: variable, domain, constraint। Backtracking search, arc consistency (AC-3)।

**Learning**
- **Supervised**: label আছে (classification, regression)। **Unsupervised**: label নেই (k-means clustering)। **Reinforcement**: reward/punishment থেকে শেখে (Q-learning)।
- **Q-learning update**: Q(s,a) ← Q(s,a) + α[r + γ·max Q(s',a') − Q(s,a)]। **ε-greedy**: ε সম্ভাবনায় random action (explore), বাকি সময় সেরা action (exploit)।
- **Neural network**: input × weight + bias → activation function। Gradient descent দিয়ে loss কমানো।
- **Regularization**: জটিলতার জন্য শাস্তি দিয়ে overfitting কমানো।
- **Holdout / k-fold cross-validation**: শেখার data আর পরীক্ষার data আলাদা রাখা।
