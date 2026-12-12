"""Human activity recognition: Tasks 1–8. Run from repository root.

Project team: Yogesh Balasubramanian and Rakshith Reddy Bellibatlu Chandrashekarreddy.
"""

# %% [markdown]
# # Human Activity Recognition with Neural Networks (Project 3)
# 
# One notebook for Tasks 1–8. **In Google Colab:** Runtime → Run all. The dataset downloads automatically.
# 
# The official **test set is used for model evaluation only once**, in Task 6, after the final model has been chosen on validation people.
# (Task 1 looks at the test partition only descriptively: sizes, class counts and data quality.)
# 
# **Reproduction note:** This is the clean pipeline. All numerical discussion in the original notebook refers to the recorded run unless explicitly identified as newly computed. The Random Forest baseline, direct gradient check, calibrated SVC and deployment checks require a fresh execution. See `results/recorded/` and `report/final_report.md`.

# %% [markdown]
# # Task 1: Understand the Data
# 
# **Project 3: Human Activity Recognition with Neural Networks**
# 
# This section covers:
# - exploratory data analysis (EDA)
# - important observations
# - the partitioning and preprocessing decisions, with reasons

# %% [markdown]
# ## 0. Setup
# 
# **In Google Colab:** run all cells. The dataset is downloaded from the UCI repository automatically.
# **Locally:** the notebook uses `data/UCI HAR Dataset` if it is already there.

# %% [notebook cell 4]
import json
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

SEED = 42
np.random.seed(SEED)
sns.set_theme(style="whitegrid")

# Project folders: work both from the repo root and from notebooks/
ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
DATA_DIR = ROOT / "data"
HAR_DIR = DATA_DIR / "UCI HAR Dataset"
RESULTS_DIR = ROOT / "results"
FIG_DIR = RESULTS_DIR / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

def save_fig(name):
    plt.savefig(FIG_DIR / f"{name}.png", dpi=120, bbox_inches="tight")

print("Project root:", ROOT)
import platform, importlib.metadata
packages = ["numpy", "pandas", "scikit-learn", "matplotlib", "seaborn", "tensorflow", "keras", "keras-tuner"]
versions = {}
for package in packages:
    try: versions[package] = importlib.metadata.version(package)
    except importlib.metadata.PackageNotFoundError: versions[package] = "not installed"
(RESULTS_DIR / "environment.json").write_text(json.dumps({"python": platform.python_version(), "packages": versions}, indent=2))


# %% [notebook cell 5]
# Download the official UCI HAR dataset once
DATA_URL = "https://archive.ics.uci.edu/static/public/240/human+activity+recognition+using+smartphones.zip"

if not HAR_DIR.exists():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    outer_zip = DATA_DIR / "uci-har.zip"
    print("Downloading", DATA_URL)
    urllib.request.urlretrieve(DATA_URL, outer_zip)
    with zipfile.ZipFile(outer_zip) as z:
        z.extractall(DATA_DIR)
    with zipfile.ZipFile(DATA_DIR / "UCI HAR Dataset.zip") as z:   # the dataset is a zip inside a zip
        z.extractall(DATA_DIR)

print("Dataset folder found:", HAR_DIR.exists())

# %% [markdown]
# ## 1. Load the data
# 
# The dataset comes as plain-text files:
# 
# | File | Contents |
# |---|---|
# | `X_*.txt` | the 561 features (one row per 2.56-second window) |
# | `y_*.txt` | the activity label (1–6) |
# | `subject_*.txt` | the participant ID (1–30) |
# | `features.txt` | the feature names |
# | `activity_labels.txt` | the activity names |

# %% [notebook cell 7]
feature_names = pd.read_csv(HAR_DIR / "features.txt", sep=r"\s+", header=None, names=["idx", "name"])["name"]
activity_labels = pd.read_csv(HAR_DIR / "activity_labels.txt", sep=r"\s+", header=None,
                              names=["id", "activity"]).set_index("id")["activity"]

print("Number of feature names:", len(feature_names))
print("Unique feature names:   ", feature_names.nunique())
print("Activities:", dict(activity_labels))

# %% [notebook cell 8]
# Some feature names repeat, so we make them unique by adding the column number.
dup_mask = feature_names.duplicated(keep=False)
print("Feature names that appear more than once:", dup_mask.sum(), "columns,",
      feature_names[dup_mask].nunique(), "distinct names")
print("Examples:", feature_names[dup_mask].unique()[:5].tolist())

unique_names = [f"{i:03d}_{n}" for i, n in enumerate(feature_names)]

# %% [notebook cell 9]
def load_split(split):
    X = pd.read_csv(HAR_DIR / split / f"X_{split}.txt", sep=r"\s+", header=None, names=unique_names)
    y = pd.read_csv(HAR_DIR / split / f"y_{split}.txt", header=None, names=["label"])["label"]
    s = pd.read_csv(HAR_DIR / split / f"subject_{split}.txt", header=None, names=["subject"])["subject"]
    return X, y, s

X_train_full, y_train_full, subj_train_full = load_split("train")
X_test, y_test, subj_test = load_split("test")

print("Official train:", X_train_full.shape, "| participants:", subj_train_full.nunique())
print("Official test: ", X_test.shape, "| participants:", subj_test.nunique())
print("Total examples:", len(X_train_full) + len(X_test))
print("Participants in both train and test:", set(subj_train_full) & set(subj_test))

# %% [markdown]
# ## 2. Data quality checks (data cleaning)
# 
# Before learning we check for missing values, inconsistent values, outliers and duplicates. The README says the features were normalized to [-1, 1], so we check that too.

# %% [notebook cell 11]
X_all = pd.concat([X_train_full, X_test])

print("Missing values (whole dataset):", int(X_all.isnull().sum().sum()))
print("Smallest value:", X_all.min().min(), "| Largest value:", X_all.max().max())
print("Features outside [-1, 1]:", int(((X_all < -1) | (X_all > 1)).any().sum()))
print("Constant features (std = 0):", int((X_all.std() == 0).sum()))
print("Exactly duplicated rows:", int(X_all.duplicated().sum()))
print("Exactly duplicated feature columns:", int(X_all.T.duplicated().sum()))

# %% [notebook cell 12]
# Which columns are exact copies of an earlier column?
arr = X_all.values
dup_idx = np.where(X_all.T.duplicated().values)[0]
copies = pd.DataFrame({
    "duplicate column": X_all.columns[dup_idx],
    "copy of": [X_all.columns[next(k for k in range(j) if np.array_equal(arr[:, k], arr[:, j]))]
                for j in dup_idx],
})
copies

# %% [notebook cell 13]
# describe() on a few example features
X_train_full.iloc[:, [0, 1, 2, 3, 40, 200, 559]].describe().round(3)

# %% [markdown]
# ## 3. Class distribution

# %% [notebook cell 15]
def class_table(y):
    counts = y.map(activity_labels).value_counts().reindex(activity_labels.values)
    return pd.DataFrame({"count": counts, "percent": (100 * counts / counts.sum()).round(1)})

dist = pd.concat({"train": class_table(y_train_full), "test": class_table(y_test)}, axis=1)
dist

# %% [notebook cell 16]
fig, ax = plt.subplots(figsize=(9, 4))
plot_df = pd.DataFrame({
    "activity": pd.concat([y_train_full, y_test]).map(activity_labels).values,
    "split": ["train"] * len(y_train_full) + ["test"] * len(y_test),
})
sns.countplot(data=plot_df, x="activity", hue="split", order=activity_labels.values, ax=ax)
ax.set_title("Class distribution in the official train and test sets")
ax.tick_params(axis="x", rotation=20)
save_fig("01-class-distribution")
plt.show()

counts = y_train_full.value_counts()
print("Imbalance ratio (largest class / smallest class) in train:", round(counts.max() / counts.min(), 2))

# %% [markdown]
# ## 4. Participants (why identity matters)

# %% [notebook cell 18]
fig, ax = plt.subplots(figsize=(11, 4))
per_subject = pd.concat([subj_train_full.value_counts().sort_index().rename("train"),
                         subj_test.value_counts().sort_index().rename("test")], axis=1).fillna(0)
per_subject.plot(kind="bar", stacked=True, ax=ax)
ax.set_xlabel("participant ID")
ax.set_ylabel("number of windows")
ax.set_title("Windows per participant")
save_fig("01-windows-per-participant")
plt.show()

print("Windows per participant: min", int(per_subject.sum(axis=1).min()),
      "| max", int(per_subject.sum(axis=1).max()))

# %% [notebook cell 19]
# Does every participant perform every activity? (groupby)
subj_all = pd.concat([subj_train_full, subj_test])
y_all = pd.concat([y_train_full, y_test])
act_per_subject = pd.crosstab(subj_all.values, y_all.map(activity_labels).values,
                              rownames=["participant"], colnames=["activity"])
print("Participants missing at least one activity:", int((act_per_subject == 0).any(axis=1).sum()))
act_per_subject.head()

# %% [markdown]
# **Neighbouring windows overlap by 50%** (README: 2.56-second windows with 50% overlap). So rows that follow each other from the same person share half of their raw signal. We measure how similar they are compared with random rows of the same activity from *other* people.

# %% [notebook cell 21]
def row_corr(a, b):
    return np.corrcoef(a, b)[0, 1]

rng = np.random.default_rng(SEED)
Xv = X_train_full.values
yv = y_train_full.values
sv = subj_train_full.values

# neighbouring rows: same person, same activity, next row in the file
idx = np.where((sv[:-1] == sv[1:]) & (yv[:-1] == yv[1:]))[0]
pick = rng.choice(idx, 500, replace=False)
neighbour = [row_corr(Xv[i], Xv[i + 1]) for i in pick]

# random pairs: same activity, different person
other = []
while len(other) < 500:
    i, j = rng.integers(0, len(Xv), 2)
    if yv[i] == yv[j] and sv[i] != sv[j]:
        other.append(row_corr(Xv[i], Xv[j]))

print("Median correlation, neighbouring windows (same person):", round(np.median(neighbour), 3))
print("Median correlation, same activity but different person: ", round(np.median(other), 3))

fig, ax = plt.subplots(figsize=(8, 4))
ax.hist(neighbour, bins=40, alpha=0.6, label="neighbouring windows, same person")
ax.hist(other, bins=40, alpha=0.6, label="same activity, different person")
ax.set_xlabel("correlation between two feature vectors")
ax.legend()
ax.set_title("Neighbouring windows from the same person are more alike than other people's")
save_fig("01-row-similarity")
plt.show()

# %% [notebook cell 22]
# The same activity looks different from person to person: one example feature during WALKING (boxplot)
feat = [c for c in X_train_full.columns if c.endswith("tBodyAccMag-mean()")][0]
walk = y_train_full == 1
fig, ax = plt.subplots(figsize=(11, 4))
sns.boxplot(x=subj_train_full[walk], y=X_train_full.loc[walk, feat], ax=ax)
ax.set_xlabel("participant ID")
ax.set_ylabel(feat)
ax.set_title("WALKING: body-acceleration magnitude differs between participants")
save_fig("01-walking-by-participant")
plt.show()

# %% [markdown]
# ## 5. What the features represent
# 
# Each feature name encodes how it was made (from `features_info.txt`):
# - **Prefix `t` / `f`:** time domain or frequency domain (after FFT); `angle` features are angles between mean vectors.
# - **Signal source:** `Acc` (accelerometer) or `Gyro` (gyroscope); `Body` (movement) or `Gravity` (orientation).
# - **`Jerk`:** rate of change. **`Mag`:** magnitude of the 3-axis signal.
# - **Statistic:** `mean()`, `std()`, `mad()`, `max()`, `min()`, `energy()`, `entropy()`, `bandsEnergy()` and others.

# %% [notebook cell 24]
names = pd.Series(feature_names.values)

def domain(n):
    if n.startswith("angle"): return "angle"
    return {"t": "time", "f": "frequency"}[n[0]]

def sensor(n):
    if "Gyro" in n: return "gyroscope"
    if "Gravity" in n or "gravity" in n: return "accelerometer (gravity)"
    return "accelerometer (body)"

def statistic(n):
    if n.startswith("angle"): return "angle"
    return n.split("-")[1].split("(")[0]

ftypes = pd.DataFrame({"domain": names.map(domain), "sensor": names.map(sensor), "statistic": names.map(statistic)})
display(pd.crosstab(ftypes["sensor"], ftypes["domain"], margins=True))
display(ftypes["statistic"].value_counts().to_frame("number of features"))

# %% [markdown]
# ## 6. Redundant features (correlation matrix)

# %% [notebook cell 26]
corr = X_train_full.corr().abs()
upper = corr.where(np.triu(np.ones(corr.shape, dtype=bool), k=1))

for t in [0.90, 0.95, 0.99]:
    n_pairs = int((upper > t).sum().sum())
    n_feats = int((upper > t).any(axis=0).sum())
    print(f"|r| > {t}: {n_pairs:5d} feature pairs; {n_feats} features are highly correlated with an earlier feature")

fig, ax = plt.subplots(figsize=(7, 6))
sns.heatmap(corr, cmap="viridis", xticklabels=False, yticklabels=False, ax=ax)
ax.set_title("Absolute correlation between all 561 features (train)")
save_fig("01-correlation-heatmap")
plt.show()

# %% [markdown]
# ## 7. Dimensionality (PCA)
# 
# PCA must come after scaling. Here we fit both on the official training set, which is enough to *describe* the data. In modelling, everything is refit on our training partition only (Section 8).

# %% [notebook cell 28]
X_scaled = StandardScaler().fit_transform(X_train_full)
pca = PCA(random_state=SEED).fit(X_scaled)
cum = np.cumsum(pca.explained_variance_ratio_)

for t in [0.80, 0.90, 0.95, 0.99]:
    print(f"Components needed for {int(t*100)}% of the variance: {np.argmax(cum >= t) + 1}")
print("Variance explained by the first 2 components:", round(cum[1], 3))

fig, ax = plt.subplots(figsize=(7, 4))
ax.plot(np.arange(1, len(cum) + 1), cum)
ax.axhline(0.95, color="red", ls="--", label="95%")
ax.set_xlabel("number of principal components")
ax.set_ylabel("cumulative explained variance")
ax.legend()
ax.set_title("PCA explained variance (train)")
save_fig("01-pca-explained-variance")
plt.show()

# %% [notebook cell 29]
pcs = pca.transform(X_scaled)[:, :2]
fig, ax = plt.subplots(figsize=(8, 6))
sns.scatterplot(x=pcs[:, 0], y=pcs[:, 1], hue=y_train_full.map(activity_labels).values,
                s=8, alpha=0.6, ax=ax, hue_order=activity_labels.values)
ax.set_xlabel("PC 1")
ax.set_ylabel("PC 2")
ax.set_title("Training windows on the first two principal components")
save_fig("01-pca-2d")
plt.show()

# %% [markdown]
# ## 8. Partitioning: validation set by participant
# 
# Partition rules:
# 1. Keep the official train and test sets unchanged.
# 2. Make the validation set from the training data **by participant**: nobody appears in two partitions.
# 3. Never use the participant ID as a feature.
# 
# **How:** we use `train_test_split` on the list of participant IDs, not on the rows, with its default size (`test_size=0.25`). All rows of the chosen participants go to validation.

# %% [notebook cell 31]
train_subjects_all = np.sort(subj_train_full.unique())
fit_subjects, val_subjects = train_test_split(train_subjects_all, test_size=0.25, random_state=SEED)
fit_subjects, val_subjects = np.sort(fit_subjects), np.sort(val_subjects)
test_subjects = np.sort(subj_test.unique())

print("Training participants:  ", len(fit_subjects), fit_subjects.tolist())
print("Validation participants:", len(val_subjects), val_subjects.tolist())
print("Test participants:      ", len(test_subjects), test_subjects.tolist())

# Check: no participant in two partitions
assert not set(fit_subjects) & set(val_subjects)
assert not set(fit_subjects) & set(test_subjects)
assert not set(val_subjects) & set(test_subjects)
print("No participant overlap between partitions: OK")

# %% [notebook cell 32]
is_val = subj_train_full.isin(val_subjects)
X_fit, y_fit = X_train_full[~is_val], y_train_full[~is_val]
X_val, y_val = X_train_full[is_val], y_train_full[is_val]

sizes = pd.DataFrame({
    "windows": [len(X_fit), len(X_val), len(X_test)],
    "participants": [len(fit_subjects), len(val_subjects), len(test_subjects)],
}, index=["train", "validation", "test"])
sizes["share of windows (%)"] = (100 * sizes["windows"] / sizes["windows"].sum()).round(1)
display(sizes)

display(pd.concat({"train": class_table(y_fit), "validation": class_table(y_val), "test": class_table(y_test)},
                  axis=1).xs("percent", axis=1, level=1))

# %% [notebook cell 33]
# Save the split so every later notebook uses exactly the same participants
splits = {
    "seed": SEED,
    "train_subjects": fit_subjects.tolist(),
    "val_subjects": val_subjects.tolist(),
    "test_subjects": test_subjects.tolist(),
}
with open(RESULTS_DIR / "splits.json", "w") as f:
    json.dump(splits, f, indent=2)
print("Saved", RESULTS_DIR / "splits.json")

# %% [markdown]
# ## 9. Preprocessing: fit on training data only
# 
# Anything that learns parameters, such as a scaler or PCA, must be fit on the training data only and then applied to validation and test. We use `StandardScaler` (mean 0, std 1) because:
# - Neural networks are sensitive to feature scale.
# - The self-normalizing network (SELU + LeCun init) expects inputs with mean 0 and std 1.
# 
# Quick check that the scaler only learns from training rows:

# %% [notebook cell 35]
scaler = StandardScaler().fit(X_fit)          # fit on training participants only
X_fit_s, X_val_s = scaler.transform(X_fit), scaler.transform(X_val)

print("Train after scaling:      mean of feature means =", round(X_fit_s.mean(axis=0).mean(), 4),
      "| mean of feature stds =", round(X_fit_s.std(axis=0).mean(), 4))
print("Validation after scaling: mean of feature means =", round(X_val_s.mean(axis=0).mean(), 4),
      "| mean of feature stds =", round(X_val_s.std(axis=0).mean(), 4))

# %% [markdown]
# ## 10. Observations and decisions
# 
# ### What is the class distribution?
# - The six activities are **fairly balanced**: from 13.4% (walking downstairs) to 19.1% (lying) in train. The largest class is only **1.43×** the smallest.
# - Train and test have almost the same proportions.
# - **Decision:** no resampling and no class weights, because the data is not strongly imbalanced. We still report **macro F1** so the smaller classes count equally.
# 
# ### What do the features represent?
# - 561 features, all calculated from 2.56-second windows of the phone's accelerometer and gyroscope.
# - 265 are time-domain features, 289 frequency-domain (FFT), and 7 are angles.
# - 290 come from body acceleration (movement), 58 from gravity acceleration (phone orientation) and 213 from the gyroscope (rotation).
# - 126 are `bandsEnergy` features (energy in frequency bands).
# - **Physical meaning we expect to see later:** gravity and angle features describe *posture* (which way the phone points), so they should separate lying from sitting and standing. Body-acceleration and gyroscope features describe *movement*, so they should separate the three walking activities. The 2-D PCA plot already shows the two groups: static activities (sitting, standing, lying) on the left, moving activities on the right.
# 
# ### Are there redundant features or data-quality issues?
# - **No missing values, no constant features, no duplicated rows.** All values lie in [-1, 1], as the README says. No imputation is needed.
# - **Duplicate names:** only 477 of the 561 names are unique; 126 `bandsEnergy` columns share 42 names. We made the names unique by adding the column number.
# - **21 columns are exact copies of other columns:**
#   - all 14 `tGravityAccMag` features equal the `tBodyAccMag` features, although they should measure different signals
#   - the 7 `sma()` features of the magnitude signals equal their `mean()`
#   - this is a quality issue in the published dataset
# - **Strong correlation:** 2,281 feature pairs have |r| > 0.95, and 308 features are almost a copy (|r| > 0.95) of an earlier feature. Many features carry the same information.
# 
# ### How might dimensionality affect model development?
# - 561 features but only 5,270 training windows from 15 people. That is fewer than 10 windows per feature, and the windows are not independent (next point).
# - High dimensionality raises cost and **overfitting risk**.
# - PCA shows the information is concentrated: **102 components keep 95% of the variance** and 26 keep 80%. The first two components alone explain 57%.
# - **Decision for Task 4:** we keep all 561 features as the starting point. Feature reduction with PCA is tested later as a separate experiment, fit on training data only.
# 
# ### Why is the identity of the participant relevant?
# 1. **Rows from the same person are not independent.** Windows overlap by 50%. Neighbouring windows of the same person have a median correlation of **0.96**, against **0.89** for the same activity done by a different person. A random row split would put near-copies of the same moments in train and validation.
# 2. **People do the same activity differently.** During walking, body-acceleration magnitude differs a lot between participants (for example, participant 25 walks much more gently than participants 8, 19 and 22).
# 3. **The real use case is new users.** The app will be used by people who are not in the training data, so validation must imitate that.
# 4. Even after scaling with the training participants' statistics, the validation participants have a feature standard deviation of 0.94 instead of 1.0. Their data is slightly differently distributed: a first sign of the person-to-person shift we study in Task 6.
# 
# ### Partitioning decisions
# - **Official train/test kept unchanged:** 21 training and 9 test participants, with no overlap (checked).
# - **Validation by participant:** `train_test_split` on the 21 training participant IDs with `test_size=0.25`, `random_state=42`. This puts **6 participants** in validation, so all their rows are in validation only. The result:
# 
#   | Partition | Participants | Windows | Share |
#   |---|---|---|---|
#   | train | 15 | 5,270 | 51% |
#   | validation | 6 | 2,082 | 20% |
#   | test | 9 | 2,947 | 29% |
# 
# - Class proportions are similar in all three partitions.
# - The participant ID is only used to split the data, **never as a feature**.
# - The split is saved in `results/splits.json` so every notebook uses exactly the same participants.
# 
# ### Preprocessing decisions
# - **StandardScaler fit on the 15 training participants only**, then applied to validation and test, to avoid leakage. Neural networks are scale-sensitive, and the self-normalizing network expects mean 0 and std 1.
# - The features are already bounded in [-1, 1] by the dataset authors, but not centred or equally spread (see `describe()`), so standardizing is still useful.
# - **No imputation, no outlier removal.** The values are bounded, and extreme rows are real movements such as fast walking downstairs.
# - **No resampling** (classes are balanced).
# - Feature reduction (PCA, dropping the copied columns) is postponed to a Task 4 experiment so that its effect can be measured.

# %% [markdown]
# # Task 2: Baselines
# 
# **Project 3: Human Activity Recognition with Neural Networks**
# 
# Before building a neural network we need reference points. A neural network is only worth its extra cost if it clearly beats simpler models.
# 
# This notebook trains four baselines on the **same participant split as Task 1** and scores them on the **validation participants**. The test set is not touched.
# 
# | Model | Why it is here |
# |---|---|
# | Majority class (by hand) | The "dummy predictor". Any real model must beat it. |
# | Random Forest | 100 decision trees that vote. It can learn non-linear patterns, so it is a classical alternative to a neural network. |
# | LinearSVC | Works well with many features (we have 561). |
# | BernoulliNB | Naive Bayes built for yes/no features, so we expect it to be weak on our continuous features. |
# 
# **Metrics:** accuracy, `classification_report` (precision, recall, F1 per activity), macro F1 and the confusion matrix.
# Task 1 showed the classes are balanced, so accuracy is meaningful, but we report **macro F1** as the main number because it treats every activity equally.
# 
# **Computational cost:** training time, prediction time and model size, measured the same way for every model.

# %% [markdown]
# ## 0. Setup
# 
# **In Google Colab:** run all cells. The dataset is downloaded automatically if it is missing.

# %% [notebook cell 39]
import json
import pickle
import time
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import LinearSVC
from sklearn.naive_bayes import BernoulliNB
from sklearn.metrics import accuracy_score, f1_score, classification_report, confusion_matrix

SEED = 42
np.random.seed(SEED)
sns.set_theme(style="whitegrid")

ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
DATA_DIR = ROOT / "data"
HAR_DIR = DATA_DIR / "UCI HAR Dataset"
RESULTS_DIR = ROOT / "results"
FIG_DIR = RESULTS_DIR / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

def save_fig(name):
    plt.savefig(FIG_DIR / f"{name}.png", dpi=120, bbox_inches="tight")

print("Project root:", ROOT)

# %% [notebook cell 40]
DATA_URL = "https://archive.ics.uci.edu/static/public/240/human+activity+recognition+using+smartphones.zip"

if not HAR_DIR.exists():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    outer_zip = DATA_DIR / "uci-har.zip"
    print("Downloading", DATA_URL)
    urllib.request.urlretrieve(DATA_URL, outer_zip)
    with zipfile.ZipFile(outer_zip) as z:
        z.extractall(DATA_DIR)
    with zipfile.ZipFile(DATA_DIR / "UCI HAR Dataset.zip") as z:
        z.extractall(DATA_DIR)

print("Dataset folder found:", HAR_DIR.exists())

# %% [markdown]
# ## 1. Load the data and the Task 1 split
# 
# We reuse `results/splits.json` from Task 1, so every model in the project sees exactly the same people in training and validation.
# If the file is missing (for example in a fresh Colab session), we rebuild it with the same code and seed as Task 1.

# %% [notebook cell 42]
feature_names = pd.read_csv(HAR_DIR / "features.txt", sep=r"\s+", header=None, names=["idx", "name"])["name"]
activity_labels = pd.read_csv(HAR_DIR / "activity_labels.txt", sep=r"\s+", header=None,
                              names=["id", "activity"]).set_index("id")["activity"]
unique_names = [f"{i:03d}_{n}" for i, n in enumerate(feature_names)]

def load_split(split):
    X = pd.read_csv(HAR_DIR / split / f"X_{split}.txt", sep=r"\s+", header=None, names=unique_names)
    y = pd.read_csv(HAR_DIR / split / f"y_{split}.txt", header=None, names=["label"])["label"]
    s = pd.read_csv(HAR_DIR / split / f"subject_{split}.txt", header=None, names=["subject"])["subject"]
    return X, y, s

X_train_full, y_train_full, subj_train_full = load_split("train")
# The test set is NOT used here. It is evaluated once, in Task 6.

# %% [notebook cell 43]
split_file = RESULTS_DIR / "splits.json"
if split_file.exists():
    splits = json.loads(split_file.read_text())
else:
    from sklearn.model_selection import train_test_split   # same code as Task 1
    subjects = np.sort(subj_train_full.unique())
    fit_s, val_s = train_test_split(subjects, test_size=0.25, random_state=SEED)
    splits = {"seed": SEED, "train_subjects": sorted(int(s) for s in fit_s),
              "val_subjects": sorted(int(s) for s in val_s)}

is_val = subj_train_full.isin(splits["val_subjects"])
X_fit, y_fit = X_train_full[~is_val], y_train_full[~is_val]
X_val, y_val = X_train_full[is_val], y_train_full[is_val]

print("Training participants:  ", splits["train_subjects"])
print("Validation participants:", splits["val_subjects"])
print("Training rows:", len(X_fit), "| Validation rows:", len(X_val))
print("Overlap of people:", set(subj_train_full[~is_val]) & set(subj_train_full[is_val]))

# %% [markdown]
# ## 2. Shared evaluation helper
# 
# Every model goes through the same function, so the numbers are comparable:
# 1. fit on the training participants and time it
# 2. predict the validation participants and time it
# 3. measure the model size (the size of the saved model in memory, in MB)
# 4. print the `classification_report` and keep the confusion matrix
# 
# Scaling happens **inside a `Pipeline`**. The scaler is therefore fit on the training participants only, so there is no leakage.

# %% [notebook cell 45]
class_names = [activity_labels[i] for i in sorted(activity_labels.index)]
results = []
conf_mats = {}

def evaluate(name, model):
    t0 = time.perf_counter()
    model.fit(X_fit, y_fit)
    train_s = time.perf_counter() - t0

    t0 = time.perf_counter()
    y_pred = model.predict(X_val)
    predict_s = time.perf_counter() - t0

    size_mb = len(pickle.dumps(model)) / 1e6

    print(f"===== {name} =====")
    print(classification_report(y_val, y_pred, target_names=class_names, digits=3, zero_division=0))

    conf_mats[name] = confusion_matrix(y_val, y_pred, labels=sorted(activity_labels.index))
    results.append({
        "model": name,
        "val_accuracy": accuracy_score(y_val, y_pred),
        "val_macro_f1": f1_score(y_val, y_pred, average="macro"),
        "train_time_s": train_s,
        "predict_time_s": predict_s,
        "model_size_mb": size_mb,
    })
    return y_pred

# %% [markdown]
# ## 3. Baseline 1: majority class (by hand)
# 
# The simplest possible "model": find the most common activity among the **training** participants and predict it for every validation window.
# It learns nothing about movement. Any useful model must beat it by a wide margin.

# %% [notebook cell 47]
class MajorityClass:
    # Always predicts the most common training label.
    def fit(self, X, y):
        self.majority_ = y.value_counts().idxmax()
        return self

    def predict(self, X):
        return np.full(len(X), self.majority_)

majority = MajorityClass()
_ = evaluate("Majority class", majority)
print("Most common training activity:", activity_labels[majority.majority_])

# %% [markdown]
# ## 4. Baseline 2: Random Forest
# 
# 100 trees, random seed 42, all available CPU cores. Scaling is retained from the supplied pipeline for consistency; trees do not require it.

# %% [notebook cell 49]
pipeline_rf = Pipeline([("scaler", StandardScaler()),
                        ("model", RandomForestClassifier(random_state=SEED, n_jobs=-1))])
_ = evaluate("Random Forest", pipeline_rf)

# %% [markdown]
# ## 5. Baseline 3: LinearSVC
# 
# Settings: `LinearSVC(random_state=42, max_iter=10000)`, with `StandardScaler` first, because SVMs are sensitive to feature scale.

# %% [notebook cell 51]
pipeline_svc = Pipeline([("scaler", StandardScaler()),
                         ("model", LinearSVC(random_state=SEED, max_iter=10000))])
_ = evaluate("LinearSVC", pipeline_svc)

# %% [markdown]
# ## 6. Baseline 4: BernoulliNB
# 
# Settings: `BernoulliNB()`, after `StandardScaler`.
# BernoulliNB turns every feature into yes/no (`binarize=0.0`). After scaling, that means "is this feature above its training average?". A lot of information is thrown away, so we expect it to be the weakest real model.

# %% [notebook cell 53]
pipeline_nb = Pipeline([("scaler", StandardScaler()),
                        ("model", BernoulliNB())])
_ = evaluate("BernoulliNB", pipeline_nb)

# %% [markdown]
# ## 7. Comparison

# %% [notebook cell 55]
results_df = pd.DataFrame(results).set_index("model")
results_df.round(4)

# %% [notebook cell 56]
fig, axes = plt.subplots(1, 3, figsize=(15, 4))
order = results_df.sort_values("val_macro_f1").index

results_df.loc[order, "val_macro_f1"].plot.barh(ax=axes[0], color="steelblue")
axes[0].set_title("Validation macro F1 (higher is better)")
axes[0].set_xlim(0, 1)
for i, v in enumerate(results_df.loc[order, "val_macro_f1"]):
    axes[0].text(v + 0.01, i, f"{v:.3f}", va="center")

results_df.loc[order, "train_time_s"].plot.barh(ax=axes[1], color="darkorange")
axes[1].set_title("Training time (seconds)")

results_df.loc[order, "model_size_mb"].plot.barh(ax=axes[2], color="seagreen")
axes[2].set_title("Model size (MB)")

for ax in axes:
    ax.set_ylabel("")
plt.tight_layout()
save_fig("02-baseline-comparison")
plt.show()

# %% [markdown]
# ## 8. Where do the baselines make mistakes?
# 
# Confusion matrices for the three real models. Rows are the true activity, columns are the prediction.

# %% [notebook cell 58]
fig, axes = plt.subplots(1, 3, figsize=(20, 5.5))
for ax, name in zip(axes, ["Random Forest", "LinearSVC", "BernoulliNB"]):
    sns.heatmap(pd.DataFrame(conf_mats[name], index=class_names, columns=class_names),
                annot=True, fmt="d", cmap="Blues", cbar=False, ax=ax)
    ax.set_title(name)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
plt.tight_layout()
save_fig("02-baseline-confusion-matrices")
plt.show()

# %% [notebook cell 59]
# The most common mistakes for each model (true -> predicted, count)
for name in ["Random Forest", "LinearSVC", "BernoulliNB"]:
    cm = pd.DataFrame(conf_mats[name], index=class_names, columns=class_names)
    errors = cm.where(~np.eye(len(class_names), dtype=bool)).stack().sort_values(ascending=False)
    errors = errors[errors > 0].head(3).astype(int)
    print(f"{name}:")
    for (true, pred), n in errors.items():
        print(f"   {true:20s} -> {pred:20s} {n}")

# %% [notebook cell 60]
results_df.to_csv(RESULTS_DIR / "02-baseline-results.csv")
print("Saved:", RESULTS_DIR / "02-baseline-results.csv")

# %% [markdown]
# ## 9. Discussion
# 
# The recorded run showed LinearSVC at macro F1 0.9555 and BernoulliNB at 0.8147. Its comparison used Logistic Regression, not the revised Random Forest. Consult the newly generated `02-baseline-results.csv` and confusion matrices for the actual Random Forest result. Do not treat the draft Random Forest numbers as verified. The validation partition contains only six people, so small differences should be interpreted cautiously.

# %% [markdown]
# # Task 3: Sanity Checks and Pipeline Verification
# 
# Before tuning anything we check that the training pipeline behaves correctly:
# 1. data pipeline (partitions, labels, scaling)
# 2. initial loss compared with the value expected from cross-entropy
# 3. the network can learn
# 4. it can memorise a tiny subset
# 5. gradients reach every layer (vanishing gradients)

# %% [notebook cell 63]
import os, time, subprocess, sys
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
import keras_tuner as kt
import tensorflow as tf
from tensorflow import keras
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, f1_score, classification_report, confusion_matrix

SEED = 42
keras.utils.set_random_seed(SEED)
tf.config.experimental.enable_op_determinism()   # same results on every run (also on GPU)
MODEL_DIR = RESULTS_DIR / "models"
MODEL_DIR.mkdir(parents=True, exist_ok=True)
print("TensorFlow", tf.__version__, "| Keras", keras.__version__)

# %% [notebook cell 64]
# Scaler is fit on the 15 training participants only. Labels become 0..5 for Keras.
nn_scaler = StandardScaler().fit(X_fit)
Xtr = nn_scaler.transform(X_fit).astype("float32")
Xva = nn_scaler.transform(X_val).astype("float32")
ytr = y_fit.values - 1
yva = y_val.values - 1

assert Xtr.shape == (len(ytr), 561) and Xva.shape == (len(yva), 561)
assert set(ytr) == set(yva) == set(range(6))
assert not set(splits["train_subjects"]) & set(splits["val_subjects"])
assert np.isfinite(Xtr).all() and np.isfinite(Xva).all()
print("Pipeline checks passed.")
print(f"Training mean {Xtr.mean():.4f}, std {Xtr.std():.4f} | Validation mean {Xva.mean():.4f}, std {Xva.std():.4f}")
print("Participant ID is not among the 561 inputs.")

# %% [markdown]
# ## 3.1 Expected vs observed initial loss
# 
# With 6 classes and no knowledge, softmax should give each class a probability of about 1/6, so cross-entropy should be about ln(6) = 1.792.

# %% [notebook cell 66]
def sanity_model():
    keras.utils.set_random_seed(SEED)
    m = keras.Sequential([
        keras.Input(shape=(561,)),
        keras.layers.Dense(100, activation="relu", kernel_initializer="he_normal"),
        keras.layers.Dense(100, activation="relu", kernel_initializer="he_normal"),
        keras.layers.Dense(6, activation="softmax"),
    ])
    m.compile(loss="sparse_categorical_crossentropy", optimizer=keras.optimizers.Adam(1e-3), metrics=["accuracy"])
    return m

m = sanity_model()
expected_loss = np.log(6)
initial_loss, initial_acc = m.evaluate(Xtr, ytr, verbose=0)

# Control: with the output layer set to zero, every class gets exactly 1/6.
control = sanity_model()
control.layers[-1].set_weights([np.zeros_like(w) for w in control.layers[-1].get_weights()])
control_loss = control.evaluate(Xtr, ytr, verbose=0)[0]

print(f"Expected ln(6):                     {expected_loss:.4f}")
print(f"Observed, random initial weights:   {initial_loss:.4f}  (accuracy {initial_acc:.3f})")
print(f"Observed, zero output layer:        {control_loss:.4f}")
assert np.isclose(control_loss, expected_loss, atol=1e-5)
assert np.isfinite(initial_loss)


# %% [markdown]
# ## 3.2 Can the network learn? And do gradients reach every layer?
# 
# We train for one epoch and measure how much each layer's weights moved. A layer that barely changes would signal vanishing gradients.

# %% [notebook cell 68]
before = [l.get_weights()[0].copy() for l in m.layers]
h1 = m.fit(Xtr, ytr, epochs=1, batch_size=32, verbose=0)
rows = []
for i, (layer, w0) in enumerate(zip(m.layers, before), 1):
    w1 = layer.get_weights()[0]
    rows.append({"layer": f"Dense {i}", "relative weight change": np.linalg.norm(w1 - w0) / np.linalg.norm(w0),
                 "all finite": bool(np.isfinite(w1).all())})
gradient_table = pd.DataFrame(rows).set_index("layer")
print(gradient_table.round(4))
h5 = m.fit(Xtr, ytr, epochs=4, batch_size=32, verbose=0, callbacks=[keras.callbacks.TerminateOnNaN()])
losses = h1.history["loss"] + h5.history["loss"]
print("Training loss, epochs 1-5:", [round(x, 4) for x in losses])
assert gradient_table["all finite"].all() and (gradient_table["relative weight change"] > 0).all()
assert np.isfinite(losses).all() and losses[-1] < losses[0]


# %% [notebook cell 69]
# Direct gradient check on a fresh network: gradient norm per layer for one batch
probe = sanity_model()
xb, yb = tf.constant(Xtr[:256]), tf.constant(ytr[:256])
with tf.GradientTape() as tape:
    loss = keras.losses.sparse_categorical_crossentropy(yb, probe(xb, training=True))
    loss = tf.reduce_mean(loss)
grads = tape.gradient(loss, probe.trainable_weights)
grad_rows = [{"weight": w.path, "gradient norm": float(tf.norm(g)), "all finite": bool(tf.reduce_all(tf.math.is_finite(g)))}
             for w, g in zip(probe.trainable_weights, grads)]
print(pd.DataFrame(grad_rows).round(5).to_string(index=False))
assert all(r["gradient norm"] > 1e-6 and r["all finite"] for r in grad_rows), "a layer gets no gradient"

gradient_table.to_csv(RESULTS_DIR / "03-weight-changes.csv")
pd.DataFrame(grad_rows).to_csv(RESULTS_DIR / "03-gradient-check.csv", index=False)


# %% [markdown]
# ## 3.3 Memorising a tiny subset (30 windows, 5 per activity)

# %% [notebook cell 71]
rng = np.random.default_rng(SEED)
tiny = np.concatenate([rng.choice(np.where(ytr == c)[0], 5, replace=False) for c in range(6)])
m_tiny = sanity_model()
h_tiny = m_tiny.fit(Xtr[tiny], ytr[tiny], epochs=100, batch_size=30, verbose=0)
tiny_loss, tiny_acc = m_tiny.evaluate(Xtr[tiny], ytr[tiny], verbose=0)
print(f"After 100 epochs on 30 windows: loss {tiny_loss:.6f} | accuracy {tiny_acc:.3f}")

fig, axes = plt.subplots(1, 2, figsize=(11, 3.5))
axes[0].plot(h_tiny.history["loss"]); axes[0].set_title("Tiny subset: loss"); axes[0].set_yscale("log")
axes[1].plot(h_tiny.history["accuracy"]); axes[1].set_title("Tiny subset: accuracy")
for ax in axes: ax.set_xlabel("Epoch")
plt.tight_layout(); save_fig("03-tiny-subset"); plt.show()
assert tiny_acc >= 0.99, "Tiny-subset memorization check failed"

(RESULTS_DIR / "03-sanity-checks.json").write_text(json.dumps({"pipeline_checks": "passed", "uniform_loss": float(control_loss), "expected_loss": float(expected_loss), "initial_loss": float(initial_loss), "five_epoch_losses": [float(v) for v in losses], "tiny_subset_accuracy": float(tiny_acc), "gradient_checks": "passed"}, indent=2))


# %% [markdown]
# ## 3.4 Discussion of the sanity checks
# 
# | Check | Expected | Observed | Verdict |
# |---|---|---|---|
# | Pipeline | No shared people, labels 0–5, training data standardised | As expected (validation std 0.957, because those people differ) | Pass |
# | Initial loss | about ln(6) = 1.792 | 2.213 with random weights; 1.792 with a zero output layer | Explained |
# | Learning | Loss falls | 0.276 → 0.045 over 5 epochs | Pass |
# | Gradient flow | Every layer's weights move | Relative change 0.21, 0.08, 0.10 (two hidden layers, output) | Pass |
# | Tiny subset | Near-perfect memorising | 30/30 correct, loss 0.0004 | Pass |
# 
# **Why is the initial loss higher than 1.792?** With 561 standardised inputs, the random starting weights already produce uneven probabilities, so the untrained network is wrong with some confidence. When the output layer is set to zero, all six classes get exactly 1/6 and the loss is exactly ln(6). So the loss function is correct and the difference comes from the initial weights.
# 
# **Conclusion:** the pipeline behaves correctly, and we can start experimenting.

# %% [markdown]
# # Task 4: Neural Network Development
# 
# We change **one thing at a time**.
# 
# - Common settings: 2 hidden layers of 100 units, softmax output, `sparse_categorical_crossentropy`, batch size 32, seed 42.
# - `EarlyStopping` (patience 10, best weights restored), `ModelCheckpoint` and `TerminateOnNaN` guard every run.
# - All decisions use the **validation participants**. The test set is not touched.
# - Activation and BatchNorm experiments (E2–E5) are compared with E1. Experiments E6–E12 are compared with the self-normalizing network E5.

# %% [notebook cell 74]
experiments, histories, models = [], {}, {}
class_ids = list(range(6))

def build(activation="relu", init="he_normal", units=100, batchnorm=False, leaky=False,
          l2=None, dropout=0.0, n_inputs=561):
    reg = keras.regularizers.l2(l2) if l2 else None
    m = keras.Sequential([keras.Input(shape=(n_inputs,))])
    for _ in range(2):
        if leaky:
            m.add(keras.layers.Dense(units, kernel_initializer=init, kernel_regularizer=reg))
            m.add(keras.layers.LeakyReLU(negative_slope=0.2))
        elif batchnorm:
            m.add(keras.layers.Dense(units, kernel_initializer=init, kernel_regularizer=reg))
            m.add(keras.layers.BatchNormalization())
            m.add(keras.layers.Activation(activation))
        else:
            m.add(keras.layers.Dense(units, activation=activation, kernel_initializer=init, kernel_regularizer=reg))
        if dropout:
            m.add(keras.layers.Dropout(dropout))
    m.add(keras.layers.Dense(6, activation="softmax", kernel_regularizer=reg))
    return m

SNN = dict(activation="selu", init="lecun_normal")

def run(eid, name, expected, model_kwargs, optimizer=None, extra_callbacks=(), epochs=60,
        early_stop=True, Xa=None, Xb=None):
    keras.utils.set_random_seed(SEED)
    Xa = Xtr if Xa is None else Xa
    Xb = Xva if Xb is None else Xb
    model = build(**model_kwargs)
    model.compile(loss="sparse_categorical_crossentropy",
                  optimizer=optimizer if optimizer is not None else keras.optimizers.Adam(1e-3),
                  metrics=["accuracy"])
    path = MODEL_DIR / f"{eid}.keras"
    cbs = [keras.callbacks.ModelCheckpoint(str(path), save_best_only=True, monitor="val_loss"),
           keras.callbacks.TerminateOnNaN(), *extra_callbacks]
    if early_stop:
        cbs.append(keras.callbacks.EarlyStopping(patience=10, restore_best_weights=True))
    t0 = time.perf_counter()
    h = model.fit(Xa, ytr, validation_data=(Xb, yva), epochs=epochs, batch_size=32, verbose=0, callbacks=cbs)
    seconds = time.perf_counter() - t0
    model = keras.models.load_model(path)               # best epoch by validation loss
    pred = model.predict(Xb, verbose=0).argmax(axis=1)
    train_pred = model.predict(Xa, verbose=0).argmax(axis=1)
    histories[eid] = h.history
    models[eid] = model
    row = {"id": eid, "experiment": name, "expected": expected,
           "val_macro_f1": f1_score(yva, pred, average="macro"),
           "val_accuracy": accuracy_score(yva, pred),
           "val_loss": min(h.history["val_loss"]),
           "train_accuracy": accuracy_score(ytr, train_pred),
           "best_epoch": int(np.argmin(h.history["val_loss"])) + 1,
           "epochs_run": len(h.history["loss"]),
           "train_s": seconds, "parameters": model.count_params()}
    experiments.append(row)
    print(f"{eid} {name:38s} val macro F1 {row['val_macro_f1']:.4f} | val loss {row['val_loss']:.4f} "
          f"| train acc {row['train_accuracy']:.4f} | best epoch {row['best_epoch']}/{row['epochs_run']}")

def curves(ids, name):
    fig, axes = plt.subplots(1, 2, figsize=(13, 4))
    for eid in ids:
        line, = axes[0].plot(histories[eid]["val_loss"], label=eid)
        axes[0].plot(histories[eid]["loss"], ls="--", color=line.get_color(), alpha=0.5)
        axes[1].plot(histories[eid]["val_accuracy"], label=eid, color=line.get_color())
    axes[0].set_title("Loss (solid = validation, dashed = training)"); axes[0].set_yscale("log")
    axes[1].set_title("Validation accuracy")
    for ax in axes: ax.set_xlabel("Epoch"); ax.legend()
    plt.tight_layout(); save_fig(name); plt.show()

# %% [markdown]
# ## 4.1 Activations, initialisation and Batch Normalisation

# %% [notebook cell 76]
run("E1", "ReLU + He init", "Starting point", {})
run("E2", "LeakyReLU + He init", "Similar or slightly better: no dead units", dict(leaky=True))
run("E3", "ELU + He init", "Similar or slightly better: smoother than ReLU", dict(activation="elu"))
run("E4", "ReLU + He init + BatchNorm", "Faster, more stable training", dict(batchnorm=True))
run("E5", "SNN: SELU + lecun_normal", "Stable layers without BatchNorm (inputs are standardised)", dict(SNN))
curves(["E1", "E2", "E3", "E4", "E5"], "04-activations")

# %% [markdown]
# ## 4.2 Optimizers

# %% [notebook cell 78]
run("E6", "SNN + SGD (momentum, Nesterov)", "Slower than Adam, may generalise similarly", dict(SNN),
    optimizer=keras.optimizers.SGD(learning_rate=0.01, momentum=0.9, nesterov=True))
run("E7", "SNN + Nadam", "Similar to or faster than Adam", dict(SNN), optimizer=keras.optimizers.Nadam(1e-3))
curves(["E5", "E6", "E7"], "04-optimizers")

# %% [markdown]
# ## 4.3 Learning rate: finder, exponential decay and 1cycle
# 
# The **learning-rate finder** raises the rate exponentially during a short run and records the loss. A good rate lies before the point where the loss shoots up.

# %% [notebook cell 80]
class LRFinder(keras.callbacks.Callback):
    def __init__(self, start, end, steps):
        super().__init__()
        self.start, self.factor, self.i = start, (end / start) ** (1 / steps), 0
        self.rates, self.losses = [], []
    def on_train_batch_begin(self, batch, logs=None):
        self.model.optimizer.learning_rate.assign(self.start * self.factor ** self.i)
    def on_train_batch_end(self, batch, logs=None):
        self.rates.append(self.start * self.factor ** self.i)
        self.losses.append(logs["loss"])
        self.i += 1

keras.utils.set_random_seed(SEED)
finder_model = build(**SNN)
finder_model.compile(loss="sparse_categorical_crossentropy", optimizer=keras.optimizers.Adam(1e-5))
steps_per_epoch = int(np.ceil(len(Xtr) / 32))
finder = LRFinder(1e-5, 1.0, steps_per_epoch * 3)
finder_model.fit(Xtr, ytr, epochs=3, batch_size=32, verbose=0, callbacks=[finder])

plt.figure(figsize=(8, 3.5))
plt.plot(finder.rates, finder.losses); plt.xscale("log")
plt.ylim(0, min(max(finder.losses), 3))
plt.xlabel("Learning rate"); plt.ylabel("Running training loss"); plt.title("Learning-rate finder (SNN)")
save_fig("04-lr-finder"); plt.show()

# %% [notebook cell 81]
class OneCycle(keras.callbacks.Callback):
    # Rate rises from max/10 to max, falls back, then drops further in the last 10% of steps.
    def __init__(self, total_steps, max_rate):
        super().__init__()
        self.total, self.max, self.i = total_steps, max_rate, 0
    def on_train_batch_begin(self, batch, logs=None):
        low = self.max / 10
        half = int(self.total * 0.45)
        if self.i < half:
            rate = low + (self.max - low) * self.i / half
        elif self.i < 2 * half:
            rate = self.max - (self.max - low) * (self.i - half) / half
        else:
            rate = low * max(0.01, 1 - (self.i - 2 * half) / max(1, self.total - 2 * half))
        self.model.optimizer.learning_rate.assign(rate)
        self.i += 1

decay = keras.optimizers.schedules.ExponentialDecay(initial_learning_rate=1e-3,
                                                    decay_steps=steps_per_epoch * 5, decay_rate=0.5)
run("E8", "SNN + Adam + ExponentialDecay", "Smoother end of training", dict(SNN),
    optimizer=keras.optimizers.Adam(decay))
run("E9", "SNN + Adam + 1cycle (max 0.003)", "Good result in a fixed, short budget", dict(SNN),
    extra_callbacks=[OneCycle(steps_per_epoch * 25, 3e-3)], epochs=25, early_stop=False)
curves(["E5", "E8", "E9"], "04-schedules")

# %% [markdown]
# ## 4.4 Regularisation: L2 and Dropout

# %% [notebook cell 83]
run("E10", "SNN + L2 (0.001)", "Smaller train-validation gap", dict(SNN, l2=0.001))
run("E11", "SNN + Dropout (0.2)", "Smaller train-validation gap", dict(SNN, dropout=0.2))
curves(["E5", "E10", "E11"], "04-regularisation")

# %% [markdown]
# ## 4.5 Feature reduction with PCA

# %% [notebook cell 85]
nn_pca = PCA(n_components=0.95).fit(Xtr)                      # fit on training people only
Ptr = nn_pca.transform(Xtr); Pva = nn_pca.transform(Xva)
sc_p = StandardScaler().fit(Ptr)                              # SELU expects standardised inputs
Ptr = sc_p.transform(Ptr).astype("float32"); Pva = sc_p.transform(Pva).astype("float32")
print("PCA components kept:", Ptr.shape[1])
run("E12", "SNN on PCA features (95% variance)", "Much smaller model, perhaps slightly lower score",
    dict(SNN, n_inputs=Ptr.shape[1]), Xa=Ptr, Xb=Pva)

# %% [markdown]
# ## 4.6 Hyperparameter search: Keras Tuner Hyperband
# 
# We search the number of units (32–512) and the learning rate (0.01, 0.001, 0.0001) for the self-normalizing network.
# The search is scored on the validation people, never on the test set.

# %% [notebook cell 87]
def hypermodel(hp):
    units = hp.Int("units", min_value=32, max_value=512, step=32)
    rate = hp.Choice("learning_rate", values=[1e-2, 1e-3, 1e-4])
    m = build(units=units, **SNN)
    m.compile(loss="sparse_categorical_crossentropy", optimizer=keras.optimizers.Adam(rate), metrics=["accuracy"])
    return m

keras.utils.set_random_seed(SEED)
tuner = kt.Hyperband(hypermodel, objective="val_accuracy", max_epochs=15, factor=3, seed=SEED,
                     directory=str(RESULTS_DIR / "tuner"), project_name="har", overwrite=True)
tuner.search(Xtr, ytr, validation_data=(Xva, yva), batch_size=32, verbose=0,
             callbacks=[keras.callbacks.EarlyStopping(patience=5)])
best_hp = tuner.get_best_hyperparameters()[0]
print("Best units:", best_hp.get("units"), "| best learning rate:", best_hp.get("learning_rate"))

run("E13", f"SNN tuned: {best_hp.get('units')} units, lr {best_hp.get('learning_rate')}",
    "Best settings found by Hyperband", dict(SNN, units=best_hp.get("units")),
    optimizer=keras.optimizers.Adam(best_hp.get("learning_rate")))

# %% [markdown]
# ## 4.7 All experiments side by side

# %% [notebook cell 89]
exp_df = pd.DataFrame(experiments).set_index("id")
reference = {i: ("E1" if i in ("E1", "E2", "E3", "E4", "E5") else "E5") for i in exp_df.index}
exp_df["compared_with"] = pd.Series(reference)
exp_df["change_in_macro_f1"] = [exp_df.loc[i, "val_macro_f1"] - exp_df.loc[exp_df.loc[i, "compared_with"], "val_macro_f1"]
                                for i in exp_df.index]
exp_df.to_csv(RESULTS_DIR / "04-experiments.csv")
pd.set_option("display.width", 250)
print(exp_df[["experiment", "expected", "compared_with", "change_in_macro_f1"]].to_string())
print()
print(exp_df[["val_macro_f1", "val_accuracy", "val_loss", "train_accuracy", "best_epoch", "train_s", "parameters"]].round(4).to_string())

# %% [markdown]
# ## 4.8 Discussion of the experiments
# 
# | Change | What we expected | What happened (validation macro F1) |
# |---|---|---|
# | LeakyReLU, ELU, BatchNorm (vs ReLU 0.946) | Similar or slightly better | Slightly better: 0.955, 0.948, 0.951 |
# | **SNN: SELU + lecun_normal** | Stable without BatchNorm | **Best of the activation group: 0.964** |
# | SGD, Nadam (vs SNN with Adam) | SGD slower | All close: 0.961 (SGD), 0.964 (Nadam). Nadam had the lowest validation loss, 0.095 |
# | ExponentialDecay, 1cycle | Smoother / fast | 0.961 and 0.967. 1cycle had the highest score |
# | L2, Dropout | Smaller train–validation gap | Scores fell: 0.959 and 0.953. Dropout lowered training accuracy (0.974) but did not help validation |
# | PCA, 99 components | Smaller, slightly worse | 3 times fewer parameters, but 0.939 |
# | Hyperband (160 units, lr 0.001) | Best settings | 0.945, **worse** than the 100-unit network |
# 
# **Learning rate finder:** the loss was lowest around 0.001–0.005 and exploded above about 0.02, which supports 0.001 for Adam and 0.003 as the 1cycle maximum. The sudden drop in the curve is where Keras restarts its running average at a new epoch, not a real jump.
# 
# **How much to trust these differences:** validation accuracy moves by several points from one epoch to the next (see the curves), and there are only 6 validation people with one random seed. Differences of about 1 point or less are not reliable evidence. The clearer findings are: PCA did not help, extra regularisation did not help, and a bigger network did not help.
# 
# **A note on L2:** its validation loss includes the penalty term, so it should not be compared with the other losses.
# 
# **Feature reduction:** we keep all 561 features. PCA made the model smaller but scored lower, and the full model is already small.

# %% [markdown]
# # Task 5: Evaluation and Model Selection
# 
# **Metrics**: accuracy, precision, recall and F1 per activity, macro F1 and the confusion matrix. Macro F1 is the main one because it weighs every activity equally.
# 
# **Selection rule, applied to validation results only:** take the highest validation macro F1. Networks within 0.003 of it count as tied (6 people cannot separate them). Among those we take the one with the fewest parameters, and if that is still a tie, the lower validation loss.

# %% [notebook cell 92]
top = exp_df["val_macro_f1"].max()
tied = exp_df[exp_df["val_macro_f1"] >= top - 0.003]
best_id = tied.sort_values(["parameters", "val_loss"]).index[0]   # explicit tie-break, not row order
final_model = models[best_id]
final_uses_pca = best_id == "E12"

def prepare(X):
    # Apply the preprocessing that was fit on the training people.
    Z = nn_scaler.transform(X).astype("float32")
    return sc_p.transform(nn_pca.transform(Z)).astype("float32") if final_uses_pca else Z

print("Within 0.003 of the best:", list(tied.index))
print("Selected:", best_id, "-", exp_df.loc[best_id, "experiment"])
final_model.summary()

# %% [notebook cell 93]
names6 = [activity_labels[i] for i in range(1, 7)]
val_pred = final_model.predict(prepare(X_val), verbose=0).argmax(axis=1)
print(classification_report(yva, val_pred, target_names=names6, digits=3))

compare = results_df[["val_accuracy", "val_macro_f1"]].copy()
compare.loc[f"Neural network ({best_id})"] = [accuracy_score(yva, val_pred), f1_score(yva, val_pred, average="macro")]
print(compare.sort_values("val_macro_f1", ascending=False).round(4))

plt.figure(figsize=(7, 5.5))
sns.heatmap(pd.DataFrame(confusion_matrix(yva, val_pred), index=names6, columns=names6), annot=True, fmt="d", cmap="Blues", cbar=False)
plt.title(f"Validation confusion matrix: {best_id}"); plt.xlabel("Predicted"); plt.ylabel("True")
save_fig("05-validation-confusion"); plt.show()

# %% [notebook cell 94]
# Fair comparison on the same validation people, including cost
cost = results_df[["val_accuracy", "val_macro_f1", "train_time_s", "model_size_mb"]].copy()
cost["parameters"] = np.nan
nn = exp_df.loc[best_id]
cost.loc[f"Neural network ({best_id})"] = [nn.val_accuracy, nn.val_macro_f1, nn.train_s, np.nan, nn.parameters]
print(cost.sort_values("val_macro_f1", ascending=False).round(4).to_string())
print("Note: baseline sizes are pickled models in MB; the network is counted in parameters.")


# %% [markdown]
# **Cost:** the network trained in about 7 s here, similar to the baselines, and all of them predict 2,082 windows in a fraction of a second. On this dataset cost does not separate the models; accuracy on new people decides (Task 6).

# %% [markdown]
# ## 5.1 Discussion and selection
# 
# **Selected model: E7, the self-normalizing network (SELU + lecun_normal) trained with Nadam.**
# 
# - E7 (0.964) and E9 (0.967, 1cycle) are within 0.003, so they count as tied. They are the same size (66,906 parameters), so the size rule did not separate them. The second tie-break, lower validation loss, picks E7 (0.095 against 0.128).
# - On validation it beats the best baseline slightly: macro F1 0.964 against 0.955 for LinearSVC (accuracy 96.6% against 95.7%).
# - Its weakest activity is walking downstairs (recall 0.882).
# 
# A gain of under 1 point on 6 people is small. The choice was made **before** looking at test results.

# %% [markdown]
# # Task 6: Generalisation to New Users
# 
# The model is now fixed. We evaluate it **once** on the 9 official test participants, together with the strongest baseline, and make no further changes afterwards.

# %% [notebook cell 98]
X_te_final, y_te_final, subj_te_final = load_split("test")
yte = y_te_final.values - 1

test_prob = final_model.predict(prepare(X_te_final), verbose=0)
test_pred = test_prob.argmax(axis=1)
svc_pred = pipeline_svc.predict(X_te_final) - 1

test_table = pd.DataFrame({
    "accuracy": [accuracy_score(yte, test_pred), accuracy_score(yte, svc_pred)],
    "macro_f1": [f1_score(yte, test_pred, average="macro"), f1_score(yte, svc_pred, average="macro")],
}, index=[f"Neural network ({best_id})", "LinearSVC"])
print(test_table.round(4))
print()
print(classification_report(yte, test_pred, target_names=names6, digits=3))
test_table.to_csv(RESULTS_DIR / "06-test-results.csv")

# %% [notebook cell 99]
per_person = []
for s in np.sort(subj_te_final.unique()):
    mask = (subj_te_final == s).values
    per_person.append({"participant": int(s), "windows": int(mask.sum()),
                       "nn_accuracy": accuracy_score(yte[mask], test_pred[mask]),
                       "nn_macro_f1": f1_score(yte[mask], test_pred[mask], average="macro"),
                       "svc_accuracy": accuracy_score(yte[mask], svc_pred[mask])})
per_person = pd.DataFrame(per_person).set_index("participant")
print(per_person.round(4))
print(f"\nNeural network accuracy across people: min {per_person.nn_accuracy.min():.3f}, "
      f"max {per_person.nn_accuracy.max():.3f}, std {per_person.nn_accuracy.std():.3f}")
per_person.to_csv(RESULTS_DIR / "06-per-participant.csv")

per_person[["nn_accuracy", "svc_accuracy"]].plot.bar(figsize=(10, 3.8))
plt.ylim(0.6, 1.02); plt.title("Test accuracy for each unseen participant"); plt.legend(["Neural network", "LinearSVC"], loc="lower right")
plt.tight_layout(); save_fig("06-per-participant"); plt.show()

# %% [markdown]
# ## 6.1 Why a random split would be misleading
# 
# We repeat one simple model (LinearSVC) on the **official training data only**, split two ways: at random by window, and by participant.

# %% [notebook cell 101]
from sklearn.model_selection import train_test_split
from sklearn.svm import LinearSVC
from sklearn.pipeline import Pipeline

def svc_score(Xa, Xb, ya, yb):
    p = Pipeline([("scaler", StandardScaler()), ("model", LinearSVC(random_state=SEED, max_iter=10000))])
    return f1_score(yb, p.fit(Xa, ya).predict(Xb), average="macro")

Ra, Rb, rya, ryb = train_test_split(X_train_full, y_train_full, test_size=len(X_val), random_state=SEED)
random_f1 = svc_score(Ra, Rb, rya, ryb)
grouped_f1 = svc_score(X_fit, X_val, y_fit, y_val)
print(f"Random window split:  macro F1 {random_f1:.4f}")
print(f"Participant split:    macro F1 {grouped_f1:.4f}")

# %% [markdown]
# ## 6.2 Discussion
# 
# **Test results (9 unseen people, evaluated once):**
# 
# | Model | Accuracy | Macro F1 |
# |---|---|---|
# | Neural network (E7) | 93.3% | 0.932 |
# | LinearSVC | 95.1% | **0.952** |
# 
# **The simpler model won on the test people.** The network's small validation advantage did not carry over. We report this as it is and do not switch or retune models after seeing the test set.
# 
# Likely reasons (not proven here): 6 validation people are too few to separate models that are this close, and we ran 13 experiments against the same 6 people, which favours whatever happens to suit them.
# 
# **People differ a lot:** the network's accuracy ranges from 84.4% (participant 10) to 98.4% (participant 24). For participant 20 the network scores 90.4% while LinearSVC scores 98.3%.
# 
# **Limits of what 30 volunteers can tell us:** only 9 test people, all recorded in one controlled setting with the phone at the waist. Results for other ages, body types, phones or phone positions are unknown, and with 9 people a single unusual person (like participant 10) moves the average noticeably.
# 
# **Random split against participant split** (same LinearSVC): 0.983 when windows are split at random, 0.955 when people are kept apart. The random split looks better only because the model has already seen those people.

# %% [markdown]
# # Task 7: Error Analysis and Critical Interpretation

# %% [notebook cell 104]
cm_test = pd.DataFrame(confusion_matrix(yte, test_pred), index=names6, columns=names6)
plt.figure(figsize=(7, 5.5))
sns.heatmap(cm_test, annot=True, fmt="d", cmap="Blues", cbar=False)
plt.title(f"Test confusion matrix: {best_id}"); plt.xlabel("Predicted"); plt.ylabel("True")
save_fig("07-test-confusion"); plt.show()

errors = cm_test.where(~np.eye(6, dtype=bool)).stack().sort_values(ascending=False).head(5).astype(int)
print("Most frequent mistakes (true -> predicted):")
for (t, p), n in errors.items():
    print(f"  {t:20s} -> {p:20s} {n}")

# %% [notebook cell 105]
wrong = test_pred != yte
err = pd.DataFrame({"participant": subj_te_final.values, "activity": np.array(names6)[yte], "wrong": wrong})
print("Error rate by participant and activity:")
print(err.pivot_table(index="participant", columns="activity", values="wrong", aggfunc="mean").round(2).to_string())

confidence = test_prob.max(axis=1)
print(f"\nTotal errors: {wrong.sum()} of {len(yte)}")
print(f"Median confidence when right: {np.median(confidence[~wrong]):.4f} | when wrong: {np.median(confidence[wrong]):.4f}")
print(f"Share of errors made with more than 90% confidence: {(confidence[wrong] > 0.9).mean():.3f}")

# %% [markdown]
# ## 7.1 Which kind of information matters?
# 
# A Random Forest is used here **only for interpretation** (its `feature_importances_`), fitted on the training participants. This is a separate interpretation fit; its importances describe the forest, not the neural network.

# %% [notebook cell 107]
from sklearn.ensemble import RandomForestClassifier
forest = RandomForestClassifier(random_state=SEED, n_jobs=-1).fit(X_fit, y_fit)
imp = pd.DataFrame({"importance": forest.feature_importances_, "name": feature_names.values})
imp["source"] = np.select([imp.name.str.startswith("angle"), imp.name.str.contains("Gravity"), imp.name.str.contains("Gyro")],
                          ["angle", "gravity (orientation)", "gyroscope"], default="body acceleration")
print(imp.groupby("source").importance.sum().sort_values(ascending=False).round(3))
print("\nTop 10 features:")
print(imp.sort_values("importance", ascending=False).head(10)[["name", "importance"]].to_string(index=False))

# %% [markdown]
# ## 7.2 Interpretation
# 
# **Main error: sitting predicted as standing** (102 of 199 test errors). Both are still postures, and a phone at the waist may be tilted in nearly the same way. Sitting recall is only 0.786. It affects some people far more than others (45% of sitting windows wrong for participant 12, 3% for participant 24).
# 
# **Second pattern: the walking activities** are mixed up, mainly downstairs as upstairs. Participant 20 has a 36% error rate on walking downstairs.
# 
# **Confidence is a warning:** when wrong, the median confidence is still 0.86, and 45% of errors come with more than 90% confidence. A high softmax value does not guarantee a correct answer.
# 
# **What information matters:** in the interpretation forest, body acceleration (0.41) and gravity/orientation (0.34) carry most of the importance, and the top 10 features are all about gravity direction. This fits the idea that orientation separates the postures, but it describes the forest, not our network.
# 
# **Limitations:**
# - 30 volunteers in a controlled study, one phone position (waist).
# - Only 6 activities; anything else will still be forced into one of them.
# - One random seed, and one validation split.
# - We use ready-made features, so the app would need to compute the same 561 values from the raw sensors.

# %% [markdown]
# # Task 8: Deployment, Drift and Monitoring
# 
# ## 8.1 Is the model small and fast enough?

# %% [notebook cell 110]
final_path = MODEL_DIR / "final-model.keras"
final_model.save(final_path)                       # full model, including Nadam's optimizer state

# What a phone would ship: weights only, no optimizer state
# Fresh, uncompiled copy of the same layers (saving it stores no optimizer state)
deploy_model = keras.Sequential([keras.Input(shape=(final_model.input_shape[1],))] +
                                [type(layer).from_config(layer.get_config()) for layer in final_model.layers])
deploy_model.set_weights(final_model.get_weights())
deploy_path = MODEL_DIR / "final-model-inference.keras"
deploy_model.save(deploy_path)
assert np.allclose(deploy_model.predict(prepare(X_val), verbose=0), final_model.predict(prepare(X_val), verbose=0))
one = prepare(X_val.iloc[:1])
_ = final_model(one, training=False)
times = []
for _i in range(50):
    t0 = time.perf_counter()
    _ = final_model(one, training=False)
    times.append(time.perf_counter() - t0)
print(f"Parameters: {final_model.count_params():,}")
print(f"Saved file with optimizer state: {final_path.stat().st_size / 1e6:.2f} MB")
print(f"Inference file (what would ship): {deploy_path.stat().st_size / 1e6:.2f} MB")
print(f"Median time for one window on this computer: {np.median(times) * 1000:.2f} ms (a new window arrives every 1.28 s)")
print("This is not a smartphone measurement.")
import joblib
joblib.dump({"scaler": nn_scaler, "pca": nn_pca if final_uses_pca else None, "pca_scaler": sc_p if final_uses_pca else None, "activity_labels": dict(activity_labels)}, MODEL_DIR / "nn-preprocessing.joblib")
joblib.dump(pipeline_svc, MODEL_DIR / "linear-svc.joblib")


# %% [markdown]
# ## 8.2 Fallback when the model is unsure
# 
# If the highest softmax probability is below a threshold, the app answers "unsure" instead of guessing. The threshold is studied on **validation** data only.

# %% [notebook cell 112]
val_prob = final_model.predict(prepare(X_val), verbose=0)
rows = []
for th in [0.0, 0.6, 0.8, 0.9, 0.95, 0.99]:
    keep = val_prob.max(axis=1) >= th
    rows.append({"threshold": th, "share answered": keep.mean(),
                 "accuracy on answered": accuracy_score(yva[keep], val_prob[keep].argmax(axis=1))})
print(pd.DataFrame(rows).round(4).to_string(index=False))

# %% [markdown]
# ## 8.2b The same fallback for LinearSVC
# 
# We recommend LinearSVC for release, but it has no probabilities, so the "unsure" rule above does not apply to it directly.
# We calibrate it with `CalibratedClassifierCV`, using folds **by participant** on the 15 training people, and repeat the threshold study on validation.

# %% [notebook cell 114]
from sklearn.calibration import CalibratedClassifierCV
from sklearn.model_selection import GroupKFold

groups_fit = subj_train_full[~is_val].values
folds = list(GroupKFold(n_splits=5).split(X_fit, y_fit, groups_fit))
svc_cal = CalibratedClassifierCV(Pipeline([("scaler", StandardScaler()),
                    ("model", LinearSVC(random_state=SEED, max_iter=10000))]), cv=folds)
for fit_idx, cal_idx in folds:
    assert not set(groups_fit[fit_idx]) & set(groups_fit[cal_idx])
svc_cal.fit(X_fit, y_fit)
svc_prob = svc_cal.predict_proba(X_val)
svc_val_pred = svc_cal.classes_[svc_prob.argmax(axis=1)]
rows = []
for th in [0.0, 0.6, 0.8, 0.9, 0.95, 0.99]:
    keep = svc_prob.max(axis=1) >= th
    rows.append({"threshold": th, "share answered": keep.mean(),
                 "accuracy on answered": accuracy_score(y_val[keep], svc_val_pred[keep]) if keep.any() else np.nan})
print(pd.DataFrame(rows).round(4).to_string(index=False))

pd.DataFrame(rows).to_csv(RESULTS_DIR / "08-svc-calibration.csv", index=False)

joblib.dump(svc_cal, MODEL_DIR / "calibrated-linear-svc.joblib")


# %% [markdown]
# ## 8.3 Monte Carlo dropout
# 
# Using the dropout network (E11), we keep dropout switched on and predict each validation window 30 times. A large spread between the runs signals uncertainty.

# %% [notebook cell 116]
keras.utils.set_random_seed(SEED)
samples = np.stack([models["E11"](Xva, training=True).numpy() for _ in range(30)])
mean_prob = samples.mean(axis=0)
pred_mc = mean_prob.argmax(axis=1)
spread = samples.std(axis=0)[np.arange(len(yva)), pred_mc]
print(f"MC dropout validation accuracy: {accuracy_score(yva, pred_mc):.4f}")
print(f"Mean spread when right: {spread[pred_mc == yva].mean():.4f} | when wrong: {spread[pred_mc != yva].mean():.4f}")

# %% [markdown]
# ## 8.4 A simple drift check
# 
# For each test participant we measure how far their average feature values are from the training average (in training standard deviations). The same measure could be tracked per user after release.

# %% [notebook cell 118]
Zte = nn_scaler.transform(X_te_final)
drift = pd.Series({int(s): np.abs(Zte[(subj_te_final == s).values].mean(axis=0)).mean()
                   for s in np.sort(subj_te_final.unique())}, name="drift score")
print(pd.concat([drift, per_person.nn_accuracy], axis=1).sort_values("drift score", ascending=False).round(3))

# %% [markdown]
# ## 8.5 Deployment, monitoring and retraining plan
# 
# **Feasibility:** 66,906 parameters, about 0.27 MB of float32 weights (the full saved model may also include optimizer state, which a phone does not need) ; laptop inference latency is measured by Task 8.1, with a new window every 1.28 s. This suggests it is small enough for a phone, but it has **not** been measured on one. Computing the 561 features on the phone also costs time.
# 
# Given the test results, **LinearSVC is the better candidate to ship today**: it is more accurate on new people, smaller and simpler.
# 
# **Fallback:** answer "unsure" below a confidence threshold. For LinearSVC this uses the calibrated probabilities from 8.2b. For the recorded neural network (not LinearSVC), a threshold of 0.90 answered 92% of windows with 98.9% accuracy (against 96.6% when answering everything). The calibrated SVC threshold must be evaluated afresh. Monte Carlo dropout also helps: the spread is about 6 times larger on wrong predictions (0.210) than on right ones (0.036).
# 
# **Drift and monitoring:**
# 
# | Watch | Signal | Action |
# |---|---|---|
# | Input drift | Feature averages move away from training values | Investigate the device, phone position or user group |
# | Share of "unsure" answers | Rises over time | Collect examples for review |
# | Predicted activity mix | Changes suddenly | Check for a sensor or software change |
# | Accuracy on a small labelled sample (with consent) | Drops, especially sitting/standing | Retrain |
# 
# Our simple drift score did **not** line up with accuracy on the test people (the highest-drift participant still scored 94%), so it can only raise a question, not prove a problem.
# 
# **Users, devices and placement:** all data come from one phone model worn at the waist. A phone in a pocket, bag or hand, a smartwatch, or a sensor with a different sampling rate would change the features, so the model must be re-validated on each new device and placement before release.
# 
# **Further validation needed:** a field study with new people, several phone models and real-life positions, measured on an actual phone (speed and battery), with labels collected under consent.
# 
# **Retraining:** add new labelled people, keep splitting by participant, and compare the new model with the old one on people neither has seen before replacing it.
# 
# **Responsible use:** movement data is personal. Collect it with consent, keep it on the device where possible, and do not use these predictions for medical or safety decisions without further validation.

# %% [markdown]
# # Final Reflection
# 
# 1. **The features did most of the work.** Linear models already reached about 0.95, so there was little left for a neural network to add.
# 2. **Validation gains can disappear.** The network was ahead on validation (0.964 against 0.955) and behind on test (0.932 against 0.952).
# 3. **More complexity did not mean better results.** PCA, dropout, L2 and a larger tuned network all scored lower than the plain self-normalizing network.
# 4. **Who you test on matters** more than which small change you make: accuracy varies by about 14 points between people.
# 5. **Was deep learning justified?** Not on this evidence. For these ready-made features we would choose the simpler model.
# 6. **Decisions with the biggest impact:** splitting by participant (a random split would have shown 0.983 instead of 0.955), using macro F1, and touching the test set only once.
# 7. **Recommended for deployment:** LinearSVC with calibrated probabilities and an "unsure" threshold (8.2b), because it was more accurate on new people, smaller and simpler.
# 8. **What we would do next:** compare models with grouped cross-validation over the 21 training people and several random seeds, to get a steadier estimate before choosing.
