

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    classification_report, confusion_matrix, roc_auc_score, roc_curve,
    precision_recall_curve, average_precision_score
)
from sklearn.inspection import permutation_importance

# ---------------------------
#  Configuration
# ---------------------------
USE_SYNTHETIC = True       # <- set to False if you upload a CSV
CSV_PATH = "dataset.csv"  # uploaded file name

RANDOM_STATE = 42
np.random.seed(RANDOM_STATE)

# ---------------------------
#  Data Loading
# ---------------------------
def make_synthetic(n=15000, n_courses=8):   # CHANGED from 1200 to 15000
    # realistic-ish synthetic LMS data
    course_ids = [f"C{c:03d}" for c in range(1, n_courses+1)]
    genders = ["M", "F", "O"]
    difficulties = ["easy","medium","hard"]
    cats = ["DataSci","ML","Web","Math","Biz","Lang"]

    df = pd.DataFrame({
        "student_id": [f"S{i:05d}" for i in range(1, n+1)],
        "course_id": np.random.choice(course_ids, n),
        "course_category": np.random.choice(cats, n),
        "course_difficulty": np.random.choice(difficulties, n, p=[0.35,0.45,0.20]),
        "gender": np.random.choice(genders, n, p=[0.47,0.47,0.06]),
        "age": np.random.normal(26, 5, n).round().clip(16, 65).astype(int),

        # engagement (weekly)
        "time_spent_week": np.random.gamma(5, 2, n),          # hours
        "num_sessions_week": np.random.poisson(6, n).clip(0, 30),
        "forum_posts": np.random.poisson(1.2, n).clip(0, 30),

        # early 2 weeks engagement
        "first2w_time": np.random.gamma(4, 2, n),
        "first2w_sessions": np.random.poisson(8, n).clip(0, 60),

        # assignments & quizzes
        "assignments_total": np.random.randint(4, 12, n),
        "quiz_mean": np.random.normal(68, 12, n).clip(0, 100),
    })

    # assignments submitted correlated with engagement
    base_ratio = np.clip(
        0.25 + 0.02*df["time_spent_week"] + 0.015*df["num_sessions_week"] + np.random.normal(0,0.08,n),
        0, 1
    )
    df["assignments_submitted"] = (df["assignments_total"] * base_ratio).round().astype(int).clip(0)

    # final grade influenced by time/assignments/quiz difficulty
    diff_penalty = df["course_difficulty"].map({"easy": +4, "medium": 0, "hard": -4})
    df["final_grade"] = (
        0.25*df["quiz_mean"]
        + 2.0*df["assignments_submitted"]
        + 1.4*df["time_spent_week"]
        + 0.7*df["num_sessions_week"]
        + diff_penalty
        + np.random.normal(0, 8, n)
    ).clip(0, 100)

    # dropout probability depends on low early engagement / low assignments / hard course
    risk_logit = (
        -2.3
        - 0.08*df["first2w_time"]
        - 0.05*df["first2w_sessions"]
        - 0.25*(df["assignments_submitted"]/df["assignments_total"].replace(0,1))
        - 0.02*df["forum_posts"]
        + df["course_difficulty"].map({"easy": -0.2, "medium": 0.0, "hard": 0.45})
        + np.random.normal(0, 0.6, n)
    )
    prob = 1/(1+np.exp(-risk_logit))
    df["dropout_flag"] = (np.random.rand(n) < prob).astype(int)

    # sprinkle some missing values like real logs
    for col in ["quiz_mean","final_grade"]:
        m = np.random.rand(n) < 0.05
        df.loc[m, col] = np.nan

    return df

def load_data():
    if USE_SYNTHETIC:
        return make_synthetic()
    else:
        if not os.path.exists(CSV_PATH):
            raise FileNotFoundError(f"{CSV_PATH} not found. Upload it or set USE_SYNTHETIC=True.")
        return pd.read_csv(CSV_PATH)

df = load_data()
print(" Data shape:", df.shape)
display(df.head())

# ---------------------------
#  Cleaning & Preprocessing (light)
# ---------------------------
# fill quiz_mean/final_grade using course-wise medians, then global median
for col in ["quiz_mean", "final_grade"]:
    if col in df.columns:
        df[col] = df.groupby("course_id")[col].transform(lambda s: s.fillna(s.median()))
        df[col] = df[col].fillna(df[col].median())

# clip plausible ranges
if "quiz_mean" in df.columns: df["quiz_mean"] = df["quiz_mean"].clip(0, 100)
if "final_grade" in df.columns: df["final_grade"] = df["final_grade"].clip(0, 100)

# create an early assignment completion ratio (avoid div by zero)
assign_ratio = (df["assignments_submitted"] / df["assignments_total"].replace(0, np.nan)).fillna(0)
df["assign_ratio"] = assign_ratio

# ---------------------------
#  EDA
# ---------------------------

# (A) Dropout distribution bar chart
drop_counts = df["dropout_flag"].value_counts().reindex([0,1]).fillna(0).astype(int)
plt.figure(figsize=(5,4))
plt.bar(["Active (0)","Dropout (1)"], drop_counts.values)
plt.title("Dropout vs Active Count")
plt.ylabel("Count")
plt.tight_layout()
plt.show()

# (B) Correlation heatmap (numeric only)
num_cols_for_corr = [
    c for c in [
        "time_spent_week","num_sessions_week","forum_posts",
        "first2w_time","first2w_sessions","assignments_total",
        "assignments_submitted","assign_ratio","quiz_mean","final_grade","age","dropout_flag"
    ] if c in df.columns
]
corr = df[num_cols_for_corr].corr()
plt.figure(figsize=(10,7))
sns.heatmap(corr, annot=True, cmap="coolwarm", fmt=".2f")
plt.title("Correlation Heatmap (Numeric Features)")
plt.tight_layout()
plt.show()

# (C) Scatter: time spent vs final grade + trendline
if {"time_spent_week","final_grade"}.issubset(df.columns):
    x = df["time_spent_week"].values
    y = df["final_grade"].values
    plt.figure(figsize=(6,4))
    plt.scatter(x, y, alpha=0.6)
    # trendline
    m, b = np.polyfit(x, y, 1)
    xs = np.linspace(x.min(), x.max(), 100)
    plt.plot(xs, m*xs+b, linestyle="--")
    plt.title("Time Spent per Week vs Final Grade")
    plt.xlabel("Hours per Week")
    plt.ylabel("Final Grade")
    plt.tight_layout()
    plt.show()

# (D) Course engagement boxplot (if course_id exists)
if "course_id" in df.columns and "time_spent_week" in df.columns:
    # order courses by median engagement
    medians = df.groupby("course_id")["time_spent_week"].median().sort_values(ascending=False)
    order = medians.index.tolist()[:10]  # top 10 if many
    plt.figure(figsize=(10,5))
    sns.boxplot(data=df[df["course_id"].isin(order)], x="course_id", y="time_spent_week")
    plt.title("Engagement (Time Spent/Week) by Course")
    plt.xlabel("Course ID")
    plt.ylabel("Hours per Week")
    plt.tight_layout()
    plt.show()

# ---------------------------
#  Predictive Modeling: Dropout Risk
# ---------------------------
target = "dropout_flag"

# numeric + categorical features
features_num = [c for c in [
    "time_spent_week","num_sessions_week","forum_posts","first2w_time","first2w_sessions",
    "assignments_total","assignments_submitted","assign_ratio","quiz_mean","final_grade","age"
] if c in df.columns]

features_cat = [c for c in ["course_id","course_category","course_difficulty","gender"] if c in df.columns]

X = df[features_num + features_cat]
y = df[target].astype(int)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
)

preproc = ColumnTransformer(
    transformers=[
        ("num", StandardScaler(), features_num),
        ("cat", OneHotEncoder(handle_unknown="ignore"), features_cat)
    ]
)

models = {
    "LogReg": LogisticRegression(max_iter=1000, class_weight="balanced", random_state=RANDOM_STATE),
    "RandomForest": RandomForestClassifier(
        n_estimators=350, max_depth=None, min_samples_split=4, min_samples_leaf=2,
        class_weight="balanced_subsample", n_jobs=-1, random_state=RANDOM_STATE
    )
}

results = []

for name, clf in models.items():
    pipe = Pipeline([("prep", preproc), ("clf", clf)])
    pipe.fit(X_train, y_train)

    proba = pipe.predict_proba(X_test)[:,1]
    pred = (proba >= 0.5).astype(int)

    # metrics
    cm = confusion_matrix(y_test, pred)
    report = classification_report(y_test, pred, output_dict=True, zero_division=0)
    roc_auc = roc_auc_score(y_test, proba)
    prec_curve, rec_curve, thr = precision_recall_curve(y_test, proba)
    ap = average_precision_score(y_test, proba)

    results.append({
        "model": name,
        "accuracy": report["accuracy"],
        "precision_1": report["1"]["precision"],
        "recall_1": report["1"]["recall"],
        "f1_1": report["1"]["f1-score"],
        "roc_auc": roc_auc,
        "avg_precision": ap
    })

    # Confusion matrix plot
    plt.figure(figsize=(4.5,4))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False)
    plt.title(f"{name} - Confusion Matrix")
    plt.xlabel("Predicted"); plt.ylabel("Actual")
    plt.tight_layout()
    plt.show()

    # ROC curve
    fpr, tpr, _ = roc_curve(y_test, proba)
    plt.figure(figsize=(5,4))
    plt.plot(fpr, tpr, label=f"{name} (AUC={roc_auc:.3f})")
    plt.plot([0,1],[0,1],'--', color='gray')
    plt.xlabel("False Positive Rate"); plt.ylabel("True Positive Rate")
    plt.title(f"{name} - ROC Curve"); plt.legend(); plt.tight_layout(); plt.show()

    # Precision-Recall curve
    plt.figure(figsize=(5,4))
    plt.plot(rec_curve, prec_curve, label=f"{name} (AP={ap:.3f})")
    plt.xlabel("Recall"); plt.ylabel("Precision")
    plt.title(f"{name} - Precision-Recall Curve"); plt.legend(); plt.tight_layout(); plt.show()

# show table of model metrics
print("📈 Model Comparison:")
display(pd.DataFrame(results).sort_values("roc_auc", ascending=False).reset_index(drop=True))

# choose best by ROC AUC
best = max(results, key=lambda r: r["roc_auc"])["model"]
print(f" Best model: {best}")

# ---------------------------
#  Feature Importance (Permutation on best model)
# ---------------------------
best_pipe = Pipeline([("prep", preproc), ("clf", models[best])])
best_pipe.fit(X_train, y_train)

try:
    perm = permutation_importance(best_pipe, X_test, y_test, n_repeats=10, random_state=RANDOM_STATE, n_jobs=-1)
    # Build processed feature names:
    ohe = best_pipe.named_steps["prep"].named_transformers_["cat"]
    num_names = features_num
    if features_cat:
        cat_names = list(ohe.get_feature_names_out(features_cat))
    else:
        cat_names = []
    feat_names = num_names + cat_names

    imp_df = pd.DataFrame({
        "feature": feat_names,
        "importance": perm.importances_mean[:len(feat_names)]
    }).sort_values("importance", ascending=False).head(15)

    plt.figure(figsize=(8,6))
    plt.barh(imp_df["feature"][::-1], imp_df["importance"][::-1])
    plt.title("Top Features (Permutation Importance)")
    plt.tight_layout(); plt.show()
except Exception as e:
    print("Permutation importance not available:", e)

# ---------------------------
# Early Warning Signals
# ---------------------------
# score every student with best model
full_proba = best_pipe.predict_proba(X)[:,1]
df["_risk"] = full_proba

# heuristics for early signals
signals = []
if "first2w_time" in df.columns:
    median_early = df["first2w_time"].median()
    dr_low = df.loc[df["first2w_time"] < median_early, "dropout_flag"].mean()
    dr_high = df.loc[df["first2w_time"] >= median_early, "dropout_flag"].mean()
    signals.append(f"Below-median early time => dropout rate {dr_low*100:.1f}% vs {dr_high*100:.1f}% above-median.")

if "assign_ratio" in df.columns:
    med_ar = df["assign_ratio"].median()
    dr_low = df.loc[df["assign_ratio"] < med_ar, "dropout_flag"].mean()
    dr_high = df.loc[df["assign_ratio"] >= med_ar, "dropout_flag"].mean()
    signals.append(f"Low assignment completion => dropout rate {dr_low*100:.1f}% vs {dr_high*100:.1f}% high completion.")

if "forum_posts" in df.columns:
    zero_forum = df["forum_posts"] == 0
    dr_zero = df.loc[zero_forum, "dropout_flag"].mean()
    dr_non = df.loc[~zero_forum, "dropout_flag"].mean()
    signals.append(f"No forum activity => dropout rate {dr_zero*100:.1f}% vs {dr_non*100:.1f}% with activity.")

print("\n Early Warning Signals:")
for s in signals: print("•", s)

# list top 10 high-risk learners
cols_show = [c for c in ["student_id","course_id","course_difficulty","time_spent_week","assign_ratio","forum_posts","final_grade"] if c in df.columns]
top_risk = df.sort_values("_risk", ascending=False).head(10)[cols_show + ["_risk","dropout_flag"]]
print("\n Top 10 High-Risk Students (model score):")
display(top_risk.style.format({"_risk":"{:.2f}"}))
