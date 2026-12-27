from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, StratifiedKFold, GridSearchCV, cross_val_score
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, precision_score,
    recall_score, f1_score, roc_auc_score, average_precision_score, confusion_matrix,
    RocCurveDisplay, PrecisionRecallDisplay)
import joblib

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
RESULTS = ROOT / "results"
RESULTS.mkdir(exist_ok=True)
DATA.mkdir(exist_ok=True)
SOURCE = "https://archive.ics.uci.edu/ml/machine-learning-databases/wine-quality/winequality-red.csv"
if not (DATA / "winequality-red.csv").exists():
    pd.read_csv(SOURCE, sep=";").to_csv(DATA / "winequality-red.csv", sep=";", index=False)
df = pd.read_csv(DATA / "winequality-red.csv", sep=";")
features = list(df.columns.drop("quality"))
X = df[features]
y = (df["quality"] >= 7).astype(int)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=.2, stratify=y, random_state=42)
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
grid = GridSearchCV(RandomForestClassifier(random_state=42, bootstrap=True, oob_score=False,
    class_weight="balanced", n_jobs=1),
    {"n_estimators":[150,300], "max_depth":[None,8], "min_samples_split":[2,5]},
    scoring="balanced_accuracy", cv=cv, n_jobs=1, refit=True)
grid.fit(X_train, y_train)
model = grid.best_estimator_.set_params(oob_score=True)
model.fit(X_train, y_train)
# Evaluate the fixed tuned configuration across training folds as an estimate;
# selection used these folds, so the independent holdout is the primary result.
cv_scores = cross_val_score(model, X_train, y_train, cv=cv, scoring="balanced_accuracy")
prob = model.predict_proba(X_test)[:,1]
pred = (prob >= .5).astype(int)
cm = confusion_matrix(y_test, pred, labels=[0,1])
metrics = dict(rows=len(df), premium=int(y.sum()), standard=int((y==0).sum()),
    train_rows=len(X_train), test_rows=len(X_test), threshold=.5,
    accuracy=accuracy_score(y_test,pred), balanced_accuracy=balanced_accuracy_score(y_test,pred),
    precision=precision_score(y_test,pred,zero_division=0), recall=recall_score(y_test,pred,zero_division=0),
    f1=f1_score(y_test,pred,zero_division=0), roc_auc=roc_auc_score(y_test,prob),
    average_precision=average_precision_score(y_test,prob), oob_accuracy=model.oob_score_,
    cv_balanced_accuracy_mean=float(cv_scores.mean()), cv_balanced_accuracy_std=float(cv_scores.std()),
    best_cv_balanced_accuracy=float(grid.best_score_), best_params=grid.best_params_,
    confusion_matrix=cm.tolist())
(RESULTS/"metrics.json").write_text(json.dumps(metrics,indent=2))
pd.DataFrame({"feature":features,"importance":model.feature_importances_}).sort_values("importance",ascending=False).to_csv(RESULTS/"feature_importance.csv",index=False)
pd.DataFrame({"actual":y_test.to_numpy(),"probability":prob,"predicted":pred}).to_csv(RESULTS/"test_predictions.csv",index=False)
joblib.dump({"model":model,"features":features},RESULTS/"wine_forest.joblib")
df.sample(30,random_state=42).to_csv(DATA/"wine_sample.csv",index=False)
sns.set_theme(style="whitegrid")
fig,ax=plt.subplots(figsize=(8,4))
sns.heatmap(df.corr(numeric_only=True),cmap="coolwarm",center=0,ax=ax)
ax.set_title("Chemical feature and quality correlations")
fig.tight_layout(); fig.savefig(RESULTS/"correlation.png",dpi=150); plt.close(fig)
fig,ax=plt.subplots(figsize=(7,4))
y.value_counts().sort_index().plot.bar(ax=ax,color=["#427b99","#a64363"],rot=0)
ax.set_xticklabels(["Standard (<7)","Premium (≥7)"]); ax.set_ylabel("Wine samples")
ax.set_title("Observed quality classes")
for c in ax.containers: ax.bar_label(c)
fig.tight_layout();fig.savefig(RESULTS/"class_balance.png",dpi=150);plt.close(fig)
fig,ax=plt.subplots(figsize=(7,5))
imp=pd.Series(model.feature_importances_,index=features).sort_values()
imp.plot.barh(ax=ax,color="#427b99");ax.set_xlabel("Mean decrease in impurity");ax.set_title("Random Forest feature importance")
fig.tight_layout();fig.savefig(RESULTS/"feature_importance.png",dpi=150);plt.close(fig)
fig,ax=plt.subplots(figsize=(5,4))
sns.heatmap(cm,annot=True,fmt="d",cmap="Blues",xticklabels=["Standard","Premium"],yticklabels=["Standard","Premium"],ax=ax)
ax.set(xlabel="Predicted",ylabel="Actual",title="Held-out confusion matrix")
fig.tight_layout();fig.savefig(RESULTS/"confusion_matrix.png",dpi=150);plt.close(fig)
fig,axes=plt.subplots(1,2,figsize=(10,4))
RocCurveDisplay.from_predictions(y_test,prob,ax=axes[0],name="Random Forest")
PrecisionRecallDisplay.from_predictions(y_test,prob,ax=axes[1],name="Random Forest")
fig.tight_layout();fig.savefig(RESULTS/"roc_pr.png",dpi=150);plt.close(fig)
tree_probs=np.array([t.predict_proba(X_test.to_numpy())[:,1] for t in model.estimators_])
fig,ax=plt.subplots(figsize=(7,4))
ax.hist(tree_probs.std(axis=0),bins=25,color="#a64363")
ax.set(xlabel="Standard deviation of tree premium probabilities",ylabel="Test wines",title="Tree disagreement across held-out wines")
fig.tight_layout();fig.savefig(RESULTS/"tree_variance.png",dpi=150);plt.close(fig)

def predict_grade(chemical_values, threshold=.5):
    """Return premium probability and grade for one or more chemical records."""
    if not 0 <= threshold <= 1: raise ValueError("threshold must be in [0,1]")
    frame=pd.DataFrame(chemical_values)
    if set(frame.columns) != set(features): raise ValueError("Provide all chemical features")
    p=model.predict_proba(frame[features])[:,1]
    return pd.DataFrame({"premium_probability":p,"grade":np.where(p>=threshold,"premium","standard")})
print(json.dumps(metrics,indent=2))
print(predict_grade(X_test.iloc[:3].to_dict("records")))
