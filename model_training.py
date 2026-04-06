from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.metrics import confusion_matrix, roc_auc_score, precision_recall_fscore_support

def train_isolation_forest(X_train):
    model = IsolationForest(
        n_estimators=200,
        max_samples=4096,
        contamination=0.08,
        random_state=7,
        n_jobs=-1
    )
    model.fit(X_train)
    return model

def train_random_forest(X_train, y_train):
    clf = RandomForestClassifier(
        n_estimators=500,
        max_depth=16,
        min_samples_leaf=5,
        random_state=7,
        n_jobs=-1
    )
    clf.fit(X_train, y_train)
    return clf

def eval_binary(clf, X_test, y_test):

    if hasattr(clf, "predict_proba"):
        y_score = clf.predict_proba(X_test)[:, 1]
    else:

        y_score = -clf.score_samples(X_test)

    y_pred = (y_score >= np.quantile(y_score, 0.92)).astype(int)
    cm = confusion_matrix(y_test, y_pred)
    prec, rec, f1, _ = precision_recall_fscore_support(y_test, y_pred, average="binary")
    auc = roc_auc_score(y_test, y_score)

    return {"cm": cm, "precision": prec, "recall": rec, "f1": f1, "auc": auc}
