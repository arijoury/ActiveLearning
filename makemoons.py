import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import make_moons
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score

# --- Uncertainty + Diversity helpers ---
def uncertainty_scores(clf, X, model_type):
    if model_type == "svm":
        # use probabilities if available; fall back to sigmoid of decision function if needed
        if hasattr(clf, "predict_proba"):
            p = clf.predict_proba(X)[:, 1]
        else:
            z = clf.decision_function(X)
            p = 1 / (1 + np.exp(-z))
    else:  # logreg
        p = clf.predict_proba(X)[:, 1]
    return p * (1 - p)  # peaks at 0.5

def repulsion_bonus(Xp, X_labeled, a=1e-4, cutoff=0.01):
    if X_labeled.size == 0:
        return np.zeros(len(Xp))
    d2 = ((Xp[:, None, :] - X_labeled[None, :, :])**2).sum(axis=2).min(axis=1)
    bonus = np.where(d2 < cutoff, -a / (a + d2), 0.0)
    return -bonus  # higher => more diverse

# --- One experiment run ---
def run_once(seed=0, model="svm", steps=40, batch_k=5, init_n=10, alpha=0.7):
    # data
    X, y = make_moons(n_samples=2000, noise=0.15, random_state=42)
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3, random_state=seed)
    n = len(Xtr)
    rng = np.random.default_rng(seed)

    # model factory
    def make_clf():
        if model == "svm":
            return SVC(kernel="rbf", C=0.4, gamma="scale", probability=True, random_state=seed)
        else:
            return LogisticRegression(max_iter=2000)

    def fit_and_score(idx):
        clf = make_clf()
        clf.fit(Xtr[idx], ytr[idx])
        return clf, accuracy_score(yte, clf.predict(Xte))

    pool_idx = np.arange(n)
    labeled_al = rng.choice(pool_idx, size=init_n, replace=False)
    labeled_rand = labeled_al.copy()

    acc_al, acc_rand = [], []
    for _ in range(steps):
        # --- AL path ---
        clf_al, s_al = fit_and_score(labeled_al)
        acc_al.append(s_al)

        pool_mask = np.ones(n, dtype=bool); pool_mask[labeled_al] = False
        pool = np.where(pool_mask)[0]
        u = uncertainty_scores(clf_al, Xtr[pool], model)
        div = repulsion_bonus(Xtr[pool], Xtr[labeled_al])
        score = u + alpha * div
        pick = pool[np.argsort(-score)[:batch_k]]
        labeled_al = np.r_[labeled_al, pick]

        # --- Random baseline ---
        clf_r, s_r = fit_and_score(labeled_rand)
        acc_rand.append(s_r)
        pool_mask_r = np.ones(n, dtype=bool); pool_mask_r[labeled_rand] = False
        pool_r = np.where(pool_mask_r)[0]
        pick_r = rng.choice(pool_r, size=batch_k, replace=False)
        labeled_rand = np.r_[labeled_rand, pick_r]

    xs = np.arange(steps) * batch_k + init_n
    return xs, np.array(acc_al), np.array(acc_rand)

# --- Average over multiple seeds ---
seeds = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]        # 10 runs
xs, als, rands = None, [], []
for s in seeds:
    x, a, r = run_once(seed=s, model="svm", steps=40, batch_k=5, init_n=10, alpha=0.5)
    xs = x if xs is None else xs
    als.append(a); rands.append(r)

als = np.vstack(als); rands = np.vstack(rands)
al_mean, al_std = als.mean(axis=0), als.std(axis=0)
rand_mean, rand_std = rands.mean(axis=0), rands.std(axis=0)

# --- Plot mean ± std ---
plt.figure(figsize=(6.2,4.2))
plt.plot(xs, al_mean, label="Active Learning (mean)")
plt.fill_between(xs, al_mean - al_std, al_mean + al_std, alpha=0.2)
plt.plot(xs, rand_mean, label="Random (mean)")
plt.fill_between(xs, rand_mean - rand_std, rand_mean + rand_std, alpha=0.2)
plt.xlabel("Labeled points used"); plt.ylabel("Test accuracy")
plt.title("Active Learning vs Random — mean ± std over {} runs".format(len(seeds)))
plt.legend(); plt.tight_layout(); plt.show()

