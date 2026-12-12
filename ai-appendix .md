# AI Appendix: Problem Set 5, Phase 4 (Task 4.1: Uplift, properly)

**Model used:** Claude Sonnet 5.5

---

## Version 1 prompt (the prompt from the assignment, sent as written)

```
[Prep] Act as a data scientist who has deployed uplift models for retention
targeting and has seen them fail.
[Request] I have a churn model and simulated data where the true response
to a discount is heterogeneous and uncorrelated with churn risk, and the
discount was given at random to half the customers. Implement a two-model
uplift estimator (a T-learner) -- separate models for treated and control,
differenced -- and a single-model S-learner alternative -- one model with the
discount as a feature, scored with it switched on and off -- then produce a
Qini curve comparing both against targeting by predicted churn risk.
[Iterate] scikit-learn and numpy. Reuse my feature matrix and my recorded
true uplift so I can score the estimators against truth.
[Mechanism Check] Explain what data an uplift model REQUIRES that a
churn model does not, and why fitting one on purely observational data does
not solve the identification problem I described.
[Evaluate] On my data, how much better is uplift targeting than risk
targeting, and do the two estimators recover the true heterogeneity or just
noise?
```

## Version 1 reply (raw, as it came back)

Formatting note: copied from the saved chat PDF. Tables are shown as plain text, as in the PDF.

```
Weighing whether to ask for the missing data or simulate it


I’ll check whether your feature matrix and true-uplift file are in the workspace, then build
the estimators.

Shared 2 files, used Claude Science                      Cloud computer                             +2


I couldn’t use your data. No feature matrix or recorded true-uplift file is attached, and the
project folder and Project docs are empty. I built the pipeline anyway and ran it on a
simulation matching your description, so every number below is from that stand-in and
not yours. The numbers don’t answer “how much better on my data”.
What the stand-in is. 40,000 customers with 10 features and a 50/50 random discount.
Churn risk depends on x0–x2 and true uplift on x5–x7. True uplift averages 2.0 points of
churn reduction, ranges from about −6 to +10 points (some customers are made worse
off), and its correlation with true risk is 0.01. I fit on one random half and scored the other
half (20,000 customers).
What’s in uplift_qini.py .
Estimators: T-learner (separate treated and control models, differenced), S-learner
(one model with the discount as a feature, scored on vs. off) and a churn-risk ranker,
all gradient-boosted classifiers.
Qini curves: an observed version from holdout outcomes and a noise-free version
that sums your recorded true uplift.
Plugging in your data: simulate() is the only stand-in. Replace it with your X, w
(discount), y (churned) and true-uplift array. The true-uplift array must be the

reduction in churn probability, positive meaning the discount helps.

Mechanism check.
What an uplift model needs. A churn model needs only features and a churn label
to learn P(churn | x). An uplift model needs a treatment indicator, and the treatment
must be exogenous given x. It needs both arms populated across the whole feature
space, since otherwise it extrapolates. The target is a difference of two
counterfactuals, and each customer only ever shows one of them, so you can’t
compute the label per customer. You can only estimate it from groups.
Why observational data fails. In observational data, discounts go to people for
reasons correlated with churn risk, for example retention teams target the at-risk.
The treated-versus-control gap then mixes the discount’s effect with who got it.
Adding x as features only helps if x captures every reason for assignment, and you
can’t test that. A flexible model will fit the selection pattern and report it as
heterogeneous treatment effect. Your randomization removes this problem.
The remaining problem. Randomization fixes bias but not variance. The effect is a
small difference between two noisy outcomes, so the estimators can still fit noise.

Evaluation on the stand-in. True uplift captured per 1,000 customers, with budget as the
share targeted. Treating everyone yields 20.1 per 1,000.

Targeting                           Top 20%             Top 50%       Qini area vs random, mean over 10 datasets

Oracle (true uplift)                14.5                27.4          11.3

S-learner                           9.3                 20.8          8.5 (sd 0.8)

T-learner                           8.7                 18.2          5.6 (sd 0.9)

Churn risk                          3.7                 9.4           −1.0 (sd 0.2)

Uplift vs. risk. At the 20% budget, uplift targeting captures about 2.4 to 2.5 times
what risk targeting does. Risk targeting is no better than random, because risk
carries no information about uplift here.
Surprising ranking of the two estimators. The S-learner beat the T-learner by 3.0
Qini units on average. That’s the opposite of the usual worry that S-learners shrink
the effect toward zero. It happened because the T-learner’s two separate models are
each noisier, and their errors add when differenced.
Recovering real signal. Rank correlation with true uplift is 0.49 for the T-learner
and 0.76 for the S-learner, averaged over 10 datasets. That is far outside the null:
when I shuffled treatment labels in training (20 times), both estimators’ Qini area
averaged about zero, with spread up to ±2.4 for the S-learner.
Calibration. Neither estimator is calibrated. The S-learner flattens the top deciles
(estimated about 3 points where truth runs 5.6 to 7.9) and never finds the negative-
uplift customers. The T-learner follows the slope better but overshoots in the middle
and sits at −1 point where truth is −3.9 and −2.6. So both rank usefully, but neither
gives a trustworthy per-customer effect.

Observed Qini is noisy. On the 20,000-customer holdout, the observed curves
wobble by several customers per 1,000, enough to blur the T-versus-S gap in panel a.
Panel b, scored against true uplift, is what shows the ordering cleanly.

Caveats. These numbers depend on my choices of signal strength, model settings and
sample size. With less data, or a weaker true effect, expect the null band to swallow more
of the gap. On your real data, check the permutation-null result before trusting any
estimator, and your holdout is the only honest score because you won’t have a true-uplift
curve in production.
Sent:
qini_comparison.png
uplift_qini.py

Tables saved to the results folder but not sent: seed0_summary.csv , reps10.csv ,
permutation_null.csv and calibration_by_true_uplift_decile.csv .
If you attach your feature matrix and true-uplift file, I’ll rerun everything on them.
```

**Files the AI attached to Version 1 (not in the PDF):** `qini_comparison.png`, `uplift_qini.py`. The text below is what I pasted back from the attached file `uplift_qini.py`:

```python
import numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier as HGB
from sklearn.model_selection import train_test_split
from scipy.stats import spearmanr

def simulate(n=40000, d=10, seed=0):
    """Stand-in for YOUR data: replace with X, w, y, u_true loaded from your files.
    w: 1 = discount (randomised 50/50); y: 1 = churned; u_true: true REDUCTION in churn prob."""
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, d))
    p0 = 0.10 + 0.75/(1+np.exp(-(-1.0 + 0.9*X[:,0] + 0.7*X[:,1] - 0.6*X[:,2])))   # risk: x0,x1,x2
    u = 0.02 + 0.05*np.tanh(1.5*X[:,5]) + 0.03*np.tanh(X[:,6])*(X[:,7] > 0)         # uplift: x5,x6,x7
    w = rng.binomial(1, 0.5, n)
    y = rng.binomial(1, p0 - w*u)
    return X, w, y, u, p0

def make():
    return HGB(max_iter=150, learning_rate=0.05, max_depth=3, min_samples_leaf=100, random_state=0)

def fit_scores(Xtr, wtr, ytr, Xte, risk=True):
    mt = make().fit(Xtr[wtr==1], ytr[wtr==1]); mc = make().fit(Xtr[wtr==0], ytr[wtr==0])
    out = {'T-learner': mc.predict_proba(Xte)[:,1] - mt.predict_proba(Xte)[:,1]}
    ms = make().fit(np.c_[Xtr, wtr], ytr)
    n = len(Xte)
    out['S-learner'] = (ms.predict_proba(np.c_[Xte, np.zeros(n)])[:,1]
                        - ms.predict_proba(np.c_[Xte, np.ones(n)])[:,1])
    if risk:
        out['Churn risk'] = make().fit(Xtr, ytr).predict_proba(Xte)[:,1]
    return out

def qini_curve(score, w, y):
    """Incremental retained customers if the top-k by score were treated (empirical, from RCT outcomes)."""
    o = np.argsort(-score, kind='stable'); w = w[o]; r = 1 - y[o]
    k = np.arange(1, len(w)+1); Nt = np.cumsum(w); Nc = k - Nt
    Rt = np.cumsum(r*w); Rc = np.cumsum(r*(1-w))
    ok = (Nt > 0) & (Nc > 0)
    g = np.zeros(len(w)); g[ok] = k[ok]*(Rt[ok]/Nt[ok] - Rc[ok]/Nc[ok])
    return k/len(w), g

def true_curve(score, u):
    o = np.argsort(-score, kind='stable')
    return np.arange(1, len(u)+1)/len(u), np.cumsum(u[o])

def qini_coef(frac, g, n):
    """Mean gap between curve and random-targeting line, in retained customers per 1000 customers."""
    return 1000*np.mean(g - frac*g[-1])/n

def run_rep(seed, n=40000):
    X, w, y, u, p0 = simulate(n, seed=seed)
    tr, te = train_test_split(np.arange(n), test_size=0.5, random_state=seed)
    S = fit_scores(X[tr], w[tr], y[tr], X[te])
    S['Oracle (true uplift)'] = u[te]
    return dict(S=S, w=w[te], y=y[te], u=u[te], p0=p0[te], X=X, tr=tr, te=te, wtr=w[tr], ytr=y[tr])
```

**What I did with it:** I rejected Version 1's numbers. The AI found no data, built its own 40,000-customer stand-in (`simulate()`), and reported results on that, so none of it describes my customers. I used it only to see what I needed to fix in the prompt.

---

## Version 2 prompt (revised, sent in a new chat)

```
[Prep] Act as a data scientist who has deployed uplift models for retention
targeting and has seen them fail.
[Request] I have a churn model and simulated data where the true response
to a discount is heterogeneous and uncorrelated with churn risk, and the
discount was given at random to half the customers. Implement a two-model
uplift estimator (a T-learner) -- separate models for treated and control,
differenced -- and a single-model S-learner alternative -- one model with the
discount as a feature, scored with it switched on and off -- then produce a
Qini curve comparing both against targeting by predicted churn risk.
[Iterate] scikit-learn and numpy. Reuse my feature matrix and my recorded
true uplift so I can score the estimators against truth. I have attached
customers.csv, with one row per customer. Its columns are: the features
tenure_months, logins_30d, monthly_spend, support_tickets and
auto_renewal_on (numeric) and plan and region (categorical), with missing
values in logins_30d, monthly_spend and plan; discount (1 = offered the
discount, assigned at random); churned (1 = churned); true_uplift (the
recorded true fall in churn probability the discount causes, for scoring only
and never as a feature); split ("train" or "test": fit on train, score on test); and
churn_risk (my churn model's predicted churn probability, for test rows only,
to use as the "targeting by predicted churn risk" benchmark). Use this file
and do not create any fake data. Put the final code in your reply as one code
block, not as an attached file.
[Mechanism Check] Explain what data an uplift model REQUIRES that a
churn model does not, and why fitting one on purely observational data does
not solve the identification problem I described.
[Evaluate] On my data, how much better is uplift targeting than risk
targeting, and do the two estimators recover the true heterogeneity or just
noise?
```

## What I changed, and why

1. **I described `customers.csv`, attached it, and told the AI not to make up data.** In Version 1, it could not find my data, so it created its own dataset. That meant none of its numbers were based on my customers.
2. **I asked for the code directly in the reply as one code block.** In Version 1, the code came as an attachment (`uplift_qini.py`), which made it harder to copy into my notebook and include in this appendix.

Those were the only changes I made to the prompt.

## Version 2 reply (raw, as it came back)

### Text before the code

```
I’ll start by loading the analysis skill, then inspect your file before building the
estimators.

Shared 2 files, used Claude Science, updated task                            Cloud computer 


On your test split, ranking by your churn model does worse than random. T- and S-
learners both beat random, but the observed Qini curve is too noisy to show it.
```

### Code (one code block in the reply)

Formatting note: the PDF wraps long lines, so line breaks inside a few lines were restored. No other changes.

```python
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import spearmanr
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
_trapz = getattr(np, "trapezoid", None) or np.trapz
PATH = "customers.csv"
NUM = ["tenure_months", "logins_30d", "monthly_spend", "support_tickets", "auto_renewal_on"]
CAT = ["plan", "region"]
SEED = 0
# ---------- data: fit on train, score on test; true_uplift is never a feature ----------
df = pd.read_csv(PATH)
tr = df[df.split == "train"].reset_index(drop=True)
te = df[df.split == "test"].reset_index(drop=True)
def make_pre():
    num = Pipeline([("imp", SimpleImputer(strategy="median", add_indicator=True)),  # + missingness flags
                    ("sc", StandardScaler())])
    cat = Pipeline([("imp", SimpleImputer(strategy="constant", fill_value="missing")),
                    ("oh", OneHotEncoder(handle_unknown="ignore", sparse_output=False))])
    return ColumnTransformer([("n", num, NUM), ("c", cat, CAT)])
def make_model(family):
    if family == "gbm":   # shallow, regularised trees: lots of noise, little signal
        return HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05, max_iter=150,
                                              min_samples_leaf=100, l2_regularization=1.0,
                                              random_state=SEED)
    return LogisticRegression(C=0.5, max_iter=2000)
def design(X, d, family, s_learner):
    """S-learner design: X plus discount; for the linear family also X*discount interactions
    (otherwise a logistic S-learner could only shift the logit and would have no heterogeneity)."""
    if not s_learner:
        return X
    d = np.asarray(d, float).reshape(-1, 1)
    parts = [X, d]
    if family == "logit":
        parts.append(X * d)
    return np.hstack(parts)
# ---------- estimators: each returns tau_hat = predicted FALL in churn probability ----------
def fit_predict(train, test, family):
    pre = make_pre().fit(train[NUM + CAT])
    Xtr, Xte = pre.transform(train[NUM + CAT]), pre.transform(test[NUM + CAT])
    y, d = train.churned.values, train.discount.values
    # T-learner: separate outcome models for treated and control, differenced
    m1 = clone(make_model(family)).fit(Xtr[d == 1], y[d == 1])
    m0 = clone(make_model(family)).fit(Xtr[d == 0], y[d == 0])
    tau_t = m0.predict_proba(Xte)[:, 1] - m1.predict_proba(Xte)[:, 1]
    # S-learner: one model with discount as a feature, scored with it switched on and off
    ms = clone(make_model(family)).fit(design(Xtr, d, family, True), y)
    one, zero = np.ones(len(Xte)), np.zeros(len(Xte))
    tau_s = (ms.predict_proba(design(Xte, zero, family, True))[:, 1]
             - ms.predict_proba(design(Xte, one, family, True))[:, 1])
    return tau_t, tau_s
# ---------- Qini ----------
def _order(score, seed=0):                      # descending score, ties broken at random
    rng = np.random.default_rng(seed)
    return np.lexsort((rng.random(len(score)), -np.asarray(score)))
def qini_curve(score, d, y, seed=0):
    """Q(k) = R_t(k) - R_c(k) * N_t(k) / N_c(k): incremental retained customers in the top k
    (retained = 1 - churned). Random targeting is the straight line from 0 to Q(N)."""
    o = _order(score, seed)
    d, r = np.asarray(d)[o], 1 - np.asarray(y)[o]
    Nt, Nc = np.cumsum(d), np.cumsum(1 - d)
    Rt, Rc = np.cumsum(r * d), np.cumsum(r * (1 - d))
    q = Rt - Rc * np.divide(Nt, Nc, out=np.zeros(len(d)), where=Nc > 0)
    return np.r_[0, q]
def true_curve(score, true_uplift, seed=0):
    """Noise-free counterpart: true customers saved in the top k, from recorded true_uplift."""
    return np.r_[0, np.cumsum(np.asarray(true_uplift)[_order(score, seed)])]
def area_over_random(q):                                                         # Qini coefficient: area between curve and random line
    x = np.linspace(0, 1, len(q))
    return _trapz(q - x * q[-1], x)
def truth_metrics(tau_hat, truth):
    top = np.argsort(-tau_hat)[: len(tau_hat) // 10]
    return dict(spearman=spearmanr(tau_hat, truth)[0], pearson=np.corrcoef(tau_hat, truth)[0, 1],
                top10_true_uplift=truth[top].mean(), rmse=np.sqrt(np.mean((tau_hat - truth) ** 2)),
                sd_tau_hat=tau_hat.std())
# ---------- run ----------
truth = te.true_uplift.values
risk = te.churn_risk.values                     # benchmark: highest predicted churn risk first
scores = {}
for fam in ["gbm", "logit"]:
    t, s = fit_predict(tr, te, fam)
    scores[f"T-learner ({fam})"], scores[f"S-learner ({fam})"] = t, s
scores["Churn risk"] = risk
scores["Random"] = np.random.default_rng(1).random(len(te))
scores["Oracle (true_uplift)"] = truth
rows = []
for k, sc in scores.items():
    q, tc = qini_curve(sc, te.discount, te.churned), true_curve(sc, truth)
    rows.append(dict(ranking=k, empirical_qini=area_over_random(q), true_qini=area_over_random(tc),
                     true_saved_top20pct=tc[int(.2 * len(tc))], **truth_metrics(sc, truth)))
res = pd.DataFrame(rows).set_index("ranking")
print("test mean true uplift: %.4f sd: %.4f" % (truth.mean(), truth.std()))
print(res.round(4).to_string())
res.round(4).to_csv("uplift_results.csv")
# ---------- uncertainty ----------
# (1) refit on bootstrap resamples of TRAIN (test fixed), score against true_uplift: estimator noise
def boot_true(B=40, fam="gbm"):
    rng, out = np.random.default_rng(7), []
    for _ in range(B):
        trb = tr.iloc[rng.integers(0, len(tr), len(tr))].reset_index(drop=True)
        t, s = fit_predict(trb, te, fam)
        r = {}
        for n, sc in {"T": t, "S": s}.items():
            tc = true_curve(sc, truth)
            r[n + "_top20_saved"] = tc[int(.2 * len(tc))]
            r[n + "_true_qini"] = area_over_random(tc)
            r[n + "_spearman"] = spearmanr(sc, truth)[0]
        out.append(r)
    return pd.DataFrame(out)
BT = boot_true()
print("\ntrain-refit bootstrap vs true uplift (mean [2.5%, 97.5%])")
for c in BT: print(f"{c:>14s}: {BT[c].mean():7.3f} [{BT[c].quantile(.025):7.3f}, {BT[c].quantile(.975):7.3f}]")
# (2) null distributions under random rankings: how big is pure noise?
rng = np.random.default_rng(5)
null_true = [true_curve(rng.random(len(te)), truth)[int(.2 * (len(te) + 1))] for _ in range(2000)]
null_emp = [area_over_random(qini_curve(rng.random(len(te)), te.discount, te.churned, seed=i)) for i in range(500)]
print("random ranking, true customers saved in top 20%%: mean %.2f sd %.2f" % (np.mean(null_true), np.std(null_true)))
print("random ranking, EMPIRICAL Qini coefficient:      mean %.2f sd %.2f" % (np.mean(null_emp), np.std(null_emp)))
print("test observed ATE (fall in churn): %.4f vs true mean %.4f" % (
      te[te.discount == 0].churned.mean() - te[te.discount == 1].churned.mean(), truth.mean()))
# ---------- Qini figure ----------
x = np.linspace(0, 1, len(te) + 1)
show = [("T-learner (gbm)", "T-learner", "#0072B2", "-"), ("S-learner (gbm)", "S-learner", "#E69F00", "-"),
        ("Churn risk", "Highest churn risk first", "#555555", "-"), ("Oracle (true_uplift)", "Oracle (true uplift)", "k", "--")]
fig, ax = plt.subplots(1, 2, figsize=(7.2, 3.3))
for k, lab, c, ls in show:
    ax[0].plot(x, qini_curve(scores[k], te.discount, te.churned), color=c, ls=ls, lw=1.3)
    ax[1].plot(x, true_curve(scores[k], truth), color=c, ls=ls, lw=1.3, label=lab)
ax[0].plot([0, 1], [0, qini_curve(risk, te.discount, te.churned)[-1]], color="grey", ls=":", lw=1)
ax[1].plot([0, 1], [0, truth.sum()], color="grey", ls=":", lw=1, label="Random targeting")
ax[0].set_title("Observed: noise swamps ranking"); ax[1].set_title("True uplift: risk ranking loses")
ax[0].set_ylabel("Incremental customers retained"); ax[1].set_ylabel("True customers saved")
for a in ax: a.set_xlabel("Share of customers offered discount")
ax[1].legend(loc="lower right", frameon=False)
plt.tight_layout(); plt.savefig("qini.png", dpi=300)
```

### Text after the code

```
I ran this end to end on your file (only the path differed). It reproduces every number
below. Fits use the 7,000 train rows and scoring uses the 3,000 test rows. Missing values
are median-imputed with missingness flags, and missing plan becomes its own
category. The figure (two panels: observed Qini, and the same rankings scored on
true_uplift ) and the metrics table are attached.

Mechanism check
What an uplift model needs that a churn model doesn’t. A churn model needs one
outcome per customer, because it predicts P(churn | x). An uplift model needs the
difference P(churn | x, no discount) − P(churn | x, discount). No customer ever shows
both outcomes, so it needs customers who differ in treatment and are otherwise
comparable. That means a discount assigned independently of anything that also drives
churn. Your random assignment supplies this. With it, a treated customer’s outcome
stands in for the control customer’s missing one, and the difference of the two outcome
models estimates the causal effect. Without it, the difference of the two models is only a
difference in churn rates between groups.
Why observational data doesn’t solve it. On observational data, discounts go to
customers because of something, such as being flagged as at-risk or being high-value.
The treated and control groups then differ in baseline churn, and the T- or S-learner
dutifully attributes that gap to the discount. Churn and uplift are also different quantities.
Your simulated truth has them nearly uncorrelated (−0.11 in the test rows), so a more
accurate churn model doesn’t buy more accurate uplift. Adjusting for observed
covariates only fixes confounding you measured. Anything that drove both the
assignment and the outcome and wasn’t recorded leaves the bias in place, and nothing in
the data reveals it.

Evaluation on your data
Uplift versus risk targeting. The table below shows true customers saved when the top
20% of test customers are offered the discount, using your recorded true_uplift .
Random targeting saves 10.0 customers, with a noise sd of 0.55.

Ranking                                      True customers saved (top 20%)                     Spearman with true uplift

Oracle                                       36.0                                               1.00

S-learner (GBM)                              17.6                                               0.34

T-learner (GBM)                              16.7                                               0.19

Random                                       10.0                                               −0.02

Your churn risk                              0.6                                                0.03

Risk targeting is worse than random. True uplift in your data is 0.00, 0.01 or 0.06
per customer, and it rises with monthly_spend . High-risk customers are
disproportionately low-spend, so they are the ones the discount doesn’t help.
Uplift targeting is clearly better. The learners save roughly 1.7 times what random
does and about 28 times what risk ranking does in the top 20%.
Both learners recover about half the oracle’s gain. The oracle only reaches 36.0,
since only about 24% of customers have the 0.06 uplift.

Do they recover heterogeneity or noise? There is a real signal, but it is weak and noisy.
The observed Qini curve can’t show it. A random ranking has an empirical Qini
coefficient with sd 6.6 on this test set, while the learners’ values are 5.0 (T) and −0.2
(S). Random scores happened to land at 12.3 and the oracle at 7.4. The cause is that
the test-set discount effect is 0.004, against a true mean of 0.017. With 3,000
customers and a 22% churn rate, the sampling error on that effect is the same size as
the effect.
The rankings are real but unstable. Refitting on bootstrap resamples of train (40
reps, GBM) and scoring against truth gives:

Learner                         Top-20% saved, mean [95%                                Spearman, mean [95% interval]
interval]

T-learner                       14.6 [11.7, 17.8]                                       0.16 [−0.02, 0.30]

S-learner                       15.2 [1.8, 29.5]                                        0.28 [−0.15, 0.55]

The T-learner’s interval stays above the random mean of 10.0 only at its lower end. The S-
learner’s interval runs from far below to far above it.
T and S fail differently.
T-learner: it predicts a spread of effects about three times too large (sd 0.070
versus a true 0.025). That is the noise from differencing two separately fit
models, but the ranking still tracks monthly_spend .

S-learner: it shrinks heavily toward zero (sd 0.012) because the trees can
ignore the discount column. When it does pick up the effect it ranks best, but
across resamples it sometimes doesn’t.

Caveats.
Hyperparameters were fixed up front, not tuned on true_uplift .
The logistic variants (with interaction terms for the S-learner) are in the CSV and
land close to the T-learner.
The bootstrap holds test fixed and varies only the training set.
Do not read the ranking between T and S as settled. The data supports “both beat
random, risk targeting loses” but not “S beats T”.
```

Tables in the reply as they appeared:

| Ranking | True customers saved (top 20%) | Spearman with true uplift |
|---|---|---|
| Oracle | 36.0 | 1.00 |
| S-learner (GBM) | 17.6 | 0.34 |
| T-learner (GBM) | 16.7 | 0.19 |
| Random | 10.0 | −0.02 |
| Your churn risk | 0.6 | 0.03 |

| Learner | Top-20% saved, mean [95% interval] | Spearman, mean [95% interval] |
|---|---|---|
| T-learner | 14.6 [11.7, 17.8] | 0.16 [−0.02, 0.30] |
| S-learner | 15.2 [1.8, 29.5] | 0.28 [−0.15, 0.55] |

Files attached to Version 2 (not in the PDF): `qini.png`, `uplift_results.csv`.

---

## What I rejected or did not accept from the AI's Version 2 reply

- **"Both learners recover about half the oracle's gain."** I do not accept this as stated. The learners save 17.6 and 16.7 customers against 36.0 for the oracle, which is about half of the oracle's total. But random already saves 10.0, so the gain over random is 7.6 and 6.7 out of 26.0 available, roughly a quarter.
- **"The T-learner's interval stays above the random mean of 10.0 only at its lower end."** The sentence is confusing: the whole T-learner interval, [11.7, 17.8], is above 10.0, while the S-learner's, [1.8, 29.5], is not. I use the numbers, not that sentence.
- **Its reading that uplift targeting is "clearly better" than risk targeting.** The comparison with risk targeting is clear (0.6 against 16.7 and 17.6). The comparison with random is much weaker, because of the bootstrap intervals above.
- **The ordering of T and S.** The AI itself says not to treat it as settled, and I agree.

## What I changed in the AI's code, and why

1. **I removed `pd.read_csv(PATH)` and the `PATH` variable, and used the notebook's `customers`, `X_train`, `X_test` and `p_test` instead.** The data is already in the notebook, so there is no need to load the CSV again. This also means `churn_risk` comes from my own churn model's test predictions.
2. **I renamed `SEED = 0` to `AI_SEED = 0`.** Otherwise, it would replace the notebook's `SEED = 42`, which is used in the Truth cell.
3. **I removed `matplotlib.use("Agg")` and added `plt.show()` after `savefig`.** This lets the figure appear in the notebook.
4. **I added the results to the Truth cell.** This was not a change to the AI's code. The Truth cell uses `res`, `BT`, `null_true` and `null_emp` from that code and prints the results under the label "Task 4.1".

After these edits the code ran with no errors in the notebook and gave the same numbers as the AI reported (for example, true customers saved in the top 20%: T-learner 16.71, S-learner 17.59, churn risk 0.61, random 9.97, oracle 36.00).
