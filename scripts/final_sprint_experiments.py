"""Time-boxed, leakage-aware comparison on new, unseen expansion holdout.

Tune small scalar choices on the calibration half; report the other half
separately. URL metadata is used only for stratification and diagnostics.
"""
import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb
from scipy.optimize import minimize, minimize_scalar
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, log_loss
from sklearn.model_selection import train_test_split

from evaluation import paired
from language_models import LM_FEATURE_NAMES
from model_adapters import logit, sigmoid
from train_residual_ensemble import feature_frame


OUT = Path("results/final_sprint")


def aligned(path, reference):
    data = pd.read_csv(path)
    if not data.headline.equals(reference.headline) or not data.label.equals(reference.label):
        raise ValueError(f"Prediction rows differ from frozen holdout: {path}")
    return data


def run():
    holdout = pd.read_csv("data/expanded_holdout_v1.csv")
    full = aligned(OUT / "full_expanded_holdout.csv", holdout)
    train_only = aligned(OUT / "train_only_expanded_holdout.csv", holdout)
    style20 = aligned(OUT / "style20k_expanded_holdout.csv", holdout).p_nbc.to_numpy()
    style38 = aligned("results/stylometric_38k/independent_holdout_predictions.csv", holdout).p_nbc.to_numpy()
    cnn = aligned(OUT / "cnn_expanded_holdout.csv", holdout).p_cnn.to_numpy()
    mini, tfidf = full.p_minilm.to_numpy(), full.p_tfidf.to_numpy()
    baseline = 0.5 * (mini + tfidf)
    train_baseline = train_only.p_baseline.to_numpy()
    y = (holdout.label == "NBC").astype(int).to_numpy()
    group = holdout.label + ":" + holdout.content_type.replace({"slideshow": "video"})
    calibration, evaluation = train_test_split(np.arange(len(y)), test_size=0.5,
                                                stratify=group, random_state=5191)
    records = []

    def add(family, name, p, params=None):
        p = np.clip(np.asarray(p, dtype=float), 1e-7, 1-1e-7)
        row = {"family": family, "candidate": name, "params": json.dumps(params or {}, sort_keys=True)}
        for label, ids in (("calibration", calibration), ("evaluation", evaluation)):
            row[label + "_accuracy"] = accuracy_score(y[ids], p[ids] >= 0.5)
            row[label + "_log_loss"] = log_loss(y[ids], p[ids])
            row[label + "_corrected"] = int(np.sum(((baseline[ids] >= 0.5) != y[ids]) & ((p[ids] >= 0.5) == y[ids])))
            row[label + "_overturned"] = int(np.sum(((baseline[ids] >= 0.5) == y[ids]) & ((p[ids] >= 0.5) != y[ids])))
        for kind in ("article", "video"):
            ids = evaluation[holdout.content_type.iloc[evaluation].to_numpy() == kind]
            if len(ids):
                row["evaluation_" + kind + "_accuracy"] = accuracy_score(y[ids], p[ids] >= 0.5)
        records.append(row)

    add("reference", "full_original_50_50", baseline)
    add("reference", "full_minilm_only", mini)
    add("reference", "train_only_original_50_50", train_baseline)
    add("reference", "style20k_only", style20)
    add("reference", "style38k_only", style38)
    add("reference", "cnn_only", cnn)

    for weight in (0.05, 0.10, 0.20, 0.30, 0.40, 0.50):
        add("tfidf_weight", f"full_mini_tfidf_w{weight:g}",
            (1-weight)*mini + weight*tfidf, {"tfidf_weight": weight})
    for style_name, style in (("20k", style20), ("38k", style38)):
        for base_name, base in (("full_original", baseline), ("full_minilm", mini)):
            for weight in (0.025, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50):
                add("style_blend", f"{base_name}_style{style_name}_w{weight:g}",
                    (1-weight)*base + weight*style, {"style": style_name, "base": base_name, "weight": weight})
    for weight in (0.025, 0.05, 0.10):
        add("cnn_blend", f"full_mini_cnn_w{weight:g}",
            (1-weight)*mini + weight*cnn, {"cnn_weight": weight})

    for style_name, style in (("20k", style20), ("38k", style38)):
        disagreement = np.abs(mini - tfidf)
        boundary = 1 - 2*np.abs(mini - 0.5)
        for gate_name, gate in (("disagreement", np.clip(disagreement, 0, 1)),
                                ("boundary", np.clip(boundary, 0, 1))):
            for strength in (0.10, 0.20, 0.30):
                weight = 0.05 + strength*gate
                add("conditional_style", f"full_mini_style{style_name}_{gate_name}_{strength:g}",
                    (1-weight)*mini + weight*style,
                    {"style": style_name, "gate": gate_name, "strength": strength})

    for base_name, base in (("full_minilm", mini), ("full_original", baseline)):
        z = logit(base)
        temp = minimize_scalar(lambda t: log_loss(y[calibration], sigmoid(z[calibration]/t)),
                               bounds=(0.5, 2.5), method="bounded").x
        add("calibration", base_name + "_temperature", sigmoid(z/temp), {"temperature": float(temp)})
        platt = LogisticRegression(C=0.2).fit(z[calibration, None], y[calibration])
        add("calibration", base_name + "_platt", platt.predict_proba(z[:, None])[:, 1],
            {"coefficient": float(platt.coef_[0, 0]), "intercept": float(platt.intercept_[0])})

    z_stack = np.column_stack([logit(mini), logit(tfidf), logit(style38)])
    for c in (0.05, 0.2, 1.0):
        model = LogisticRegression(C=c, max_iter=2000).fit(z_stack[calibration], y[calibration])
        add("linear_stack", f"full_three_model_l2_c{c:g}", model.predict_proba(z_stack)[:, 1],
            {"C": c, "coefficients": model.coef_[0].tolist(), "intercept": float(model.intercept_[0])})
    # Nonnegative, L2-regularized correction centered on full MiniLM.
    def constrained_loss(theta):
        score = theta[0] + z_stack[calibration] @ theta[1:]
        return log_loss(y[calibration], sigmoid(score)) + 0.02*np.sum((theta[1:]-[1,0,0])**2)
    constrained = minimize(constrained_loss, [0,1,0,0], bounds=[(-1,1),(0,2),(0,2),(0,2)], method="L-BFGS-B")
    add("linear_stack", "full_nonnegative_regularized", sigmoid(constrained.x[0] + z_stack @ constrained.x[1:]),
        {"coefficients": constrained.x.tolist()})

    with Path("results/residual_ensemble/calibration_models.pkl").open("rb") as file:
        old_meta = pickle.load(file)
    with Path("results/stylometric/model.pkl").open("rb") as file:
        style_package = pickle.load(file)
    lm = style_package["lm"].transform(holdout.headline)
    frame = holdout[["headline", "label", "source"]].copy()
    frame["p_minilm"] = mini
    frame["p_tfidf"] = tfidf
    frame["p_stylometric"] = style20
    for feature in ("word_log_ratio", "char_log_ratio", "abstract_log_ratio"):
        frame[feature] = lm[:, LM_FEATURE_NAMES.index(feature)]
    x, _ = feature_frame(frame)
    if list(x) != old_meta["features"]:
        raise ValueError("Residual meta feature mismatch")
    booster = old_meta["residual"]
    correction = booster.predict(xgb.DMatrix(x, base_margin=np.zeros(len(x))),
                                 output_margin=True, iteration_range=(0, booster.best_iteration+1))
    check = booster.predict(xgb.DMatrix(x.iloc[:10], base_margin=logit(baseline[:10])),
                            output_margin=True, iteration_range=(0, booster.best_iteration+1))
    np.testing.assert_allclose(check-logit(baseline[:10]), correction[:10], atol=1e-5)
    for alpha in (0, 0.05, 0.10, 0.15, 0.20, 0.30, 0.40, 0.50, 0.65, 0.80, 1.0):
        for cap in (None, 0.5, 1.0):
            adjusted = correction if cap is None else np.clip(correction, -cap, cap)
            add("residual", f"full_residual_a{alpha:g}_cap{cap}",
                sigmoid(logit(baseline)+alpha*adjusted), {"alpha": alpha, "cap": cap})
    for alpha in (0.1, 0.2, 0.4):
        confidence_gate = np.clip(1-2*np.abs(baseline-0.5), 0, 1)
        add("conditional_residual", f"full_residual_boundary_a{alpha:g}",
            sigmoid(logit(baseline)+alpha*confidence_gate*correction), {"alpha": alpha})

    table = pd.DataFrame(records)
    OUT.mkdir(parents=True, exist_ok=True)
    table.to_csv(OUT / "ensemble_sweep.csv", index=False)
    # One scalar configuration per family is picked using calibration only.
    shortlist = (table.sort_values(["calibration_accuracy", "calibration_log_loss"],
                                   ascending=[False, True]).groupby("family", sort=False).head(1)
                 .sort_values(["evaluation_accuracy", "evaluation_log_loss"], ascending=[False, True]))
    shortlist.to_csv(OUT / "shortlist.csv", index=False)
    print(shortlist[["family", "candidate", "calibration_accuracy", "evaluation_accuracy",
                     "evaluation_log_loss", "evaluation_corrected", "evaluation_overturned"]].to_string(index=False))


if __name__ == "__main__":
    run()
