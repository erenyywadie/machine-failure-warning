import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
import streamlit as st

from features import add_features  # needed so the saved pipeline can be loaded

st.set_page_config(page_title="Machine Failure Early Warning", page_icon="⚙️")

LABELS = {
    "air_temp": "Air temperature", "process_temp": "Process temperature",
    "rot_speed": "Rotational speed", "torque": "Torque", "tool_wear": "Tool wear",
    "temp_diff": "Temperature difference", "power": "Power",
    "Type_L": "Type = L", "Type_M": "Type = M", "Type_H": "Type = H",
}

# (key, label, hard min, hard max) - physical limits for the form
FIELDS = [
    ("air_temp", "Air temperature [K]", 290.0, 315.0),
    ("process_temp", "Process temperature [K]", 295.0, 325.0),
    ("rot_speed", "Rotational speed [rpm]", 500.0, 4000.0),
    ("torque", "Torque [Nm]", 0.0, 120.0),
    ("tool_wear", "Tool wear [min]", 0.0, 300.0),
]


@st.cache_resource
def load_artifacts():
    bundle = joblib.load("model_bundle.joblib")
    explainer = shap.TreeExplainer(bundle["pipeline"].named_steps["model"])
    return bundle, explainer


bundle, explainer = load_artifacts()
pipe = bundle["pipeline"]
thr = bundle["threshold"]
names = bundle["feature_names"]
num_cols = bundle["num_cols"]
ranges = bundle["ranges"]
input_columns = bundle["input_columns"]


def validate(values, machine_type):
    errors, warnings = [], []
    missing = [lbl for k, lbl, _, _ in FIELDS if values[k] is None]
    if missing:
        errors.append("Please fill in: " + ", ".join(missing))
        return errors, warnings
    if machine_type not in ("L", "M", "H"):
        errors.append("Unknown product type.")
    if values["process_temp"] <= values["air_temp"]:
        errors.append("Process temperature must be higher than air temperature.")
    for k, lbl, _, _ in FIELDS:
        r = ranges[k]
        if not r["min"] <= values[k] <= r["max"]:
            warnings.append(
                f"{lbl} is outside the training range "
                f"({r['min']:.1f} to {r['max']:.1f}); the result is less reliable."
            )
    return errors, warnings


def show_result(row, score):
    st.subheader("Result")
    c1, c2 = st.columns(2)
    c1.metric("Risk score (0 to 1)", f"{score:.2f}")
    c2.metric("Alert threshold", f"{thr:.2f}")
    st.progress(min(max(score, 0.0), 1.0))
    if score >= thr:
        st.error("⚠️ High risk: schedule an inspection.")
    else:
        st.success("✅ Below the alert threshold.")
    st.caption("This is a model risk score, not a calibrated probability of failure.")

    Xt = pipe.named_steps["prep"].transform(row)
    Xt = Xt.toarray() if hasattr(Xt, "toarray") else np.asarray(Xt)
    sv = explainer(pd.DataFrame(Xt, columns=names))
    vals, base = sv.values[0], sv.base_values[0]
    if np.ndim(vals) == 2:  # (features, classes) -> failure class
        vals, base = vals[:, 1], base[1]
    raw = add_features(row)[num_cols].to_numpy()[0]
    data = np.r_[raw, Xt[0, len(num_cols):]]
    feat_names = [LABELS.get(n, n) for n in names]
    exp = shap.Explanation(values=vals, base_values=float(base),
                           data=data, feature_names=feat_names)

    st.subheader("Why this score?")
    plt.figure()
    shap.plots.waterfall(exp, max_display=8, show=False)
    st.pyplot(plt.gcf(), clear_figure=True)
    st.caption("The baseline reflects class-balanced training, not the real failure rate.")

    order = np.argsort(vals)[::-1]
    up = [feat_names[i] for i in order[:3] if vals[i] > 0.01]
    if up:
        st.write("**Main factors pushing the risk up:** " + ", ".join(up))
    else:
        st.write("No feature is noticeably increasing the risk.")


st.title("⚙️ Machine Failure Early Warning")
st.caption("Research prototype trained on the synthetic AI4I 2020 dataset. "
           "Decision support only, not a safety system.")

with st.form("inputs"):
    values = {}
    left, right = st.columns(2)
    for i, (key, label, lo, hi) in enumerate(FIELDS):
        with (left if i % 2 == 0 else right):
            values[key] = st.number_input(label, min_value=lo, max_value=hi,
                                          value=None, step=0.1, format="%.1f",
                                          placeholder="Enter value")
    machine_type = st.selectbox("Product type", ["L", "M", "H"])
    submitted = st.form_submit_button("Assess risk")

if submitted:
    errors, warnings = validate(values, machine_type)
    for e in errors:
        st.error(e)
    for w in warnings:
        st.warning(w)
    if not errors:
        try:
            row = pd.DataFrame([{**values, "Type": machine_type}])[input_columns]
            score = float(pipe.predict_proba(row)[0, 1])
            show_result(row, score)
        except Exception as exc:
            st.error(f"Could not compute a prediction: {exc}")

with st.expander("About this model"):
    st.write(
        "Random Forest trained on 8,000 synthetic records (about 3.4% failures). "
        "Explanations come from SHAP and describe the model's behaviour, "
        "not the physical cause of a failure. Results on real machines are not guaranteed."
    )


