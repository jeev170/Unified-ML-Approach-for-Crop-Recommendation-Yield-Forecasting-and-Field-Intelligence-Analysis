
import streamlit as st
import pandas as pd
import numpy as np
import pickle
import os
import plotly.express as px
import plotly.graph_objects as go

st.set_page_config(page_title="AI Crop Advisor", layout="wide")

st.markdown("""
<style>
html, body, [class*="css"] { font-family: 'Inter', sans-serif; }
body { background: linear-gradient(180deg,#05060a,#0b0f14 60%); color:#e6f7ff; }
.hero { font-size:34px; font-weight:700; background:linear-gradient(90deg,#00e7ff,#7d5cff,#ff4ecd); -webkit-background-clip:text; -webkit-text-fill-color:transparent; }
.section-title { font-size:18px; font-weight:600; color:#9fdfff; margin-top:14px; margin-bottom:8px; }
.card { padding:16px; border-radius:12px; background:rgba(10, 12, 16, 0.55); border:1px solid rgba(120,120,255,0.08); box-shadow:0 6px 20px rgba(0,0,0,0.6); }
.stButton>button { background:linear-gradient(90deg,#00c6ff,#0072ff); color:white; border-radius:8px; padding:8px 16px; font-weight:600; }
</style>
""", unsafe_allow_html=True)


required_files = [
    "crop_svm.pkl", "scaler_crop.pkl",
    "fert_svm.pkl", "fert_le.pkl",
    "dis_svm.pkl", "dis_le.pkl",
    "water_svr.pkl",
    "scaler_all.pkl",
    "soil_encoder.pkl", "season_encoder.pkl", "crop_encoder.pkl",
    "per_crop_yield_registry.pkl", "crop_data.txt"
]

for f in required_files:
    if not os.path.exists(f):
        st.error(f"Required file not found: {f}  — run model.py first.")
        st.stop()

# Load models & encoders
crop_svm = pickle.load(open("crop_svm.pkl","rb"))
scaler_crop = pickle.load(open("scaler_crop.pkl","rb"))

fert_svm = pickle.load(open("fert_svm.pkl","rb"))
fert_le = pickle.load(open("fert_le.pkl","rb"))

dis_svm = pickle.load(open("dis_svm.pkl","rb"))
dis_le = pickle.load(open("dis_le.pkl","rb"))

water_svr = pickle.load(open("water_svr.pkl","rb"))
scaler_all = pickle.load(open("scaler_all.pkl","rb"))

soil_le = pickle.load(open("soil_encoder.pkl","rb"))
season_le = pickle.load(open("season_encoder.pkl","rb"))
crop_le = pickle.load(open("crop_encoder.pkl","rb"))

per_crop_registry = pickle.load(open("per_crop_yield_registry.pkl","rb"))

# dataset
df = pd.read_csv("crop_data.txt")
df["soil_enc"] = soil_le.transform(df["soil_type"])
df["season_enc"] = season_le.transform(df["season"])
df["crop_enc"] = crop_le.transform(df["crop"])
df["rainfall_smooth"] = df["rainfall"].rolling(3, min_periods=1).mean()

mu = df["yield"].mean()
sigma = df["yield"].std()

# Sidebar inputs
st.sidebar.title("Input")
rainfall = st.sidebar.slider("Rainfall (mm)", 50, 250, 150)
soil = st.sidebar.selectbox("Soil type", list(soil_le.classes_))
ph = st.sidebar.number_input("Soil pH", 4.0, 9.0, 6.5, step=0.1)
season = st.sidebar.selectbox("Season", list(season_le.classes_))
run = st.sidebar.button("Predict (SVM)")

# Prediction pipeline
def predict_pipeline(rainfall, soil, ph, season):
    soil_enc = int(soil_le.transform([soil])[0])
    season_enc = int(season_le.transform([season])[0])

    # 1) crop prediction — use crop features only (no crop_enc leakage)
    X_crop = pd.DataFrame([[rainfall, rainfall, soil_enc, ph, season_enc]],
                           columns=["rainfall","rainfall_smooth","soil_enc","ph","season_enc"])
    X_crop_s = scaler_crop.transform(X_crop)
    crop_pred_enc = int(crop_svm.predict(X_crop_s)[0])
    crop_name = crop_le.inverse_transform([crop_pred_enc])[0]

    # 2) build X_all (with predicted crop_enc) and scale
    X_all = pd.DataFrame([[rainfall, rainfall, soil_enc, ph, season_enc, crop_pred_enc]],
                         columns=["rainfall","rainfall_smooth","soil_enc","ph","season_enc","crop_enc"])
    X_all_s = scaler_all.transform(X_all)

    # fertilizer & disease & water via ML models
    fert_enc = int(fert_svm.predict(X_all_s)[0])
    fert_label = fert_le.inverse_transform([fert_enc])[0]

    dis_enc = int(dis_svm.predict(X_all_s)[0])
    dis_label = dis_le.inverse_transform([dis_enc])[0]

    water_pred = float(water_svr.predict(X_all_s)[0])
    irrigation_needed = max(0.0, water_pred - rainfall)

    # 3) per-crop yield prediction: load corresponding scaler & model
    # if no per-crop model found, fallback to global approximation: use water->proxy (unlikely)
    key = crop_name
    if key in per_crop_registry:
        scaler_name = per_crop_registry[key]["scaler"]
        model_name = per_crop_registry[key]["model"]
        scaler_y = pickle.load(open(scaler_name, "rb"))
        svr_y = pickle.load(open(model_name, "rb"))
        X_y = pd.DataFrame([[rainfall, rainfall, soil_enc, ph, season_enc]],
                           columns=["rainfall","rainfall_smooth","soil_enc","ph","season_enc"])
        X_y_s = scaler_y.transform(X_y)
        y_log = float(svr_y.predict(X_y_s)[0])
        y_pred = float(np.exp(y_log))
    else:
        # fallback: use water as proxy (very rough)
        y_pred = max(0.0, water_pred / 10.0)  # arbitrary fallback
    confidence = "HIGH" if abs(y_pred - mu) <= sigma else "LOW"

    return {
        "crop": crop_name,
        "yield": round(y_pred,2),
        "confidence": confidence,
        "fertilizer": fert_label,
        "disease": dis_label,
        "water_mm": round(water_pred,2),
        "irrigation_needed_mm": round(irrigation_needed,2)
    }


st.markdown('<div style="display:flex;justify-content:space-between;align-items:center;">'
            '<div><span class="hero">AI Crop Advisor</span>'
            '</div>', unsafe_allow_html=True)

st.markdown('<div style="height:14px"></div>', unsafe_allow_html=True)


if run:
    out = predict_pipeline(rainfall, soil, ph, season)

    st.markdown('<div class="section-title">Prediction Summary</div>', unsafe_allow_html=True)
    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown('<div class="card">', unsafe_allow_html=True)
        st.write("Recommended crop")
        st.markdown(f"**{out['crop']}**")
        st.markdown('</div>', unsafe_allow_html=True)
    with c2:
        st.markdown('<div class="card">', unsafe_allow_html=True)
        st.write("Predicted yield (t/ha)")
        st.markdown(f"**{out['yield']:.2f}**")
        st.markdown('</div>', unsafe_allow_html=True)
    with c3:
        st.markdown('<div class="card">', unsafe_allow_html=True)
        st.write("Confidence")
        st.markdown(f"**{out['confidence']}**")
        st.markdown('</div>', unsafe_allow_html=True)

    st.markdown('<div style="height:14px"></div>', unsafe_allow_html=True)

    st.markdown('<div class="section-title">Field Intelligence</div>', unsafe_allow_html=True)
    f1, f2, f3 = st.columns(3)
    with f1:
        st.markdown('<div class="card">', unsafe_allow_html=True)
        st.write("Fertilizer")
        st.markdown(f"**{out['fertilizer']}**")
        st.markdown('</div>', unsafe_allow_html=True)
    with f2:
        st.markdown('<div class="card">', unsafe_allow_html=True)
        st.write("Disease risk")
        st.markdown(f"**{out['disease']}**")
        st.markdown('</div>', unsafe_allow_html=True)
    with f3:
        st.markdown('<div class="card">', unsafe_allow_html=True)
        st.write("Water requirement (mm)")
        st.markdown(f"**{out['water_mm']} mm**")
        st.write(f"Irrigation needed: **{out['irrigation_needed_mm']} mm**")
        st.markdown('</div>', unsafe_allow_html=True)

    st.markdown('<div style="height:14px"></div>', unsafe_allow_html=True)


st.markdown('<div class="section-title">Data Visualizations</div>', unsafe_allow_html=True)
colA, colB = st.columns(2)

with colA:
    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.write("Yield distribution")
    fig_hist = px.histogram(df, x="yield", color="crop", nbins=20, template="plotly_dark")
    fig_hist.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
    st.plotly_chart(fig_hist, use_container_width=True)
    st.markdown('</div>', unsafe_allow_html=True)

with colB:
    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.write("Actual vs Predicted")
    # compute predicted yields using per-crop models for dataset rows
    preds = []
    for idx, row in df.iterrows():
        crop_name = row["crop"]
        if crop_name in per_crop_registry:
            scaler_name = per_crop_registry[crop_name]["scaler"]
            model_name = per_crop_registry[crop_name]["model"]
            scaler_y = pickle.load(open(scaler_name, "rb"))
            svr_y = pickle.load(open(model_name, "rb"))
            X_y = scaler_y.transform(np.array([[row["rainfall"], row["rainfall_smooth"], row["soil_enc"], row["ph"], row["season_enc"]]]))
            y_log = svr_y.predict(X_y)[0]
            y_pred = float(np.exp(y_log))
        else:
            y_pred = np.nan
        preds.append(y_pred)

    df_plot = df.copy()
    df_plot["predicted_yield"] = preds

    # drop rows where pred is NaN (no per-crop model)
    df_plot = df_plot.dropna(subset=["predicted_yield"])

    y_true = df_plot["yield"].values
    y_pred_vals = df_plot["predicted_yield"].values

    fig2 = px.scatter(x=y_true, y=y_pred_vals, labels={"x":"Actual","y":"Predicted"}, template="plotly_dark")
    # add y=x reference line (tight to data)
    minv = min(np.min(y_true), np.min(y_pred_vals))
    maxv = max(np.max(y_true), np.max(y_pred_vals))
    pad = (maxv - minv) * 0.05 if maxv > minv else 1.0
    fig2.add_shape(type="line", x0=minv-pad, y0=minv-pad, x1=maxv+pad, y1=maxv+pad,
                   line=dict(color="cyan", dash="dash"))
    fig2.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
    st.plotly_chart(fig2, use_container_width=True)
    st.markdown('</div>', unsafe_allow_html=True)


# 3D plot: Rainfall vs Soil vs Season (colored by crop)

st.markdown('<div class="card">', unsafe_allow_html=True)
st.write("3D: Rainfall vs Soil vs Season (colored by crop)")
fig3 = go.Figure()
colors = px.colors.qualitative.Plotly
for i, val in enumerate(sorted(df["crop_enc"].unique())):
    name = crop_le.inverse_transform([val])[0]
    subset = df[df["crop_enc"] == val]
    fig3.add_trace(go.Scatter3d(
        x=subset["rainfall"], y=subset["soil_enc"], z=subset["season_enc"],
        mode='markers', name=name, marker=dict(size=4, color=colors[i % len(colors)])
    ))

fig3.update_layout(height=650, template="plotly_dark")
st.plotly_chart(fig3, use_container_width=True)
st.markdown('</div>', unsafe_allow_html=True)
