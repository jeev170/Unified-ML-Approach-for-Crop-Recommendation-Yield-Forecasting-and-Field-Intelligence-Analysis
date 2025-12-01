# Train SVM models for crop/fertilizer/disease, SVR for water,
# and one SVR per crop for yield prediction.
# Saves pickles for the app to load.

import numpy as np
import pandas as pd
import pickle
import os
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.svm import SVC, SVR
from sklearn.metrics import accuracy_score, mean_squared_error, r2_score

df = pd.read_csv("crop_data.txt")


soil_le = LabelEncoder()
season_le = LabelEncoder()
crop_le = LabelEncoder()

df["soil_enc"] = soil_le.fit_transform(df["soil_type"])
df["season_enc"] = season_le.fit_transform(df["season"])
df["crop_enc"] = crop_le.fit_transform(df["crop"])

# smoothing (finite-difference inspired)
df["rainfall_smooth"] = df["rainfall"].rolling(window=3, min_periods=1, center=True).mean()


# We'll map crops to one of these 5 fertilizer classes for training.
FERT_CLASSES = [
    "Urea + DAP",
    "NPK (19-19-19)",
    "Organic Compost",
    "Potash + Zinc",
    "Balanced NPK"
]

def synth_fert_label(crop):
    # heuristic mapping (only to generate training targets)
    if crop in ["Rice", "Sugarcane"]:
        return "Urea + DAP"
    if crop in ["Wheat", "Maize", "Potato"]:
        return "Balanced NPK"
    if crop in ["Groundnut", "Chickpea"]:
        return "Potash + Zinc"
    if crop in ["Vegetables"]:
        return "NPK (19-19-19)"
    if crop in ["Cotton"]:
        return "Organic Compost"
    # default
    return "Balanced NPK"

df["fert_label"] = df["crop"].apply(synth_fert_label)

# Synthetic disease labels (low/medium/high)
def synth_disease_label(row):
    r = row["rainfall"]
    ph = row["ph"]
    crop = row["crop"]
    score = 0
    if r > 200: score += 2
    elif r > 150: score += 1
    if r < 80: score += 1
    if ph < 6: score += 1
    if crop in ["Rice", "Vegetables", "Sugarcane"]:
        score += 1
    if score >= 3:
        return "high"
    if score == 2:
        return "medium"
    return "low"

df["disease_label"] = df.apply(synth_disease_label, axis=1)

# Synthetic water target (mm) by crop typical need minus rainfall effect
typical_water = {
    "Rice": 1300,
    "Wheat": 550,
    "Sugarcane": 2000,
    "Maize": 650,
    "Chickpea": 350,
    "Soybean": 600,
    "Cotton": 1000,
    "Groundnut": 600,
    "Potato": 600,
    "Vegetables": 700
}

rng = np.random.RandomState(42)
def synth_water(row):
    base = typical_water.get(row["crop"], 600)
    # reduce need based on rainfall, add small noise
    rain_adj = max(0.0, base - 0.3 * row["rainfall"])
    noise = rng.normal(0, base * 0.04)
    return float(max(0.0, rain_adj + noise))

df["water_mm"] = df.apply(synth_water, axis=1)

# Encode fertilizer & disease labels
fert_le = LabelEncoder()
df["fert_enc"] = fert_le.fit_transform(df["fert_label"])

dis_le = LabelEncoder()
df["dis_enc"] = dis_le.fit_transform(df["disease_label"])

# Feature sets
# For crop classifier: exclude crop_enc (no leakage)
# For other models: include crop_enc so they can learn crop-specific patterns
FEATURE_CROP = ["rainfall", "rainfall_smooth", "soil_enc", "ph", "season_enc"]
FEATURE_ALL = ["rainfall", "rainfall_smooth", "soil_enc", "ph", "season_enc", "crop_enc"]

X_crop = df[FEATURE_CROP].copy()
y_crop = df["crop_enc"].copy()

X_all = df[FEATURE_ALL].copy()
y_fert = df["fert_enc"].copy()
y_dis = df["dis_enc"].copy()
y_water = df["water_mm"].copy()
# per-crop yields will be trained below

# Scalers
scaler_crop = StandardScaler().fit(X_crop)
X_crop_s = scaler_crop.transform(X_crop)

scaler_all = StandardScaler().fit(X_all)
X_all_s = scaler_all.transform(X_all)

# Train SVM crop classifier
crop_svm = SVC(kernel="rbf", C=10, gamma="scale", probability=True, random_state=42)
crop_svm.fit(X_crop_s, y_crop)
print("Crop SVM trained. Classes:", crop_svm.classes_)

# Train SVM fertilizer classifier
fert_svm = SVC(kernel="rbf", C=10, gamma="scale", probability=True, random_state=42)
fert_svm.fit(X_all_s, y_fert)
print("Fertilizer SVM train acc (in-sample):", accuracy_score(y_fert, fert_svm.predict(X_all_s)))

# Train SVM disease classifier
dis_svm = SVC(kernel="rbf", C=10, gamma="scale", probability=True, random_state=42)
dis_svm.fit(X_all_s, y_dis)
print("Disease SVM train acc (in-sample):", accuracy_score(y_dis, dis_svm.predict(X_all_s)))

# Train water SVR
water_svr = SVR(kernel="rbf", C=50, gamma="scale", epsilon=1.0)
water_svr.fit(X_all_s, y_water)
print("Water SVR train RMSE (in-sample):", np.sqrt(mean_squared_error(y_water, water_svr.predict(X_all_s))))

# Train per-crop SVR models for yield
# For each crop, train SVR on rows of that crop only.
# Save crop-specific scaler + SVR.
per_crop_models = {}
for crop_name in sorted(df["crop"].unique()):
    cdf = df[df["crop"] == crop_name].copy()
    if cdf.shape[0] < 3:
        # too few samples — fallback: use global pattern (we still train but warn)
        print(f"Warning: small sample for crop {crop_name} ({cdf.shape[0]} rows). Model may be weak.")
    X_c = cdf[["rainfall","rainfall_smooth","soil_enc","ph","season_enc"]].copy()
    y_c = cdf["yield"].copy()
    # log-transform target to stabilize variance if there are large ranges
    # For crops with zero or very small yields this is safe because your dataset has positive yields.
    y_log = np.log(y_c)

    scaler_y = StandardScaler().fit(X_c)
    X_c_s = scaler_y.transform(X_c)

    # Choose SVR params; small dataset => moderate C to avoid overfitting
    svr_c = SVR(kernel="rbf", C=50, gamma="scale", epsilon=0.01)
    svr_c.fit(X_c_s, y_log)

    # evaluate (in-sample)
    pred_log = svr_c.predict(X_c_s)
    pred_y = np.exp(pred_log)
    rmse = np.sqrt(mean_squared_error(y_c, pred_y))
    r2 = r2_score(y_c, pred_y) if len(y_c) > 1 else float("nan")
    print(f"Crop {crop_name}: n={len(cdf)} RMSE={rmse:.3f} R2={r2:.3f}")

    # sanitize filename
    key = crop_name.replace(" ", "_").lower()
    scaler_name = f"scaler_y_{key}.pkl"
    model_name = f"yield_svr_{key}.pkl"

    pickle.dump(scaler_y, open(scaler_name, "wb"))
    pickle.dump(svr_c, open(model_name, "wb"))

    per_crop_models[crop_name] = {"scaler": scaler_name, "model": model_name}


pickle.dump(scaler_crop, open("scaler_crop.pkl", "wb"))
pickle.dump(crop_svm, open("crop_svm.pkl", "wb"))

pickle.dump(scaler_all, open("scaler_all.pkl", "wb"))
pickle.dump(fert_svm, open("fert_svm.pkl", "wb"))
pickle.dump(fert_le, open("fert_le.pkl", "wb"))

pickle.dump(dis_svm, open("dis_svm.pkl", "wb"))
pickle.dump(dis_le, open("dis_le.pkl", "wb"))

pickle.dump(water_svr, open("water_svr.pkl", "wb"))

pickle.dump(soil_le, open("soil_encoder.pkl", "wb"))
pickle.dump(season_le, open("season_encoder.pkl", "wb"))
pickle.dump(crop_le, open("crop_encoder.pkl", "wb"))

# Save per-crop model registry so app can find them
pickle.dump(per_crop_models, open("per_crop_yield_registry.pkl", "wb"))

print("All models and encoders saved. Per-crop yield registry saved.")
