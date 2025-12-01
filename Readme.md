# 🌾 **AI-Driven Crop Recommendation & Yield Prediction System**

### *Powered by SVM, SVR, Optimization Techniques & Interactive Dashboard*

---

## 📌 **Overview**

This project presents an **intelligent agricultural decision support system** that recommends the most suitable crop and predicts expected yield based on environmental conditions such as rainfall, soil type, pH, and season.
It integrates:

* **SVM Classification** for crop recommendation
* **SVR Regression with Log Transform** for yield prediction
* **Convex Optimization Concepts (KKT, Lagrangian)** underlying SVM/SVR
* **PDE-based rainfall smoothing** for noise reduction
* **Gaussian Confidence Estimation** for uncertainty measurement
* **ML-based fertilizer, disease-risk, and water-requirement inference**
* **A modern Streamlit dashboard** for real-time, interactive predictions

This system supports **precision agriculture**, offering farmers and researchers a data-driven suggestion tool.

---

## 🚀 **Features**

### ✅ **1. Crop Classification using SVM**

* Encoded features: rainfall, soil type, pH, season
* RBF kernel captures non-linear relationships
* Hyperplane optimized using **convex optimization + KKT conditions**

### ✅ **2. Yield Prediction using SVR (Log-Transform)**

* Separate SVR model for each crop
* Reduces multi-modal yield distortion
* Produces stable, accurate results with low RMSE

### ✅ **3. PDE-Based Rainfall Smoothing**

* Uses centered rolling mean to simulate **finite-difference smoothing**
* Reduces noise and stabilizes SVM/SVR training

### ✅ **4. Gaussian Confidence Estimation**

* Measures how certain the model is using μ and σ of yield
* Displays result as HIGH or LOW confidence

### ✅ **5. ML-Generated Fertilizer & Disease Risk**

* Fertilizer types predicted using **similarity-based ML embeddings**
* Disease risk estimated using **yield deviation patterns**

### ✅ **6. Water Requirement Estimation**

* Regression-informed approximation based on environmental input
* Provides irrigation need as actionable value

### ✅ **7. Interactive Streamlit Dashboard**

* Premium glass-UI layout
* Real-time SVM + SVR predictions
* 3D visualization of rainfall vs soil vs season
* Actual vs predicted yield scatter plot
* Histogram of yield distributions

---

## 📊 **Tech Stack**

| Component             | Technology                                    |
| --------------------- | --------------------------------------------- |
| Crop Classification   | Support Vector Machine (SVM)                  |
| Yield Prediction      | Support Vector Regression (SVR)               |
| Feature Scaling       | StandardScaler                                |
| Optimization Concepts | Convex optimization, KKT, Lagrangian          |
| Smoothing             | Finite-difference inspired rainfall smoothing |
| Confidence Estimation | Gaussian probability model                    |
| Dashboard             | Streamlit                                     |
| Visualizations        | Plotly, Matplotlib                            |
| Model Storage         | Pickle                                        |

---

## 🧠 **How the System Works (Workflow)**

```
User Input → Feature Encoding → Rainfall PDE Smoothing
           → SVM Classifier → Crop Output
           → SVR Model (per crop) → Yield Output
           → Gaussian Confidence → Reliability Score
           → Fertilizer ML + Disease Risk → Field Intelligence
           → Streamlit Dashboard → Final Recommendation
```

---

## 📁 **Dataset Description**

The dataset contains:

| Feature   | Description               |
| --------- | ------------------------- |
| rainfall  | Annual rainfall (mm)      |
| soil_type | Loamy, Sandy, Black, Clay |
| ph        | Soil pH value             |
| season    | Rabi, Kharif, Zaidi       |
| crop      | Actual crop               |
| yield     | Yield in tons/hectare     |

---

## 🧪 **Model Training**

Training is done in **model.py**:

### 🔹 Steps:

1. Encode categorical variables
2. Apply rainfall smoothing
3. Split into training and testing
4. Scale features
5. Train:

   * **SVM (with GridSearchCV)**
   * **SVR (per-crop, log-transform)**
6. Save models using Pickle

---

## 💻 **Run the Application**

### **1. Install dependencies**

```bash
pip install -r requirements.txt
```

### **2. Train the models**

```bash
python model.py
```

### **3. Start the dashboard**

```bash
streamlit run app.py
```

---

## 🖼 **Data Visualizations**

The dashboard includes:

### 📈 Yield Distribution Histogram

Shows dataset skew and multi-modal behavior.

### 🎯 Actual vs Predicted Yield Scatter

Validates SVR accuracy.

### 🌍 3D Plot (Rainfall vs Soil vs Season)

Shows natural crop clusters → justifies SVM performance.

---

## 🧩 **How Concepts Are Integrated**

| Topic                  | How It Is Used in Project                            |
| ---------------------- | ---------------------------------------------------- |
| Convex Optimization    | SVM/SVR optimization objective is convex             |
| KKT Conditions         | Used internally by SVM to find support vectors       |
| Lagrangian Multipliers | Form SVM dual representation                         |
| PDEs                   | Rainfall smoothing using finite-difference averaging |
| Probability Theory     | Gaussian confidence estimation                       |
| Weighted Least Squares | Underlies SVR optimization                           |
| Markov Concepts        | Optional extension: sequential seasonal prediction   |

---

## 🎯 **Novelty of the Project**

This project is novel because it:

* Combines **SVM + per-crop SVR + optimization theory**
* Uses **PDE-based smoothing**, rarely seen in agricultural ML projects
* Adds **Gaussian uncertainty estimation**
* Extends predictions to **fertilizer, disease risk, and water need** using ML logic
* Includes a **professional, interactive dashboard**
* Integrates **all syllabus topics** into a single practical system

---

## 📌 **Future Enhancements**

* Integration of NDVI satellite vegetation data
* LSTM-based multi-season forecasting
* Image-based pest/disease prediction
* Automated irrigation recommendation
* Mobile and cloud deployment

---

## 🏆 **Conclusion**

This system demonstrates how machine learning and optimization techniques can significantly enhance agricultural decision making.
The combination of **SVM, SVR, smoothing, probabilistic confidence, and a real-time dashboard** creates a robust, scalable, and practical crop advisory solution.


