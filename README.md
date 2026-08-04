# 🌸 Task 1 — Iris Flower Classification

> **QSkill AI/ML Internship 2026** | Domain: Artificial Intelligence & Machine Learning

## 📌 Objective

Classify iris flowers into **three species** — *Setosa*, *Versicolor*, and *Virginica* — based on sepal and petal measurements using supervised machine learning classifiers.

---

## 🗂️ Dataset

| Detail | Info |
|---|---|
| **Source** | scikit-learn built-in (`load_iris()`) |
| **Samples** | 150 (50 per class) |
| **Features** | 4 numeric (sepal length, sepal width, petal length, petal width) |
| **Classes** | 3 (Setosa, Versicolor, Virginica) |
| **Missing Values** | None |

No separate download needed — the dataset loads automatically from `sklearn.datasets`.

---

## 🚀 Features of the App

| Tab | Contents |
|---|---|
| 📊 **Dataset Explorer** | Raw data table, statistical summary, species distribution pie chart, histogram, scatter plot, correlation heatmap |
| 🤖 **Model Training** | Select classifier, configure params, see training config, feature importances / coefficients |
| 📈 **Evaluation** | Accuracy / Precision / Recall / F1 metric cards, confusion matrix heatmap, classification report, per-class metrics |
| 🔮 **Predict** | Input 4 flower measurements via sliders → get predicted species with confidence % |

---

## 🤖 Classifiers Available

- **Logistic Regression** — with adjustable regularization (C)
- **K-Nearest Neighbors** — with adjustable k
- **Decision Tree** — with adjustable max depth

---

## 🛠️ How to Run

### 1. Clone the Repository

```bash
git clone https://github.com/YOUR_USERNAME/Qskill.git
cd Qskill/Task1_Iris_Classification
```

### 2. Create a Virtual Environment (Recommended)

```bash
python -m venv venv
# Windows
venv\Scripts\activate
# macOS/Linux
source venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the App

```bash
streamlit run app.py
```

The app will open at `http://localhost:8501` in your browser.

---

## 📦 Dependencies

```
streamlit>=1.35.0
scikit-learn>=1.5.0
pandas>=2.2.0
numpy>=1.26.0
plotly>=5.22.0
joblib>=1.4.0
```

---

## 📁 Project Structure

```
Task1_Iris_Classification/
├── app.py              # Main Streamlit application
├── requirements.txt    # Python dependencies
└── README.md           # This file
```

---

## 🧠 Skills Demonstrated

- ✅ Numeric data analysis & visualization (scatter plots, histograms, heatmaps)
- ✅ Train/test splitting with stratification
- ✅ Feature scaling (StandardScaler)
- ✅ Multi-class classification (Logistic Regression, KNN, Decision Tree)
- ✅ Evaluation metrics: Accuracy, Precision, Recall, F1-Score, Confusion Matrix
- ✅ Interactive ML app with Streamlit

---

## 📊 Sample Results

Using **Logistic Regression** with default settings:

| Metric | Score |
|---|---|
| Accuracy | ~96–100% |
| Precision | ~96–100% |
| Recall | ~96–100% |
| F1 Score | ~96–100% |

*Results vary slightly based on train/test split and random seed.*

---

## 👩‍💻 Author

**Palak** | QSkill AI/ML Internship 2026
- Internship Period: 6th July 2026 – 6th August 2026
