import streamlit as st
import pandas as pd
import numpy as np
# pyrefly: ignore [missing-import]
import plotly.express as px
# pyrefly: ignore [missing-import]
import plotly.graph_objects as go
# pyrefly: ignore [missing-import]
from plotly.subplots import make_subplots
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report
)
import warnings
warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────
#  PAGE CONFIG
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="Iris Flower Classifier",
    page_icon="🌸",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ─────────────────────────────────────────────
#  CUSTOM CSS
# ─────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&display=swap');

* { font-family: 'Inter', sans-serif; }

/* Dark gradient background */
.stApp {
    background: linear-gradient(135deg, #0f0c29 0%, #302b63 50%, #24243e 100%);
    min-height: 100vh;
}

/* Main content area */
.block-container {
    padding: 2rem 3rem;
}

/* Sidebar */
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #1a1a2e 0%, #16213e 100%);
    border-right: 1px solid rgba(255,255,255,0.1);
}
[data-testid="stSidebar"] * { color: #e0e0e0 !important; }

/* Header banner */
.hero-banner {
    background: linear-gradient(135deg, rgba(138,43,226,0.4) 0%, rgba(72,52,212,0.4) 50%, rgba(0,200,150,0.3) 100%);
    border: 1px solid rgba(138,43,226,0.5);
    border-radius: 20px;
    padding: 2.5rem;
    text-align: center;
    margin-bottom: 2rem;
    backdrop-filter: blur(10px);
}
.hero-banner h1 {
    font-size: 3rem;
    font-weight: 800;
    background: linear-gradient(90deg, #c471ed, #12c2e9, #f64f59);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    margin: 0;
}
.hero-banner p {
    color: rgba(255,255,255,0.7);
    font-size: 1.1rem;
    margin-top: 0.5rem;
}

/* Metric cards */
.metric-card {
    background: linear-gradient(135deg, rgba(255,255,255,0.08) 0%, rgba(255,255,255,0.04) 100%);
    border: 1px solid rgba(255,255,255,0.12);
    border-radius: 16px;
    padding: 1.5rem;
    text-align: center;
    backdrop-filter: blur(10px);
    transition: transform 0.3s ease, box-shadow 0.3s ease;
}
.metric-card:hover {
    transform: translateY(-4px);
    box-shadow: 0 12px 40px rgba(138,43,226,0.3);
}
.metric-value {
    font-size: 2.5rem;
    font-weight: 800;
    background: linear-gradient(90deg, #c471ed, #12c2e9);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
}
.metric-label {
    color: rgba(255,255,255,0.6);
    font-size: 0.9rem;
    font-weight: 500;
    margin-top: 0.3rem;
}

/* Section headers */
.section-header {
    font-size: 1.6rem;
    font-weight: 700;
    color: #ffffff;
    margin: 1.5rem 0 1rem 0;
    padding-bottom: 0.5rem;
    border-bottom: 2px solid rgba(138,43,226,0.5);
}

/* Info box */
.info-box {
    background: rgba(18, 194, 233, 0.1);
    border: 1px solid rgba(18, 194, 233, 0.3);
    border-radius: 12px;
    padding: 1rem 1.5rem;
    color: #b0e8ff;
    margin: 1rem 0;
}

/* Species badge */
.badge {
    display: inline-block;
    padding: 4px 14px;
    border-radius: 20px;
    font-size: 0.85rem;
    font-weight: 600;
    margin: 2px;
}

/* Prediction result */
.prediction-box {
    background: linear-gradient(135deg, rgba(0,200,150,0.2), rgba(18,194,233,0.2));
    border: 2px solid rgba(0,200,150,0.5);
    border-radius: 16px;
    padding: 1.5rem;
    text-align: center;
    margin-top: 1rem;
}
.prediction-species {
    font-size: 2rem;
    font-weight: 800;
    color: #00c896;
}

/* Tab styling */
[data-testid="stTab"] {
    background: rgba(255,255,255,0.05);
    border-radius: 10px;
    color: white !important;
}

/* All text white */
h1, h2, h3, h4, h5, p, span, label, div {
    color: #e0e0e0;
}

/* Selectbox & slider */
[data-testid="stSelectbox"] > div, [data-testid="stSlider"] { color: white; }

/* Plotly transparent bg handled inline */
</style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────
#  LOAD DATA
# ─────────────────────────────────────────────
@st.cache_data
def load_data():
    iris = load_iris()
    df = pd.DataFrame(iris.data, columns=iris.feature_names)
    df['species'] = [iris.target_names[t] for t in iris.target]
    df['target'] = iris.target
    return df, iris

df, iris = load_data()

SPECIES_COLORS = {
    'setosa': '#f64f59',
    'versicolor': '#12c2e9',
    'virginica': '#c471ed'
}

PLOTLY_LAYOUT = dict(
    paper_bgcolor='rgba(0,0,0,0)',
    plot_bgcolor='rgba(255,255,255,0.03)',
    font=dict(color='#e0e0e0', family='Inter'),
    legend=dict(bgcolor='rgba(0,0,0,0.3)', bordercolor='rgba(255,255,255,0.2)', borderwidth=1)
)

# ─────────────────────────────────────────────
#  SIDEBAR
# ─────────────────────────────────────────────
with st.sidebar:
    st.markdown("## ⚙️ Configuration")
    st.markdown("---")

    st.markdown("### 🤖 Choose Classifier")
    classifier_name = st.selectbox(
        "Model",
        ["Logistic Regression", "K-Nearest Neighbors", "Decision Tree"],
        label_visibility="collapsed"
    )

    st.markdown("### 🔀 Train/Test Split")
    test_size = st.slider("Test Size (%)", 10, 40, 20, 5) / 100

    st.markdown("### 🎲 Random Seed")
    random_state = st.slider("Seed", 0, 100, 42)

    st.markdown("---")

    # Model-specific params
    if classifier_name == "K-Nearest Neighbors":
        st.markdown("### 📐 KNN Parameters")
        n_neighbors = st.slider("Number of Neighbors (k)", 1, 15, 5)
    elif classifier_name == "Decision Tree":
        st.markdown("### 🌲 Decision Tree Parameters")
        max_depth = st.slider("Max Depth", 1, 10, 3)
    elif classifier_name == "Logistic Regression":
        st.markdown("### 📈 Logistic Regression Parameters")
        C_val = st.select_slider("Regularization (C)", options=[0.01, 0.1, 1.0, 10.0, 100.0], value=1.0)

    st.markdown("---")
    st.markdown("""
    <div style='text-align:center; color:rgba(255,255,255,0.4); font-size:0.8rem; margin-top:1rem;'>
        🌸 Iris Flower Classifier<br>
        QSkill AI/ML Internship 2026
    </div>
    """, unsafe_allow_html=True)

# ─────────────────────────────────────────────
#  HERO BANNER
# ─────────────────────────────────────────────
st.markdown("""
<div class='hero-banner'>
    <h1>🌸 Iris Flower Classifier</h1>
    <p>Classify iris flowers into Setosa, Versicolor & Virginica using Machine Learning</p>
</div>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────
#  TABS
# ─────────────────────────────────────────────
tab1, tab2, tab3, tab4 = st.tabs(["📊 Dataset Explorer", "🤖 Model Training", "📈 Evaluation", "🔮 Predict"])

# ════════════════════════════════════════════
# TAB 1: DATASET EXPLORER
# ════════════════════════════════════════════
with tab1:
    st.markdown("<div class='section-header'>📋 Dataset Overview</div>", unsafe_allow_html=True)

    # Quick stats
    col1, col2, col3, col4 = st.columns(4)
    stats = [
        ("150", "Total Samples"),
        ("3", "Species"),
        ("4", "Features"),
        ("0", "Missing Values"),
    ]
    for col, (val, label) in zip([col1, col2, col3, col4], stats):
        with col:
            st.markdown(f"""
            <div class='metric-card'>
                <div class='metric-value'>{val}</div>
                <div class='metric-label'>{label}</div>
            </div>
            """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    col_left, col_right = st.columns([1, 1])

    with col_left:
        st.markdown("#### 📌 Raw Data (first 10 rows)")
        st.dataframe(
            df.head(10).style.map(
                lambda v: 'background-color: rgba(138,43,226,0.2)' if isinstance(v, str) else '',
            ),
            use_container_width=True
        )

    with col_right:
        st.markdown("#### 📌 Statistical Summary")
        st.dataframe(
            df.drop(columns=['target', 'species']).describe().round(2),
            use_container_width=True
        )

    st.markdown("---")
    st.markdown("<div class='section-header'>📊 Visual Exploration</div>", unsafe_allow_html=True)

    # Species distribution pie
    col_pie, col_hist = st.columns(2)
    with col_pie:
        species_counts = df['species'].value_counts()
        fig_pie = go.Figure(data=[go.Pie(
            labels=species_counts.index,
            values=species_counts.values,
            hole=0.5,
            marker=dict(colors=['#f64f59', '#12c2e9', '#c471ed']),
        )])
        fig_pie.update_layout(
            title="Species Distribution",
            **PLOTLY_LAYOUT,
            height=350
        )
        st.plotly_chart(fig_pie, use_container_width=True)

    with col_hist:
        feature = st.selectbox("Select Feature for Histogram", iris.feature_names)
        fig_hist = px.histogram(
            df, x=feature, color='species',
            color_discrete_map=SPECIES_COLORS,
            barmode='overlay',
            opacity=0.75,
            title=f"Distribution of {feature}"
        )
        fig_hist.update_layout(**PLOTLY_LAYOUT, height=350)
        st.plotly_chart(fig_hist, use_container_width=True)

    # Scatter plot
    st.markdown("#### 🔵 Scatter Plot")
    col_s1, col_s2 = st.columns(2)
    with col_s1:
        x_feat = st.selectbox("X-axis Feature", iris.feature_names, index=0)
    with col_s2:
        y_feat = st.selectbox("Y-axis Feature", iris.feature_names, index=2)

    fig_scatter = px.scatter(
        df, x=x_feat, y=y_feat, color='species',
        color_discrete_map=SPECIES_COLORS,
        symbol='species',
        title=f"{x_feat} vs {y_feat}",
        size_max=10,
        opacity=0.85
    )
    fig_scatter.update_traces(marker=dict(size=9))
    fig_scatter.update_layout(**PLOTLY_LAYOUT, height=400)
    st.plotly_chart(fig_scatter, use_container_width=True)

    # Pairplot via subplots
    st.markdown("#### 🔗 Feature Correlation Heatmap")
    corr = df.drop(columns=['target', 'species']).corr()
    fig_corr = go.Figure(data=go.Heatmap(
        z=corr.values,
        x=corr.columns.tolist(),
        y=corr.columns.tolist(),
        colorscale='Viridis',
        text=corr.round(2).values,
        texttemplate='%{text}',
        showscale=True,
        colorbar=dict(tickfont=dict(color='white'))
    ))
    fig_corr.update_layout(**PLOTLY_LAYOUT, height=380, title="Feature Correlation Matrix")
    st.plotly_chart(fig_corr, use_container_width=True)

# ════════════════════════════════════════════
# TAB 2: MODEL TRAINING
# ════════════════════════════════════════════
with tab2:
    st.markdown("<div class='section-header'>🤖 Model Training</div>", unsafe_allow_html=True)

    # Prepare data
    X = df[iris.feature_names]
    y = df['target']

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )

    scaler = StandardScaler()
    X_train_sc = scaler.fit_transform(X_train)
    X_test_sc = scaler.transform(X_test)

    # Build model
    if classifier_name == "Logistic Regression":
        model = LogisticRegression(C=C_val, max_iter=1000, random_state=random_state)
    elif classifier_name == "K-Nearest Neighbors":
        model = KNeighborsClassifier(n_neighbors=n_neighbors)
    else:
        model = DecisionTreeClassifier(max_depth=max_depth, random_state=random_state)

    model.fit(X_train_sc, y_train)
    y_pred = model.predict(X_test_sc)
    y_prob = model.predict_proba(X_test_sc) if hasattr(model, 'predict_proba') else None

    # Store in session
    st.session_state['model'] = model
    st.session_state['scaler'] = scaler
    st.session_state['y_pred'] = y_pred
    st.session_state['y_test'] = y_test

    st.markdown(f"""
    <div class='info-box'>
        ✅ <strong>{classifier_name}</strong> trained successfully!
        &nbsp;|&nbsp; Train samples: <strong>{len(X_train)}</strong>
        &nbsp;|&nbsp; Test samples: <strong>{len(X_test)}</strong>
    </div>
    """, unsafe_allow_html=True)

    col1, col2 = st.columns(2)
    with col1:
        st.markdown("#### 📋 Training Configuration")
        config_df = pd.DataFrame({
            'Parameter': ['Classifier', 'Test Size', 'Train Samples', 'Test Samples', 'Random Seed', 'Scaled'],
            'Value': [classifier_name, f"{int(test_size*100)}%", len(X_train), len(X_test), random_state, 'Yes (StandardScaler)']
        })
        st.dataframe(config_df, use_container_width=True, hide_index=True)

    with col2:
        st.markdown("#### 🔢 Class Distribution (Train)")
        train_dist = pd.Series(y_train).value_counts().reset_index()
        train_dist.columns = ['Class', 'Count']
        train_dist['Species'] = train_dist['Class'].map(dict(enumerate(iris.target_names)))
        fig_bar = px.bar(
            train_dist, x='Species', y='Count',
            color='Species',
            color_discrete_sequence=['#f64f59', '#12c2e9', '#c471ed'],
            title="Training Set Distribution"
        )
        fig_bar.update_layout(**PLOTLY_LAYOUT, height=300, showlegend=False)
        st.plotly_chart(fig_bar, use_container_width=True)

    if classifier_name == "Decision Tree":
        st.markdown("#### 🌲 Feature Importances")
        fi = pd.DataFrame({
            'Feature': iris.feature_names,
            'Importance': model.feature_importances_
        }).sort_values('Importance', ascending=True)

        fig_fi = px.bar(fi, x='Importance', y='Feature', orientation='h',
                        color='Importance', color_continuous_scale='Viridis',
                        title="Decision Tree Feature Importances")
        fig_fi.update_layout(**PLOTLY_LAYOUT, height=300)
        st.plotly_chart(fig_fi, use_container_width=True)

    elif classifier_name == "Logistic Regression":
        st.markdown("#### 📊 Logistic Regression Coefficients")
        coef_df = pd.DataFrame(
            model.coef_,
            columns=iris.feature_names,
            index=iris.target_names
        )
        fig_coef = px.imshow(
            coef_df,
            color_continuous_scale='RdBu',
            title="Coefficient Heatmap (feature × class)"
        )
        fig_coef.update_layout(**PLOTLY_LAYOUT, height=300)
        st.plotly_chart(fig_coef, use_container_width=True)

# ════════════════════════════════════════════
# TAB 3: EVALUATION
# ════════════════════════════════════════════
with tab3:
    st.markdown("<div class='section-header'>📈 Model Evaluation</div>", unsafe_allow_html=True)

    if 'y_pred' not in st.session_state:
        st.warning("Please train a model first in the 'Model Training' tab.")
    else:
        y_pred = st.session_state['y_pred']
        y_test_ev = st.session_state['y_test']

        acc = accuracy_score(y_test_ev, y_pred)
        prec = precision_score(y_test_ev, y_pred, average='weighted')
        rec = recall_score(y_test_ev, y_pred, average='weighted')
        f1 = f1_score(y_test_ev, y_pred, average='weighted')

        # Metric cards
        col1, col2, col3, col4 = st.columns(4)
        for col, (val, label) in zip(
            [col1, col2, col3, col4],
            [(f"{acc*100:.1f}%", "Accuracy"),
             (f"{prec*100:.1f}%", "Precision"),
             (f"{rec*100:.1f}%", "Recall"),
             (f"{f1*100:.1f}%", "F1 Score")]
        ):
            with col:
                st.markdown(f"""
                <div class='metric-card'>
                    <div class='metric-value'>{val}</div>
                    <div class='metric-label'>{label}</div>
                </div>
                """, unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)

        col_cm, col_report = st.columns([1, 1])

        with col_cm:
            st.markdown("#### 🔲 Confusion Matrix")
            cm = confusion_matrix(y_test_ev, y_pred)
            fig_cm = go.Figure(data=go.Heatmap(
                z=cm,
                x=iris.target_names,
                y=iris.target_names,
                colorscale='Viridis',
                text=cm,
                texttemplate='<b>%{text}</b>',
                textfont=dict(size=18, color='white'),
                showscale=True,
                colorbar=dict(tickfont=dict(color='white'))
            ))
            fig_cm.update_layout(
                **PLOTLY_LAYOUT,
                xaxis_title="Predicted",
                yaxis_title="Actual",
                height=380,
                title="Confusion Matrix"
            )
            st.plotly_chart(fig_cm, use_container_width=True)

        with col_report:
            st.markdown("#### 📋 Classification Report")
            report = classification_report(
                y_test_ev, y_pred,
                target_names=iris.target_names,
                output_dict=True
            )
            report_df = pd.DataFrame(report).T.drop(columns=['support'], errors='ignore')
            report_df = report_df.drop(index=['accuracy'], errors='ignore')
            report_df = report_df.round(3)
            st.dataframe(
                report_df.style.background_gradient(cmap='Purples', axis=None),
                use_container_width=True
            )

            st.markdown("<br>", unsafe_allow_html=True)
            # Actual vs Predicted bar
            results_df = pd.DataFrame({
                'Sample': range(len(y_test_ev)),
                'Actual': [iris.target_names[i] for i in y_test_ev],
                'Predicted': [iris.target_names[i] for i in y_pred],
                'Correct': y_test_ev.values == y_pred
            })
            correct_counts = results_df['Correct'].value_counts()
            fig_res = go.Figure(data=[
                go.Bar(name='Correct', x=['Results'], y=[correct_counts.get(True, 0)], marker_color='#00c896'),
                go.Bar(name='Wrong', x=['Results'], y=[correct_counts.get(False, 0)], marker_color='#f64f59'),
            ])
            fig_res.update_layout(**PLOTLY_LAYOUT, barmode='stack', height=220, title="Correct vs Wrong Predictions")
            st.plotly_chart(fig_res, use_container_width=True)

        # Per-class metrics
        st.markdown("#### 🌸 Per-Class Performance")
        class_metrics = []
        for i, name in enumerate(iris.target_names):
            mask = y_test_ev.values == i
            pred_mask = y_pred == i
            tp = np.sum(mask & pred_mask)
            fp = np.sum(~mask & pred_mask)
            fn = np.sum(mask & ~pred_mask)
            p = tp / (tp + fp) if (tp + fp) > 0 else 0
            r = tp / (tp + fn) if (tp + fn) > 0 else 0
            f = 2 * p * r / (p + r) if (p + r) > 0 else 0
            class_metrics.append({'Species': name, 'Precision': round(p, 3), 'Recall': round(r, 3), 'F1': round(f, 3)})

        cm_df = pd.DataFrame(class_metrics)
        fig_class = px.bar(
            cm_df.melt(id_vars='Species', var_name='Metric', value_name='Score'),
            x='Species', y='Score', color='Metric', barmode='group',
            color_discrete_sequence=['#c471ed', '#12c2e9', '#f64f59'],
            title="Per-Class Metrics"
        )
        fig_class.update_layout(**PLOTLY_LAYOUT, height=350)
        st.plotly_chart(fig_class, use_container_width=True)

# ════════════════════════════════════════════
# TAB 4: PREDICT
# ════════════════════════════════════════════
with tab4:
    st.markdown("<div class='section-header'>🔮 Predict a New Sample</div>", unsafe_allow_html=True)

    st.markdown("""
    <div class='info-box'>
        🌺 Enter measurements of an iris flower to classify its species.
    </div>
    """, unsafe_allow_html=True)

    col1, col2 = st.columns(2)
    with col1:
        sepal_length = st.slider("Sepal Length (cm)", 4.0, 8.0, 5.4, 0.1)
        sepal_width = st.slider("Sepal Width (cm)", 2.0, 4.5, 3.4, 0.1)
    with col2:
        petal_length = st.slider("Petal Length (cm)", 1.0, 7.0, 1.3, 0.1)
        petal_width = st.slider("Petal Width (cm)", 0.1, 2.5, 0.2, 0.1)

    if st.button("🌸 Classify Flower", use_container_width=True):
        if 'model' not in st.session_state:
            st.error("Model not trained yet. Please visit the 'Model Training' tab first.")
        else:
            sample = np.array([[sepal_length, sepal_width, petal_length, petal_width]])
            sample_sc = st.session_state['scaler'].transform(sample)
            pred = st.session_state['model'].predict(sample_sc)[0]
            pred_name = iris.target_names[pred].capitalize()
            proba = st.session_state['model'].predict_proba(sample_sc)[0]

            emoji_map = {'Setosa': '🌹', 'Versicolor': '🌼', 'Virginica': '💜'}
            color_map = {'Setosa': '#f64f59', 'Versicolor': '#12c2e9', 'Virginica': '#c471ed'}

            st.markdown(f"""
            <div class='prediction-box' style='border-color:{color_map[pred_name]}'>
                <div style='font-size:3rem; margin-bottom:0.5rem'>{emoji_map[pred_name]}</div>
                <div class='prediction-species' style='color:{color_map[pred_name]}'>
                    Iris {pred_name}
                </div>
                <div style='color:rgba(255,255,255,0.6); margin-top:0.5rem; font-size:0.9rem'>
                    Confidence: {proba[pred]*100:.1f}%
                </div>
            </div>
            """, unsafe_allow_html=True)

            # Probability bar
            fig_prob = go.Figure(data=[
                go.Bar(
                    x=iris.target_names,
                    y=proba * 100,
                    marker=dict(color=['#f64f59', '#12c2e9', '#c471ed']),
                    text=[f"{p*100:.1f}%" for p in proba],
                    textposition='outside',
                    textfont=dict(color='white')
                )
            ])
            fig_prob.update_layout(
                **PLOTLY_LAYOUT,
                title="Prediction Probabilities (%)",
                yaxis_title="Probability (%)",
                height=320
            )
            st.plotly_chart(fig_prob, use_container_width=True)

    # Species reference card
    st.markdown("---")
    st.markdown("#### 🌺 Species Reference Guide")
    col1, col2, col3 = st.columns(3)
    species_info = [
        ("🌹 Setosa", "#f64f59", "Sepal: 4.3–5.8 cm\nPetal: 1.0–1.9 cm\nSmallest petals, easiest to identify"),
        ("🌼 Versicolor", "#12c2e9", "Sepal: 4.9–7.0 cm\nPetal: 3.0–5.1 cm\nMedium-sized, blue/violet flowers"),
        ("💜 Virginica", "#c471ed", "Sepal: 4.9–7.9 cm\nPetal: 4.5–6.9 cm\nLargest petals, most striking"),
    ]
    for col, (name, color, info) in zip([col1, col2, col3], species_info):
        with col:
            st.markdown(f"""
            <div class='metric-card' style='border-color:{color}40; text-align:left'>
                <div style='font-size:1.3rem; font-weight:700; color:{color}'>{name}</div>
                <div style='color:rgba(255,255,255,0.6); font-size:0.85rem; margin-top:0.5rem; white-space:pre-line'>{info}</div>
            </div>
            """, unsafe_allow_html=True)
