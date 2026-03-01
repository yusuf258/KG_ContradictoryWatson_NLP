import streamlit as st
import pandas as pd
import joblib
import os
import numpy as np
from sentence_transformers import SentenceTransformer
import plotly.express as px

# --- Page Config ---
st.set_page_config(
    page_title="Contradictory My Dear Watson V4",
    page_icon="🕵️",
    layout="wide"
)


# ── KagglePro: Competition Banner
st.html(
    """<div style="background:linear-gradient(90deg,#0f3460,#16213e);border-left:4px solid #4fc3f7;color:#e0e0e0;padding:0.4rem 1rem;border-radius:4px;margin-bottom:0.6rem;font-size:0.85rem;">
    🏆 <a href="https://www.kaggle.com/competitions/contradictory-my-dear-watson" target="_blank" style="color:#4fc3f7;text-decoration:none;">Contradictory, My Dear Watson - NLI</a>
    &nbsp;|&nbsp; 📊 Multi-Class Classification (NLP)
    &nbsp;|&nbsp; Metric: <b>Accuracy</b>
    </div>"""
)

MODEL_DIR = os.path.join(os.path.dirname(__file__), "models")

# --- Helper Functions ---
def resolve_model_path(filename):
    possible_paths = [
        os.path.join("models", filename),
        os.path.join("src", filename),
        filename,
        os.path.join("..", "models", filename),
        os.path.join(MODEL_DIR, filename)
    ]
    for path in possible_paths:
        if os.path.exists(path):
            return path
    return None

@st.cache_resource
def load_sentence_transformer():
    # Use the same model as V4 notebook
    model_name = 'sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2'
    return SentenceTransformer(model_name)

@st.cache_resource
def load_classifier():
    model_path = resolve_model_path("best_model.pkl")
    if model_path:
        return joblib.load(model_path)
    return None

def create_siamese_features(premise, hypothesis, model):
    """
    Creates [u, v, |u-v|] feature vector for inference.
    """
    # 1. Encode separately
    u = model.encode([premise]) # Shape: (1, 384)
    v = model.encode([hypothesis]) # Shape: (1, 384)
    
    # 2. Difference
    diff = np.abs(u - v)
    
    # 3. Concatenate
    features = np.hstack([u, v, diff]) # Shape: (1, 1152)
    return features

# --- Main App ---
def main():
    st.title("🕵️ Contradictory My Dear Watson (V4 - Siamese)")
    # ── KagglePro: About Expander
    with st.expander("ℹ️ About this Competition"):
        st.markdown(
            """
            **Competition:** [Contradictory, My Dear Watson - NLI](https://www.kaggle.com/competitions/contradictory-my-dear-watson)  \n
            **Type:** Multi-Class Classification (NLP) &nbsp;|&nbsp; **Metric:** Accuracy  \n

            Çok dilli metin çiftleri arasındaki çelişki ve gereklilik ilişkisini tespit ediyoruz.

            > *Submission bu uygulama üzerinden değil; `outputs/` klasöründeki CSV dosyasıyla yapılmaktadır.*
            """
        )

    st.markdown("""
    **[TR]** V4: Siyam Mimarisi (Siamese Architecture) kullanılarak eğitilmiş NLI modeli.
    **[EN]** V4: NLI model trained using Siamese Architecture features [u, v, |u-v|].
    """)

    # Load Resources
    with st.spinner("Loading AI Models..."):
        st_model = load_sentence_transformer()
        clf = load_classifier()

    if clf is None:
        st.error("🚨 Classifier (`best_model.pkl`) not found! Run the V4 notebook first.")
        return

    # Tabs
    tab1, tab2 = st.tabs(["📝 Single Pair Check", "📁 Batch Prediction (CSV)"])

    # --- TAB 1: Manual Input ---
    with tab1:
        c1, c2 = st.columns(2)
        with c1:
            premise = st.text_area("Premise", "The dogs are running in the park.")
            st.caption(f"📝 premise: {len(premise)} characters")
        with c2:
            hypothesis = st.text_area("Hypothesis", "The cats are sleeping on the sofa.")
            
        if st.button("Analyze Relationship"):
            if premise and hypothesis:
                try:
                    # Feature Extraction (V4 Method)
                    features = create_siamese_features(premise, hypothesis, st_model)
                    
                    # Prediction
                    prediction = clf.predict(features)[0]
                    proba = clf.predict_proba(features)[0] if hasattr(clf, "predict_proba") else None
                    
                    # Display
                    labels = {0: "Entailment (Destekliyor)", 1: "Neutral (Nötr)", 2: "Contradiction (Çelişiyor)"}
                    result_label = labels.get(prediction, str(prediction))
                    
                    st.divider()
                    
                    if proba is not None:
                        c_res, c_chart = st.columns([1, 2])
                        with c_res:
                            if prediction == 0: st.success(f"Result: {result_label}")
                            elif prediction == 2: st.error(f"Result: {result_label}")
                            else: st.warning(f"Result: {result_label}")
                        
                        with c_chart:
                            chart_data = pd.DataFrame({
                                "Class": ["Entailment", "Neutral", "Contradiction"],
                                "Confidence": proba
                            })
                            fig = px.bar(chart_data, x="Class", y="Confidence", color="Class")
                            st.plotly_chart(fig, use_container_width=True)
                    else:
                        st.info(f"Prediction: {result_label}")
                        
                except Exception as e:
                    st.error(f"Error: {e}")

    # --- TAB 2: Batch Input ---
    with tab2:
        st.subheader("Upload CSV")
        uploaded_file = st.file_uploader("Upload CSV", type=["csv"])

        if uploaded_file:
            try:
                df = pd.read_csv(uploaded_file)
                if 'premise' not in df.columns or 'hypothesis' not in df.columns:
                    st.error("CSV must contain 'premise' and 'hypothesis' columns.")
                else:
                    st.write("Preview:", df.head())
                    
                    if st.button("Predict Batch"):
                        with st.spinner("Processing..."):
                            # Batch Encoding for Speed
                            u = st_model.encode(df['premise'].tolist(), batch_size=32, show_progress_bar=True)
                            v = st_model.encode(df['hypothesis'].tolist(), batch_size=32, show_progress_bar=True)
                            diff = np.abs(u - v)
                            features = np.hstack([u, v, diff])
                            
                            preds = clf.predict(features)
                        
                        df['prediction'] = preds
                        st.success("Analysis Complete!")
                        st.write(df[['premise', 'hypothesis', 'prediction']].head())
                        
                        csv = df.to_csv(index=False).encode('utf-8')
                        st.download_button("Download Predictions", csv, "submission.csv", "text/csv")
                        
            except Exception as e:
                st.error(f"Error: {e}")

if __name__ == "__main__":
    main()

# ── KagglePro: Footer
st.markdown("---")
st.markdown(
    "<div style='text-align:center;color:gray;font-size:0.75rem;padding:0.3rem;'>"
    "📁 <code>10_ContradictoryWatson_NLP</code> &nbsp;|&nbsp; "
    "<a href='https://www.kaggle.com/competitions/contradictory-my-dear-watson' target='_blank' style='color:#4fc3f7;'>"
    "Kaggle Competition</a> &nbsp;|&nbsp; "
    "Metric: Accuracy"
    "</div>",
    unsafe_allow_html=True,
)
