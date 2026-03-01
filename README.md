# Contradictory, My Dear Watson

> Detect contradiction and entailment in multilingual text using Natural Language Inference.

## About

| | |
|---|---|
| **Type** | NLP / Classification |
| **Metric** | Accuracy |
| **Kaggle** | [Contradictory, My Dear Watson](https://www.kaggle.com/competitions/contradictory-my-dear-watson) |
| **Live Demo** | [HuggingFace Space](https://huggingface.co/spaces/yusufbodur/KG_ContradictoryWatson_NLP) |

## Project Files

| File | Purpose |
|------|---------|
| `notebook.ipynb` | End-to-end ML pipeline |
| `streamlit_app.py` | Interactive demo app |
| `data/` | Dataset files *(not tracked by Git)* |
| `models/` | Saved model artifacts |
| `outputs/` | Submission CSV |

## How to Run

**1. Install dependencies**
```bash
pip install -r requirements.txt
```

**2. Add data** — Download from the [Kaggle competition page](https://www.kaggle.com/competitions/contradictory-my-dear-watson) and place files in `data/`.

**3. Run the notebook**
```bash
jupyter notebook notebook.ipynb
```

**4. Launch the demo app**
```bash
streamlit run streamlit_app.py
```
