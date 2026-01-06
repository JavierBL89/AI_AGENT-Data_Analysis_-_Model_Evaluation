

### Title: Agentic Data Evaluation System using LangChain
### Description:
An autonomous LLM agent that discovers datasets, infers task type (classification vs regression), performs model-aware preprocessing, and evaluates multiple machine learning models end-to-end using tool-based reasoning.

# Overview

The Problem it solves:

Data scientists spend significant time cleaning datasets, selecting features, choosing appropriate models, and evaluating performance.
This project demonstrates how an LLM-powered agent can autonomously perform dataset inspection, preprocessing, task inference, model selection, and evaluation using structured tool-based reasoning.


# 🧠 Agentic Data Evaluation System

An **autonomous data analysis and model evaluation agent** built with **LangChain** that can discover datasets, infer learning tasks, perform model‑aware preprocessing, and evaluate multiple machine‑learning models end‑to‑end using tool‑based reasoning.

This project showcases how **agentic AI** can automate large parts of a data scientist’s workflow while remaining transparent, safe, and reproducible.

---

## 🚀 What This Project Does

Given a folder of CSV datasets and a high‑level prompt like:

> *“Evaluate all datasets automatically.”*

The agent will autonomously:

1. Discover available datasets
2. Infer the most likely target column
3. Determine whether the task is **classification** or **regression**
4. Apply task‑appropriate preprocessing
5. Train and evaluate multiple models
6. Select the best model using quantitative metrics
7. Return a structured, explainable summary of results

All decisions are made via **explicit tool calls**, not hidden prompt magic.

---

## ✨ Key Features

* Automatic dataset discovery
* Target column inference
* Task type inference (classification vs regression)
* Data cleaning & missing‑value handling
* Numeric conversion & categorical encoding
* Correlation reduction & feature standardization
* Multi‑model evaluation (Random Forest, Linear/Ridge)
* Rich metrics (Accuracy, F1, RMSE, R², MAE)
* Agentic execution with explainable steps

---

## 🏗️ Architecture Overview

```
User Prompt
    ↓
LLM Agent (LangChain)
    ↓
Tool Selection & Planning
    ↓
Preprocessing Pipeline
    ↓
Model Training & Evaluation
    ↓
Metrics + Best Model Selection
```

---

## 🧰 Tech Stack

* **Python 3.10**
* **LangChain** (agents + tools)
* **scikit‑learn**
* **pandas / numpy**
* **Random Forest, Linear, Ridge models**
* **Tool‑based orchestration**

---

## 📁 Project Structure

```
agentic-data-evaluator/
│
├── data/
│   ├── classification_dataset.csv
│   └── regression-dataset.csv
│
├── tool_kit/
│   ├──   # dataset discovery & loading
│   ├──   # summaries & target inference
│   ├──   # cleaning, OHE, correlation, scaling
│   ├──   # classification & regression evaluators
│   └──   # prepare_and_evaluate pipeline
│
├── agent/
│   ├── agent.py              # agent + executor
│   └── prompt.py             # system prompt & constraints
│
├── main.py                   # CLI entry point
├── requirements.txt
└── README.md
```

---

## 🧪 Example Agent Trace

For a regression dataset, the agent may execute:

```
clean_dataset
convert_columns_to_numeric
one_hot_encode_categoricals
reduce_feature_correlation
standardize_numeric_features
evaluate_random_forest
evaluate_ridge
→ selected best model by RMSE
```

Each step is explicit, inspectable, and reproducible.

---

## ⚙️ How to Run

### 1️⃣ Install dependencies

```bash
pip install -r requirements.txt
```

### 2️⃣ Add datasets

Place CSV files into the `data/` directory.

### 3️⃣ Run the agent

```bash
python main.py
```

Example prompt:

```text
Evaluate all datasets automatically
```

---

## 🔐 Design & Safety Considerations

This agent is intentionally designed to:

* Avoid data leakage by keeping preprocessing explicit
* Select models based on task‑appropriate metrics
* Prevent silent failures by validating each tool output
* Keep intermediate steps explainable (optional verbose mode)

Token usage and complexity are controlled by:

* Structured tool calls
* Cached datasets
* Minimal schema descriptions

---

## 🎯 Why This Project Matters

This project demonstrates:

* End‑to‑end ML reasoning, not just model fitting
* Practical use of LLMs as **orchestrators**, not predictors
* Strong separation of concerns (profiling, preprocessing, evaluation)
* Production‑aligned patterns for automated data science

It is directly relevant to **ML Engineer**, **Data Scientist**, and **AI Engineer** roles.

---

## 🔮 Future Extensions

* Cross‑validation & hyperparameter search
* Automated feature importance reporting
* Dataset drift detection
* Model registry integration
* Visualization & report generation

---

## 📄 License

MIT

---

**Built to demonstrate agentic AI applied to real‑world machine learning workflows.**





**How to explain this in an interview (memorize this)**
“I use Ridge as the primary linear baseline because it’s stable under multicollinearity, which is common after one-hot encoding. Lasso is useful for feature selection, but it can be unstable with correlated features, so I treat it as an optional model rather than the default.”


6️⃣ Turn it into a CLI or mini app

Make it feel “real”:

python app.py --auto
python app.py --file housing.csv --target price  



7️⃣ How to describe it on your resume (copy-paste ready)
Resume bullet (this matters more than code)

• Built an agentic AI system using LangChain that autonomously evaluates tabular datasets by inferring task type, preprocessing features, and benchmarking machine-learning models with minimal human input.

Optional second bullet:

• Implemented modular tool-based pipelines for data cleaning, encoding, correlation reduction, and model evaluation, enabling explainable LLM decision-making.

8️⃣ What this project proves about you

This project demonstrates you can:

✅ Build LLM agents (not just call APIs)
✅ Design tool interfaces
✅ Understand ML workflows
✅ Handle real-world messy data
✅ Think like a product engineer

That’s ML Engineer / Applied AI Engineer level.



🗣️ What to say (verbatim, ~30 seconds)

“This is an agentic data evaluation system I built using LangChain.

The agent discovers datasets, infers whether each one is a classification or regression problem, automatically cleans and preprocesses the data, and evaluates multiple machine learning models.

Here you can see the agent selecting tools step by step — cleaning, encoding, reducing correlation, and then comparing Random Forest against a linear baseline.

The final output reports the task type, chosen model, and evaluation metrics — all without manual intervention.”