from langchain_core.tools import tool
from typing import List, Optional, Union, Dict, Any
import glob
import os
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LinearRegression, Ridge
import numpy as np
from sklearn.metrics import (
    accuracy_score, f1_score, roc_auc_score,
    r2_score, mean_squared_error, mean_absolute_error
)



"""
How an agent would chain these (example)

   1. If your raw dataset is "train.csv" and target is "label":
   2. clean_dataset("train.csv") → "train.csv__cleaned"
   3. convert_columns_to_numeric("train.csv__cleaned") → "train.csv__cleaned__numeric"
   4. handle_missing_values("train.csv__cleaned__numeric", drop_rows_if_target_missing="label")
   5. one_hot_encode_categoricals(...)
   6. reduce_feature_correlation(..., exclude_columns=["label"])
   7. evaluate_classification_dataset(file_name=<latest_key>, target_column="label")

That’s the “clean → numeric → impute → encode → de-correlate → evaluate” pipeline you asked for.
"""

#-------------------AUTOMATIC PIPELINE---------------------------#
@tool
def prepare_and_evaluate(
    file_name: str,
    target_column: Optional[str] = None,
    correlation_threshold: float = 0.95,
    ohe_max_unique: int = 50
) -> Dict[str, Any]:
    """
    Fully automatic pipeline:
    - choose target if not provided
    - infer task
    - clean -> numeric conversion -> impute -> one-hot encode -> drop correlated features
    - evaluate with appropriate evaluator
    Returns a single structured report including the pipeline steps.
    """
    try:
        steps: List[Dict[str, Any]] = []

        # ensure dataset is loaded/cached
        _ensure_df(file_name)

        # choose target if not provided
        if target_column is None:
            t = suggest_target_column.invoke({"file_name": file_name})
            if not t.get("ok", True) and "suggested_target" not in t:
                return {"ok": False, "error": f"suggest_target_column failed: {t}"}
            target_column = t["suggested_target"]
            steps.append({"step": "suggest_target_column", "result": t})

        # infer task
        task_info = infer_task_type.invoke({"file_name": file_name, "target_column": target_column})
        if task_info.get("ok") is False:
            return task_info
        task = task_info["task"]
        steps.append({"step": "infer_task_type", "result": task_info})

        # preprocess chain
        cleaned = clean_dataset.invoke({"file_name": file_name})
        if cleaned.get("ok") is False:
            return cleaned
        cur = cleaned["output"]
        steps.append({"step": "clean_dataset", "result": cleaned})

        numeric = convert_columns_to_numeric.invoke({"file_name": cur})
        if numeric.get("ok") is False:
            return numeric
        cur = numeric["output"]
        steps.append({"step": "convert_columns_to_numeric", "result": numeric})

        imputed = handle_missing_values.invoke({"file_name": cur, "drop_rows_if_target_missing": target_column})
        if imputed.get("ok") is False:
            return imputed
        cur = imputed["output"]
        steps.append({"step": "handle_missing_values", "result": imputed})

        ohe = one_hot_encode_categoricals.invoke({"file_name": cur, "max_unique": ohe_max_unique})
        if ohe.get("ok") is False:
            return ohe
        cur = ohe["output"]
        steps.append({"step": "one_hot_encode_categoricals", "result": ohe})

        corr = reduce_feature_correlation.invoke({
            "file_name": cur,
            "threshold": correlation_threshold,
            "exclude_columns": [target_column],
        })
        if corr.get("ok") is False:
            return corr
        cur = corr["output"]
        steps.append({"step": "reduce_feature_correlation", "result": corr})
        
        # Scale numeric features for Linear and Ridge regression
        scaled = standardize_numeric_features.invoke({
            "file_name": cur,
            "exclude_columns": [target_column]
        })
        if scaled.get("ok") is False:
            return scaled
        cur = scaled["output"]
        steps.append({"step": "standardize_numeric_features", "result": scaled})

        # evaluate (this should return {"ok": True, "metrics": {...}} from the patched evaluators)
        # evaluate
        if task == "classification":
            eval_res = evaluate_classification_dataset.invoke({
                "file_name": cur,
                "target_column": target_column
            })

        elif task == "regression":
            # Random Forest
            rf = evaluate_regression_dataset.invoke({
                "file_name": cur,
                "target_column": target_column
            })
            # Ridge baseline (alpha > 0). If you want pure Linear, set alpha=0.
            lin = evaluate_linear_regression.invoke({
                "file_name": cur,
                "target_column": target_column,
                "alpha": 1.0
            })

            # If either failed, return a useful error
            if rf.get("ok") is False and lin.get("ok") is False:
                return {
                    "ok": False,
                    "error": "Both regression evaluators failed.",
                    "random_forest_error": rf,
                    "linear_or_ridge_error": lin,
                    "pipeline_steps": steps,
                    "final_preprocessed_key": cur,
                }

            # Choose best by RMSE among successful results
            candidates = []
            if rf.get("ok") is True:
                # ensure model name exists
                rf = {**rf, "model": rf.get("model", "random_forest")}
                candidates.append(rf)
            if lin.get("ok") is True:
                lin = {**lin, "model": lin.get("model", "ridge" if lin.get("alpha", 0) > 0 else "linear")}
                candidates.append(lin)

            best = min(candidates, key=lambda x: x["metrics"]["rmse"])

            eval_res = {
                "ok": True,
                "task": "regression",
                "best_model": best["model"],
                "best_metrics": best["metrics"],
                "comparison": {
                    "random_forest": rf,
                    "linear_or_ridge": lin
                }
            }

        else:
            return {"ok": False, "error": f"Unknown task '{task}'"}



        if eval_res.get("ok") is False:
            return eval_res
        return {
            "ok": True,
            "original_file": file_name,
            "final_preprocessed_key": cur,
            "target_column": target_column,
            "task": task,
            "evaluation": eval_res,
            "pipeline_steps": steps,
        }

    except Exception as e:
        return {"ok": False, "error": str(e)}

#----------------------------------------------#
@tool
def list_csv_files() -> Optional[List[str]]: # can return None if no files found or a List of file names
     """List all CSV file names in the local directory.

    Returns:
        A list containing CSV file names.
        If no CSV files are found, returns None.
    """
     csv_files= glob.glob(os.path.join("./data/", "*.csv"))
     if not csv_files:
          return None
     
     return [os.path.basename(file) for file in csv_files]


DATAFRAME_CACHE = {} # Global cache to store loaded DataFrames necessary to mantain data between tool calls

@tool
def preload_datasets(paths: List[str]) -> str:
    """
    Loads CSV files into a global cache if not already loaded.
    
    This function helps to efficiently manage datasets by loading them once
    and storing them in memory for future use. Without caching, you would
    waste tokens describing dataset contents repeatedly in agent responses.
    
    Args:
        paths: A list of file paths to CSV files.

    Returns:
        A message summarizing which datasets were loaded or already cached.
    """
    loaded=[]
    cached=[]
    for path in paths:
        if path not in DATAFRAME_CACHE:
            DATAFRAME_CACHE[path] = pd.read_csv(os.path.join("./data/", path))
            loaded.append(path)
        else:
            cached.append(path)
    return(
        f"Loaded datasets: {loaded}\n"
        f"Cached datasets: {cached}"
    )
              
@tool
def infer_task_type(file_name: str, target_column: str) -> Dict[str, Any]:
    """Infer whether the target implies classification or regression."""
    if file_name not in DATAFRAME_CACHE:
        DATAFRAME_CACHE[file_name] = pd.read_csv(os.path.join("./data/", file_name))

    df = DATAFRAME_CACHE[file_name]
    if target_column not in df.columns:
        return {"error": f"Target column '{target_column}' not found."}

    y = df[target_column].dropna()
    if pd.api.types.is_numeric_dtype(y):
        n_unique = int(y.nunique())
        task = "classification" if n_unique <= 20 else "regression"
    else:
        task = "classification"

    return {
        "file_name": file_name,
        "target_column": target_column,
        "task": task,
        "n_unique_target": int(y.nunique()),
        "dtype": str(df[target_column].dtype),
    }


@tool
def suggest_target_column(file_name: str) -> Dict[str, Any]:
    """Suggest likely target column using common naming heuristics; fallback to last column."""
    try:
        df = _ensure_df(file_name)
        candidates = ["target", "label", "y", "class", "outcome"]
        lower_map = {c.lower(): c for c in df.columns}
        for cand in candidates:
            if cand in lower_map:
                return {"ok": True, "file_name": file_name, "suggested_target": lower_map[cand], "reason": f"matched '{cand}'"}
        return {"ok": True, "file_name": file_name, "suggested_target": df.columns[-1], "reason": "defaulted to last column"}
    except Exception as e:
        return {"ok": False, "error": str(e)}


def _save_variant(src_key: str, df: pd.DataFrame, suffix: str) -> str:
    """Save a transformed variant into cache and return new key."""
    new_key = f"{src_key}__{suffix}"
    DATAFRAME_CACHE[new_key] = df
    return new_key


@tool
def get_dataset_summaries (dataset_paths: List[str]) -> List[Dict[str, Any]]:
    """
    Analyze multiple CSV files and return metadata summaries for each.

    Args:
        dataset_paths (List[str]): 
            A list of file paths to CSV datasets.

    Returns:
        List[Dict[str, Any]]: 
            A list of summaries, one per dataset, each containing:
            - "file_name": The path of the dataset file.
            - "column_names": A list of column names in the dataset.
            - "data_types": A dictionary mapping column names to their data types (as strings).
    """
    summaries = []
    for path in dataset_paths:
        # Load and cache the dataset if not already cached
        if path not in DATAFRAME_CACHE:
            DATAFRAME_CACHE[path] = pd.read_csv(os.path.join("./data/", path))

        df = DATAFRAME_CACHE[path]
        #build summary
        summary = {
            "file_name": path,
            "column_names": df.columns.tolist(),
            "data_types": {col: str(dtype) for col, dtype in df.dtypes.items()},
        }
        summaries.append(summary)

    return summaries

@tool
def call_dataframe_method(file_name:str, method:str) ->str:
    """
    Execute a method on a DataFrame and return the result.
    This tool lets you run simple DataFrame methods like 'head', 'tail', or 'describe' 
    on a dataset that has already been loaded and cached using 'preload_datasets'.
    Args:
        file_name (str): The path or name of the dataset in the global cache.
        method (str): The name of the method to call on the DataFrame. Only no-argument 
                        methods are supported (e.g., 'head', 'describe', 'info').
    Returns:
        str: The output of the method as a formatted string, or an error message if 
                the dataset is not found or the method is invalid.
    Example:
        call_dataframe_method(file_name="data.csv", method="head")
    """
    # try to get the Dataframe from the cache, or laod it if not present in cache
    if file_name not in DATAFRAME_CACHE:
        try:
            DATAFRAME_CACHE[file_name] = pd.read_csv(os.path.join("./data/", file_name))
        except FileNotFoundError:
            return f"Dataset '{file_name}' not found in cache or local directory."
        except Exception as e:
            return f"Error loading dataset '{file_name}': {str(e)}"
        
    df = DATAFRAME_CACHE[file_name]
    fucn = getattr(df,method, None)
    if not callable(fucn):
        return f"Method '{method}' is not valid for DataFrame."
    try:
        result = fucn()
        return str(result)
    except Exception as e:
        return f"Error executing method '{method}' on dataset '{file_name}': {str(e)}"
    
@tool
def clean_dataset(
    file_name: str,
    drop_duplicates: bool = True,
    strip_column_names: bool = True,
    lowercase_column_names: bool = False,
    drop_all_null_columns: bool = True) -> Dict[str, Any]:
    """
    Basic cleaning: normalize column names, drop duplicates, drop all-null columns.
    Returns a new cached dataset key.
    """
    try:
        if file_name not in DATAFRAME_CACHE:
            DATAFRAME_CACHE[file_name] = pd.read_csv(os.path.join("./data/", file_name))
        
        df = DATAFRAME_CACHE[file_name]
        before = df.shape

        if strip_column_names:
            df.columns = df.columns.str.strip()
        
        if lowercase_column_names:
            df.columns = df.columns.str.lower()
        
        if drop_duplicates:
            df = df.drop_duplicates()
        
        dropped_cols = []
        if drop_all_null_columns:
            null_cols = [c for c in df.columns if df[c].isna().all()]
            if null_cols:
                dropped_cols = null_cols
                df = df.drop(columns=null_cols)
        
        cleaned_key = f"cleaned_{file_name}"
        DATAFRAME_CACHE[cleaned_key] = df
        
        after = df.shape
        out_key = _save_variant(file_name, df, "cleaned")

        return {
            "ok": True,
            "input": file_name,
            "output": out_key,
            "before_shape": list(before),
            "after_shape": list(after),
            "dropped_all_null_columns": dropped_cols,
            "summary": f"Cleaned dataset. Shape {before} -> {after}."
        }
    except Exception as e:
        return {"ok": False, "error": str(e)}
    except FileNotFoundError:
        return {"error": f"Dataset '{file_name}' not found in cache or local directory."}


@tool
def convert_columns_to_numeric(
    file_name: str,
    columns: Optional[List[str]] = None,
    errors: str = 'coerce'
) -> Dict[str, Any]:
    """
    Convert specified columns (or all object columns if columns=None) to numeric.
    errors='coerce' will turn non-parsable values into NaN.
    Returns a new cached dataset key.
    """
    try:
        if file_name not in DATAFRAME_CACHE:
            DATAFRAME_CACHE[file_name] = pd.read_csv(os.path.join("./data/", file_name))
        
        df = DATAFRAME_CACHE[file_name]

        if columns is None:
            columns = [c for c in df.columns if df[c].dtype == "object"]
        
        converted_cols = []
        for c in columns:
            if c in df.columns:
                before_na = int(df[c].isna().sum())
                df[c] = pd.to_numeric(df[c], errors=errors)
                after_na = int(df[c].isna().sum())
                converted_cols.append({"column": c, "na_before": before_na, "na_after": after_na})
        out_key = _save_variant(file_name, df, "numeric")
        return {
            "ok": True,
            "input": file_name,
            "output": out_key,
            "converted": converted_cols,
            "summary": f"Converted {len(converted_cols)} columns to numeric (errors='{errors}')."
        }
    except Exception as e:
        return {"ok": False, "error": str(e)}

@tool
def handle_missing_values(
    file_name: str,
    strategy_numeric: str = "median",
    strategy_categorical: str = "most_frequent",
    drop_rows_if_target_missing: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Impute missing values:
    - numeric: median/mean/most_frequent
    - categorical: most_frequent/constant
    Optionally drop rows where target is missing (set drop_rows_if_target_missing to target column name).
    Returns a new cached dataset key.
    """
    try:
        if file_name not in DATAFRAME_CACHE:
            DATAFRAME_CACHE[file_name] = pd.read_csv(os.path.join("./data/", file_name))
        
        df = DATAFRAME_CACHE[file_name]

        before_na = int(df.isna().sum().sum())

        if drop_rows_if_target_missing and drop_rows_if_target_missing in df.columns:
            df = df[df[drop_rows_if_target_missing].notna()]

        num_cols = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])]
        cat_cols = [c for c in df.columns if c not in num_cols]

        # Numeric
        for c in num_cols:
            if df[c].isna().any():
                if strategy_numeric == "median":
                    fill = df[c].median()
                elif strategy_numeric == "mean":
                    fill = df[c].mean()
                elif strategy_numeric == "most_frequent":
                    fill = df[c].mode(dropna=True).iloc[0] if not df[c].mode(dropna=True).empty else 0
                else:
                    raise ValueError("strategy_numeric must be one of: median, mean, most_frequent")
                df[c] = df[c].fillna(fill)

        # Categorical
        for c in cat_cols:
            if df[c].isna().any():
                if strategy_categorical == "most_frequent":
                    fill = df[c].mode(dropna=True).iloc[0] if not df[c].mode(dropna=True).empty else ""
                elif strategy_categorical == "constant":
                    fill = "missing"
                else:
                    raise ValueError("strategy_categorical must be one of: most_frequent, constant")
                df[c] = df[c].fillna(fill)

        after_na = int(df.isna().sum().sum())
        out_key = _save_variant(file_name, df, "imputed")

        return {
            "ok": True,
            "input": file_name,
            "output": out_key,
            "missing_before": before_na,
            "missing_after": after_na,
            "summary": f"Imputed missing values. Total NaNs {before_na} -> {after_na}."
        }
    except Exception as e:
        return {"ok": False, "error": str(e)}
    

@tool
def one_hot_encode_categoricals(
    file_name: str,
    drop_first: bool = False,
    max_unique: int = 50,
) -> Dict[str, Any]:
    """
    One-hot encode categorical columns with <= max_unique unique values.
    Leaves high-cardinality columns untouched to avoid huge expansion.
    Returns a new cached dataset key.
    """
    try:
        if file_name not in DATAFRAME_CACHE:
            DATAFRAME_CACHE[file_name] = pd.read_csv(os.path.join("./data/", file_name))
        
        df = DATAFRAME_CACHE[file_name]

        cat_cols = [c for c in df.columns if df[c].dtype == "object" or pd.api.types.is_categorical_dtype(df[c])]
        to_encode = []
        skipped = []
        for c in cat_cols:
            n = int(df[c].nunique(dropna=True))
            if n <= max_unique:
                to_encode.append(c)
            else:
                skipped.append({"column": c, "unique": n})

        before_cols = df.shape[1]
        if to_encode:
            df = pd.get_dummies(df, columns=to_encode, drop_first=drop_first)
        after_cols = df.shape[1]

        out_key = _save_variant(file_name, df, "ohe")
        return {
            "ok": True,
            "input": file_name,
            "output": out_key,
            "encoded_columns": to_encode,
            "skipped_high_cardinality": skipped,
            "before_num_columns": int(before_cols),
            "after_num_columns": int(after_cols),
            "summary": f"One-hot encoded {len(to_encode)} columns. Cols {before_cols} -> {after_cols}."
        }
    except Exception as e:
        return {"ok": False, "error": str(e)}



@tool
def reduce_feature_correlation(
    file_name: str,
    threshold: float = 0.95,
    method: str = "pearson",
    exclude_columns: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """
    Drop one of each pair of highly correlated numeric features (abs(corr) > threshold).
    Returns a new cached dataset key.

    Note: operates on numeric columns only.
    """
    try:
        if file_name not in DATAFRAME_CACHE:
            DATAFRAME_CACHE[file_name] = pd.read_csv(os.path.join("./data/", file_name))
        
        df = DATAFRAME_CACHE[file_name]

        exclude_columns = exclude_columns or []

        num_cols = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c]) and c not in exclude_columns]
        if len(num_cols) < 2:
            out_key = _save_variant(file_name, df, "corr_reduced")
            return {"ok": True, "input": file_name, "output": out_key, "dropped": [], "summary": "Not enough numeric columns to reduce correlation."}

        corr = df[num_cols].corr(method=method).abs()
        upper = corr.where(np.triu(np.ones(corr.shape), k=1).astype(bool))

        to_drop = [col for col in upper.columns if any(upper[col] > threshold)]
        df2 = df.drop(columns=to_drop)

        out_key = _save_variant(file_name, df2, f"corr{threshold}")
        return {
            "ok": True,
            "input": file_name,
            "output": out_key,
            "threshold": threshold,
            "dropped": to_drop,
            "before_num_columns": int(df.shape[1]),
            "after_num_columns": int(df2.shape[1]),
            "summary": f"Dropped {len(to_drop)} highly correlated features (>|{threshold}|)."
        }
    except Exception as e:
        return {"ok": False, "error": str(e)}


@tool
def remove_low_variance_features(
    file_name: str,
    variance_threshold: float = 0.0,
    exclude_columns: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """
    Remove numeric features with variance <= variance_threshold.
    (Useful after encoding or numeric conversion.)
    Returns a new cached dataset key.
    """
    try:
        if file_name not in DATAFRAME_CACHE:
            DATAFRAME_CACHE[file_name] = pd.read_csv(os.path.join("./data/", file_name))
        
        df = DATAFRAME_CACHE[file_name]

        exclude_columns = exclude_columns or []
        num_cols = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c]) and c not in exclude_columns]

        dropped = []
        for c in num_cols:
            v = float(np.nanvar(df[c].values))
            if v <= variance_threshold:
                dropped.append(c)

        df2 = df.drop(columns=dropped) if dropped else df
        out_key = _save_variant(file_name, df2, f"var{variance_threshold}")

        return {
            "ok": True,
            "input": file_name,
            "output": out_key,
            "variance_threshold": variance_threshold,
            "dropped": dropped,
            "summary": f"Dropped {len(dropped)} low-variance features (<= {variance_threshold})."
        }
    except Exception as e:
        return {"ok": False, "error": str(e)}
    

@tool
def evaluate_classification_dataset(file_name: str, target_column:str) -> Dict[str,float]:
    """
    Train and evaluate a classifier on a dataset using the specified target column.
    - loads from ./data/ consistently
    - drops rows with NaN target
    - handles binary ROC-AUC if possible (when predict_proba exists)
    Args:
        file_name (str): The name or path of the dataset stored in DATAFRAME_CACHE.
        target_column (str): The name of the column to use as the classification target.
    Returns:
        Dict[str, float]: A dictionary with the model's accuracy score, F1 macro/weighted, and optional ROC-AUC.
    """
    # Try to get the DataFrame from cache, or load it if not already cached
    if file_name not in DATAFRAME_CACHE:
        try:
            DATAFRAME_CACHE[file_name] = pd.read_csv(file_name)
        except FileNotFoundError:
            return {"error": f"DataFrame '{file_name}' not found in cache or on disk."}
        except Exception as e:
            return {"error": f"Error loading '{file_name}': {str(e)}"}
        
    try:
        df = _ensure_df(file_name)
        if target_column not in df.columns:
            return {"ok": False, "error": f"Target column '{target_column}' not found in '{file_name}'."}

        X = df.drop(columns=[target_column])
        y = df[target_column]

        # drop rows where target is missing
        mask = y.notna()
        X, y = X.loc[mask], y.loc[mask]

        # basic guard
        if len(y) < 20:
            return {"ok": False, "error": "Not enough rows after dropping missing target values."}

        # NOTE: this expects X is already numeric (use your one_hot_encode tool beforehand)
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y if y.nunique() < len(y) else None
        )

        model = RandomForestClassifier(random_state=42)
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)

        metrics: Dict[str, Any] = {
            "accuracy": float(accuracy_score(y_test, y_pred)),
            "f1_macro": float(f1_score(y_test, y_pred, average="macro")),
            "f1_weighted": float(f1_score(y_test, y_pred, average="weighted")),
        }

        # ROC-AUC only for binary classification and if probabilities are available
        try:
            if y.nunique() == 2 and hasattr(model, "predict_proba"):
                y_proba = model.predict_proba(X_test)[:, 1]
                metrics["roc_auc"] = float(roc_auc_score(y_test, y_proba))
        except Exception:
            pass

        return {
            "ok": True,
            "task": "classification",
            "file_name": file_name,
            "target_column": target_column,
            "rows_used": int(len(y)),
            "metrics": metrics,
        }

    except Exception as e:
        return {"ok": False, "error": str(e)}
    
@tool
def evaluate_regression_dataset(file_name: str, target_column: str) -> Dict[str, float]:
    """
    Train and evaluate a regression model on a dataset using the specified target column.
    - loads from ./data/ consistently
    - coerces target to numeric safely (non-parsable -> NaN)
    - drops rows where target is NaN
    Args:
        file_name (str): The name or path of the dataset stored in DATAFRAME_CACHE.
        target_column (str): The name of the column to use as the regression target.
    Returns:
        Dict[str, float]: A dictionary with R² score, RMSE and MAE.
    """
    # Try to get the DataFrame from cache, or load it if not already cached
    if file_name not in DATAFRAME_CACHE:
        try:
            DATAFRAME_CACHE[file_name] = pd.read_csv(file_name)
        except FileNotFoundError:
            return {"error": f"DataFrame '{file_name}' not found in cache or on disk."}
        except Exception as e:
            return {"error": f"Error loading '{file_name}': {str(e)}"}
    
    try:
        df = _ensure_df(file_name)
        if target_column not in df.columns:
            return {"ok": False, "error": f"Target column '{target_column}' not found in '{file_name}'."}

        X = df.drop(columns=[target_column])
        y = pd.to_numeric(df[target_column], errors="coerce")

        # drop rows where target is missing after coercion
        mask = y.notna()
        X, y = X.loc[mask], y.loc[mask]

        if len(y) < 20:
            return {"ok": False, "error": "Not enough rows after coercing/dropping NaN target values."}

        # NOTE: this expects X is already numeric (use your one_hot_encode tool beforehand)
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

        model = RandomForestRegressor(random_state=42)
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)

        mae = float(mean_absolute_error(y_test, y_pred))
        mse = mean_squared_error(y_test, y_pred)
        rmse = float(np.sqrt(mse))
        r2 = float(r2_score(y_test, y_pred))

        return {
            "ok": True,
            "task": "regression",
            "file_name": file_name,
            "target_column": target_column,
            "rows_used": int(len(y)),
            "model": "random_forest",
            "metrics": {"r2": r2, "rmse": rmse, "mae": mae},
        }

    except Exception as e:
        return {"ok": False, "error": str(e)}



@tool
def evaluate_linear_regression(
    file_name: str,
    target_column: str,
    alpha: float = 1.0
) -> Dict[str, Any]:
    """
    Linear / Ridge regression baseline for comparison.
    """
    try:
        df = _ensure_df(file_name)

        X = df.drop(columns=[target_column])
        y = pd.to_numeric(df[target_column], errors="coerce")

        mask = y.notna()
        X, y = X.loc[mask], y.loc[mask]

        from sklearn.model_selection import train_test_split
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )

        model = Ridge(alpha=alpha) if alpha > 0 else LinearRegression()
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)

        mse = mean_squared_error(y_test, y_pred)
        return {
            "ok": True,
            "model": "ridge" if alpha > 0 else "linear",
            "alpha": alpha,
            "model": "ridge" if alpha > 0 else "linear",
            "metrics": {
                "r2": float(r2_score(y_test, y_pred)),
                "rmse": float(np.sqrt(mse)),
                "mae": float(mean_absolute_error(y_test, y_pred)),
            },
        }

    except Exception as e:
        return {"ok": False, "error": str(e)}


from langchain_core.tools import tool
from typing import Dict, Any, Optional, List
import pandas as pd
import numpy as np
import os

@tool
def standardize_numeric_features(
    file_name: str,
    exclude_columns: Optional[List[str]] = None
) -> Dict[str, Any]:
    """
    Standardize numeric features using z-score normalization:
        (x - mean) / std

    - Only numeric columns are standardized
    - Columns in exclude_columns (e.g. target) are ignored
    - Result is stored as a new cached dataset key

    Returns metadata describing the transformation.
    """
    try:
        # Load dataset if needed
        df = _ensure_df(file_name).copy()
        exclude_columns = exclude_columns or []

        # Select numeric columns excluding specified columns
        num_cols = [
            c for c in df.columns
            if pd.api.types.is_numeric_dtype(df[c]) and c not in exclude_columns
        ]

        if not num_cols:
            return {
                "ok": True,
                "input": file_name,
                "output": file_name,
                "standardized_columns": [],
                "summary": "No numeric columns to standardize."
            }

        stats = {}
        for c in num_cols:
            mean = df[c].mean()
            std = df[c].std()
            if std == 0 or np.isnan(std):
                # avoid division by zero
                continue
            df[c] = (df[c] - mean) / std
            stats[c] = {"mean": float(mean), "std": float(std)}

        # Save new version in cache
        out_key = f"{file_name}__standardized"
        DATAFRAME_CACHE[out_key] = df

        return {
            "ok": True,
            "input": file_name,
            "output": out_key,
            "standardized_columns": list(stats.keys()),
            "stats": stats,
            "summary": f"Standardized {len(stats)} numeric columns (z-score)."
        }

    except Exception as e:
        return {"ok": False, "error": str(e)}


######### UTILITY FUNCTIONS #########
from typing import Dict, Any, Optional, List
import os
import pandas as pd
import numpy as np

# your existing cache
# DATAFRAME_CACHE: Dict[str, pd.DataFrame] = {}

def _ensure_df(file_name: str) -> pd.DataFrame:
    """Load dataframe from cache or ./data/ consistently; fall back to file_name as path."""
    if file_name in DATAFRAME_CACHE:
        return DATAFRAME_CACHE[file_name]

    p1 = os.path.join("./data", file_name)
    if os.path.exists(p1):
        df = pd.read_csv(p1)
        DATAFRAME_CACHE[file_name] = df
        return df

    # fallback: treat as direct path
    if os.path.exists(file_name):
        df = pd.read_csv(file_name)
        DATAFRAME_CACHE[file_name] = df
        return df

    raise FileNotFoundError(f"Dataset '{file_name}' not found in cache, ./data/, or as a path.")
