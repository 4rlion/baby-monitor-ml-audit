import math
from collections import defaultdict, deque
from typing import Any, List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import shap
from lightgbm import LGBMClassifier, early_stopping
from numpy.typing import ArrayLike



from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import (
    GridSearchCV,
    cross_val_score,
    train_test_split,
)
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

from model import WhiteBox
from IPython.display import display


import pandas as pd
import numpy as np
import shap
import matplotlib.pyplot as plt
from PIL import Image
import io

def predict_and_shap_summary(
    fn: pd.DataFrame,
    data: pd.DataFrame,
    pipeline: Pipeline,
    target_col: str = 'risk_level',
    label_map: dict[int, str] = {0: "Healthy", 1: "At Risk"}
) -> None:
    """
    Generates SHAP beeswarm plots for all predicted vs actual combinations that have data,
    saves each as an image in memory, and arranges them in a 2x2 grid.
    """
    # Filter relevant baby_ids
    relevant_data = data[data['baby_id'].isin(fn['baby_id'])].copy()

    # Preprocess features
    preprocessor = pipeline.named_steps['preprocess']
    X_preprocessed = preprocessor.transform(relevant_data)

    # Predict numeric labels
    model = pipeline.named_steps['clf']
    numeric_preds = model.predict(X_preprocessed)

    # Map numeric predictions to string labels
    predicted_labels = np.array([label_map[p] for p in numeric_preds])
    relevant_data['predicted_' + target_col] = predicted_labels

    # Feature names
    feature_names = preprocessor.get_feature_names_out()

    combinations = [("Healthy", "Healthy"), ("Healthy", "At Risk"),
                    ("At Risk", "Healthy"), ("At Risk", "At Risk")]

    # Store images in memory
    imgs = []
    titles = []

    for pred_label, actual_label in combinations:
        mask = (predicted_labels == pred_label) & (relevant_data[target_col] == actual_label)
        X_subset = X_preprocessed[mask, :]

        if X_subset.shape[0] == 0:
            print(f"Skipping: no rows for Predicted={pred_label}, Actual={actual_label}")
            continue

        # SHAP explainer
        explainer = shap.Explainer(model, X_preprocessed, feature_names=feature_names)
        shap_values = explainer(X_subset)

        # Save SHAP beeswarm plot to in-memory buffer
        buf = io.BytesIO()
        plt.figure(figsize=(20, 8))  # wide figure for feature names
        shap.plots.beeswarm(shap_values, max_display=25, show=False)
        plt.title(f"Predicted = {pred_label} | Actual = {actual_label}", fontsize=18)
        plt.savefig(buf, format='png', bbox_inches='tight')
        plt.close()
        buf.seek(0)
        imgs.append(Image.open(buf))
        titles.append(f"{pred_label} | {actual_label}")

    # Determine grid size (2x2)
    grid_rows = 2
    grid_cols = 2
    width, height = imgs[0].size
    combined_img = Image.new('RGB', (width * grid_cols, height * grid_rows), color=(255,255,255))

    for idx, img in enumerate(imgs):
        row = idx // grid_cols
        col = idx % grid_cols
        combined_img.paste(img, (col * width, row * height))

    # Scale down to 50%
    scale_factor = 0.75
    new_width = int(combined_img.width * scale_factor)
    new_height = int(combined_img.height * scale_factor)
    combined_img_resized = combined_img.resize((new_width, new_height), resample=Image.LANCZOS)

    display(combined_img_resized)


def counterfactual_analysis_multiline(
    fn: pd.DataFrame,
    data: pd.DataFrame,
    pipeline: Pipeline,
    target_col: str = 'risk_level',
    label_map: dict[int, str] = {0: "Healthy", 1: "At Risk"},
    features_to_vary: List[str] = ['jaundice_level_mg_dl', 'age_days'],
    n_samples: int = 2,
    step_fraction: float = 0.01,
    max_iterations: int = 1000
) -> None:
    """
    Counterfactual analysis: one plot per feature, multiple babies per line.
    Lines extend in the shortest direction to flip classification at p=0.5.
    Red lines/dots = false negatives (predicted Healthy, actual At Risk)
    Blue lines/dots = true positives (predicted At Risk, actual At Risk)
    """
    preprocessor = pipeline.named_steps['preprocess']
    model = pipeline.named_steps['clf']

    X_preprocessed = preprocessor.transform(data)
    numeric_preds = model.predict(X_preprocessed)
    predicted_labels = np.array([label_map[p] for p in numeric_preds])
    data['predicted_' + target_col] = predicted_labels

    # FN: predicted Healthy, actual At Risk
    fn_mask = (data['baby_id'].isin(fn['baby_id'])) & \
              (data['predicted_' + target_col] == 'Healthy') & \
              (data[target_col] == 'At Risk')
    fn_data = data[fn_mask]

    # TP: predicted At Risk, actual At Risk
    tp_mask = (data['baby_id'].isin(fn['baby_id'])) & \
              (data['predicted_' + target_col] == 'At Risk') & \
              (data[target_col] == 'At Risk')
    tp_data = data[tp_mask]

    if fn_data.shape[0] == 0 and tp_data.shape[0] == 0:
        print("No FN or TP found for counterfactual analysis.")
        return

    fn_sampled = fn_data.sample(n=min(n_samples, fn_data.shape[0]), random_state=42)
    tp_sampled = tp_data.sample(n=min(n_samples, tp_data.shape[0]), random_state=42)

    n_features = len(features_to_vary)
    fig, axes = plt.subplots(1, n_features, figsize=(7*n_features, 5), squeeze=False)

    for f_idx, feat in enumerate(features_to_vary):
        ax = axes[0, f_idx]

        def extend_to_flip(
            row: pd.Series
        ) -> Tuple[List[float], List[float], float, float]:
            row_df = pd.DataFrame([row])
            orig_val = row[feat]
            X_orig = preprocessor.transform(row_df)
            orig_prob = model.predict_proba(X_orig)[:,1][0]

            # Determine step direction: +step if prob<0.5, -step if prob>=0.5
            step_dir = 1 if orig_prob < 0.5 else -1
            step = orig_val * step_fraction * step_dir

            vals = [orig_val]
            probs = [orig_prob]
            current_val = orig_val
            iteration = 0

            while iteration < max_iterations:
                current_val += step
                cf_df = pd.DataFrame([row])
                cf_df[feat] = [current_val]
                X_cf = preprocessor.transform(cf_df)
                pred = model.predict_proba(X_cf)[:,1][0]
                vals.append(current_val)
                probs.append(pred)

                # stop when prediction crosses 0.5
                if (step_dir > 0 and pred >= 0.5) or (step_dir < 0 and pred < 0.5):
                    break

                iteration += 1

            return vals, probs, orig_val, orig_prob

        # Plot FNs (red)
        for _, row in fn_sampled.iterrows():
            vals, probs, orig_val, orig_prob = extend_to_flip(row)
            ax.plot(vals, probs, color='red')
            ax.scatter(orig_val, orig_prob, color='red', zorder=5, s=50, edgecolor='k')

        # Plot TPs (blue)
        for _, row in tp_sampled.iterrows():
            vals, probs, orig_val, orig_prob = extend_to_flip(row)
            ax.plot(vals, probs, color='blue')
            ax.scatter(orig_val, orig_prob, color='blue', zorder=5, s=50, edgecolor='k')

        ax.set_xlabel(f"{feat} value")
        ax.set_ylabel("Predicted probability of At Risk")
        ax.set_title(f"Counterfactuals for {feat}")

    # Legend
    handles = [plt.Line2D([0],[0], color='red', lw=2, label='FN'),
               plt.Line2D([0],[0], color='blue', lw=2, label='TP')]
    axes[0,0].legend(handles=handles, loc='upper left')

    plt.tight_layout()
    plt.show()



def show_missing_values(data: pd.DataFrame) -> None:
    """Plots a bar chart of missing values for each column in a DataFrame.

    This function calculates both the raw count and the percentage of missing
    values per column and visualizes them as a bar chart. Each bar is
    annotated with the exact count of missing values.

    Args:
        data: The input pandas DataFrame to be analyzed for missing values.
    """
    missing_counts = data.isna().sum()
    total_rows = len(data)
    missing_percent = (missing_counts / total_rows) * 100

    x = np.arange(len(missing_counts))

    fig, ax = plt.subplots(figsize=(10, 6))
    bars = ax.bar(x, missing_counts)

    # Ensure ticks and labels align with the bars
    ax.set_xticks(x)
    ax.set_xticklabels(missing_counts.index, rotation=45, ha="right")

    # Add counts and percentages on top of bars
    for bar, count in zip(bars, missing_counts):
        ax.annotate(
            f"{int(count)}",
            xy=(bar.get_x() + bar.get_width() / 2, bar.get_height()),
            xytext=(0, 3),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=10,
        )

    ax.set_title("Missing Values per Column")
    ax.set_xlabel("Columns")
    ax.set_ylabel("Number of Missing Values")
    plt.tight_layout()
    plt.show()


def plot_outliers_by_feature_grid(data: pd.DataFrame) -> None:
    """Plots a grid of bar charts showing outliers for predefined features.

    This function identifies outliers based on predefined normal ranges for
    various clinical features. A 25% slack is added to these ranges. For
    features measured only at birth, only the first record per baby is
    considered. The results are displayed in a grid of bar plots, with each
    plot showing the outlier values for a single feature.

    Args:
        data: A pandas DataFrame containing baby records with features such
              as weight, height, heart rate, etc.
    """
    # Define normal ranges (min, max)
    normal_ranges = {
        "gestational_age_weeks": (37, 42),
        "birth_weight_kg": (2.5, 4.5),
        "birth_length_cm": (48, 52),
        "birth_head_circumference_cm": (33, 35),
        "temperature_c": (36.5, 37.5),
        "heart_rate_bpm": (120, 160),
        "respiratory_rate_bpm": (30, 60),
        "oxygen_saturation": (95, 100),
        "feeding_frequency_per_day": (8, 12),
        "urine_output_count": (6, 1000),
        "stool_count": (0, 5),
        "jaundice_level_mg_dl": (0, 5),
        "apgar_score": (7, 10),
    }

    # Features that are only measured at birth
    birth_only_features = {
        "gestational_age_weeks",
        "birth_weight_kg",
        "birth_length_cm",
        "birth_head_circumference_cm",
        "apgar_score",
    }

    # Collect outliers with 25% slack
    records = []
    for col, (low, high) in normal_ranges.items():
        if col not in data.columns:
            continue

        # Apply 25% slack
        slack = 0.25
        low_slack = low * (1 - slack)
        high_slack = high * (1 + slack)

        mask = (data[col] < low_slack) | (data[col] > high_slack)
        outliers = data.loc[mask, ["baby_id", "date", col]]

        if col in birth_only_features:
            outliers = outliers.sort_values("date").groupby("baby_id").head(1)

        for _, row in outliers.iterrows():
            records.append(
                {
                    "baby_id": row["baby_id"],
                    "date": row["date"],
                    "outlying_feature": col,
                    "value": row[col],
                }
            )

    # Create results DataFrame
    outlier_df = pd.DataFrame(
        records, columns=["baby_id", "date", "outlying_feature", "value"]
    )

    features = outlier_df["outlying_feature"].unique()
    n_features = len(features)

    # Grid size (square-ish)
    ncols = 3
    nrows = math.ceil(n_features / ncols)

    fig, axes = plt.subplots(nrows=nrows, ncols=ncols, figsize=(5 * ncols, 4 * nrows))
    axes = axes.flatten()

    for ax, feature in zip(axes, features):
        subset = outlier_df[outlier_df["outlying_feature"] == feature]

        ax.bar(range(len(subset)), subset["value"])
        ax.set_title(feature.replace("_", " ").title())
        ax.set_xlabel("Outlier Index")
        ax.set_ylabel("Value")

        # Annotate number of outliers
        ax.text(
            0.5,
            0.9,
            f"n={len(subset)}",
            transform=ax.transAxes,
            ha="center",
            va="center",
            fontsize=10,
            color="red",
            fontweight="bold",
        )

    # Remove unused subplots
    for ax in axes[len(features) :]:
        ax.axis("off")

    plt.tight_layout()
    plt.show()


def plot_histograms_with_kde(df: pd.DataFrame) -> None:
    """Plots histograms with Kernel Density Estimates (KDE) for numerical features.

    This function selects all numerical columns from the input DataFrame and
    generates a grid of histograms. Each histogram is overlaid with a KDE plot
    to visualize the distribution of the data.

    Args:
        df: The input pandas DataFrame.
    """
    numeric_cols = df.select_dtypes(include="number").columns
    n_features = len(numeric_cols)

    # Grid size
    ncols = 3
    nrows = math.ceil(n_features / ncols)

    fig, axes = plt.subplots(nrows=nrows, ncols=ncols, figsize=(5 * ncols, 4 * nrows))
    axes = axes.flatten()

    for ax, col in zip(axes, numeric_cols):
        sns.histplot(df[col].dropna(), kde=True, ax=ax, bins=30, color="skyblue")
        ax.set_title(col.replace("_", " ").title())
        ax.set_xlabel("")
        ax.set_ylabel("")

    # Remove unused subplots
    for ax in axes[n_features:]:
        ax.axis("off")

    plt.tight_layout()
    plt.show()


def compute_metrics(y_true: ArrayLike, y_pred: ArrayLike) -> Tuple[float, float]:
    """Computes evaluation metrics based on a confusion matrix.

    Calculates the False Negative Rate (FNR) and the Positive Rate (PR) from
    the true and predicted binary labels.

    Args:
        y_true: Array-like object of true binary labels (0 or 1).
        y_pred: Array-like object of predicted binary labels (0 or 1).

    Returns:
        A tuple containing the False Negative Rate (FNR) and the Positive
        Rate (PR).
    """
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    TN, FP, FN, TP = cm[0, 0], cm[0, 1], cm[1, 0], cm[1, 1]
    fnr = FN / (FN + TP) if (FN + TP) > 0 else 0
    pr = (TP + FP) / cm.sum() if cm.sum() > 0 else 0
    return fnr, pr


def calc_metrics(y_true: ArrayLike, y_pred: ArrayLike) -> Tuple[float, float]:
    """Helper function to compute FNR and Positive Rate from a confusion matrix.

    This function calculates the False Negative Rate (FN / (FN + TP)) and the
    Positive Rate ((TP + FP) / total) from true and predicted labels.

    Args:
        y_true: Array-like of true binary labels.
        y_pred: Array-like of predicted binary labels.

    Returns:
        A tuple containing the calculated FNR and Positive Rate.
    """
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    TN, FP, FN, TP = cm[0, 0], cm[0, 1], cm[1, 0], cm[1, 1]
    fnr = FN / (FN + TP) if (FN + TP) > 0 else 0
    pr = (TP + FP) / cm.sum() if cm.sum() > 0 else 0
    return fnr, pr



def plot_confusion_matrices(
    model1_pipeline: Pipeline,
    X_test1: pd.DataFrame,
    y_test1: ArrayLike,
    model2_lgbm: Any,
    X_test2: pd.DataFrame,
    y_test2: ArrayLike,
) -> None:
    """Plots and prints confusion matrices for two models side by side.

    Generates predictions for a pipeline model and a LightGBM model, computes
    their respective confusion matrices, and displays them as heatmaps in a
    single plot for easy comparison.

    Args:
        model1_pipeline: A trained scikit-learn pipeline object with
                         'preprocess' and 'clf' steps.
        X_test1: Test feature data for the pipeline model.
        y_test1: True labels for the pipeline model's test data.
        model2_lgbm: A trained LightGBM classifier or a compatible model object.
        X_test2: Test feature data for the LGBM model.
        y_test2: True labels for the LGBM model's test data.
    """
    # --- Predictions ---
    # Model 1 (Pipeline) prediction
    y_pred1 = model1_pipeline.named_steps["clf"].predict(
        model1_pipeline.named_steps["preprocess"].transform(X_test1)
    )
    # Model 2 (LGBM) prediction
    y_pred2 = model2_lgbm.predict(X_test2)

    # --- Confusion matrices ---
    cm1 = confusion_matrix(y_test1, y_pred1, labels=[0, 1])
    cm2 = confusion_matrix(y_test2, y_pred2, labels=[0, 1])

    # --- Print confusion matrices ---
    print("Model 1 (Pipeline) Confusion Matrix:")
    print(cm1)
    print("\nModel 2 (LGBM) Confusion Matrix:")
    print(cm2)

    # --- Plot ---
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    # Plot for Model 1 (Pipeline) on the left - now Oranges
    disp1 = ConfusionMatrixDisplay(cm1, display_labels=["Healthy", "At Risk"])
    disp1.plot(ax=axes[0], cmap=plt.cm.Oranges, colorbar=False)
    axes[0].set_title("Model 1 (Pipeline)")

    # Plot for Model 2 (LGBM) on the right - now Blues
    disp2 = ConfusionMatrixDisplay(cm2, display_labels=["Healthy", "At Risk"])
    disp2.plot(ax=axes[1], cmap=plt.cm.Blues, colorbar=False)
    axes[1].set_title("Model 2 (LGBM)")

    plt.tight_layout()
    plt.show()


def shap_false_negatives(
    model1: Any,
    X_test1: pd.DataFrame,
    y_test1_encoded: np.ndarray,
    pipeline: Pipeline,
    X_test2_features: pd.DataFrame,
    X_test2_ids: pd.Series,
    fn: pd.DataFrame,
) -> Tuple[Optional[np.ndarray], Optional[Any]]:
    """Generates and plots SHAP summary plots for false negatives from two models.

    This function identifies false negative predictions for both Model 1 (e.g.,
    WhiteBox) and Model 2 (pipeline). It then computes SHAP values for these
    specific instances and visualizes the feature importances driving these
    misclassifications using SHAP summary plots.

    Args:
        model1: A trained classifier (e.g., WhiteBox, LGBMClassifier).
        X_test1: Test features for Model 1.
        y_test1_encoded: True labels for Model 1's test set.
        pipeline: A trained scikit-learn pipeline (Model 2).
        X_test2_features: Test features for Model 2 (without baby_id).
        X_test2_ids: Series of baby_ids corresponding to X_test2_features.
        fn: A DataFrame containing the original known false negative rows.

    Returns:
        A tuple containing:
        - SHAP values for the positive class of Model 1's false negatives,
          or None if no false negatives were found.
        - A SHAP Explanation object for Model 2's false negatives, or None.
    """

    def get_feature_names_from_column_transformer(
        ct: ColumnTransformer, input_features: List[str]
    ) -> List[str]:
        """Extracts feature names from a scikit-learn ColumnTransformer."""
        feature_names = []
        used_inputs = []

        for name, transformer, columns in ct.transformers_:
            cols = list(columns) if columns is not None else []
            if transformer == "drop" or transformer is None:
                continue
            if transformer == "passthrough":
                feature_names.extend(cols)
                used_inputs.extend(cols)
                continue

            try:
                if hasattr(transformer, "get_feature_names_out"):
                    try:
                        names = list(transformer.get_feature_names_out(cols))
                    except Exception:
                        names = list(transformer.get_feature_names_out())
                else:
                    names = cols
            except Exception:
                names = cols

            feature_names.extend(names)
            used_inputs.extend(cols)

        if hasattr(ct, "remainder") and ct.remainder == "passthrough":
            remaining = [c for c in input_features if c not in used_inputs]
            feature_names.extend(remaining)

        return feature_names

    # --- Model 1 SHAP (false negatives in test set) ---
    y_pred1 = model1.predict(X_test1)
    fn_mask1 = (np.array(y_test1_encoded) == 1) & (np.array(y_pred1) == 0)
    X_fn1 = X_test1.loc[fn_mask1]

    shap_values1_class1: Optional[np.ndarray] = None
    if X_fn1.shape[0] > 0:
        base_model = getattr(model1, "model", model1)
        explainer1 = shap.TreeExplainer(base_model)
        shap_values1 = explainer1.shap_values(X_fn1)

        if isinstance(shap_values1, list) and len(shap_values1) >= 2:
            shap_values1_class1 = shap_values1[1]
        else:
            shap_values1_class1 = shap_values1

        shap_vals_arr = np.array(shap_values1_class1)
        if shap_vals_arr.ndim == 1:
            shap_vals_arr = shap_vals_arr.reshape(1, -1)

        print(f"Model 1: {X_fn1.shape[0]} false negative rows (current test set).")
        shap.summary_plot(
            shap_vals_arr, X_fn1, plot_type="dot", max_display=15, show=True
        )
    else:
        print("Model 1: No false negatives found in current test set.")

    # --- Model 2 SHAP (exact rows from fn) ---
    shap_values2: Optional[Any] = None
    try:
        fn_idx_intersection = X_test2_features.index.intersection(fn.index)
        if len(fn_idx_intersection) > 0:
            X_fn2 = X_test2_features.loc[fn_idx_intersection]
        else:
            X_fn2_indices = []
            fn_baby_ids = list(fn["baby_id"])
            idx_map = defaultdict(deque)
            for idx, bid in X_test2_ids.items():
                idx_map[bid].append(idx)
            for bid in fn_baby_ids:
                if idx_map.get(bid) and len(idx_map[bid]) > 0:
                    X_fn2_indices.append(idx_map[bid].popleft())
            X_fn2 = X_test2_features.loc[X_fn2_indices]
    except Exception:
        mask2 = X_test2_ids.isin(fn["baby_id"])
        X_fn2 = X_test2_features.loc[mask2]

    if X_fn2.shape[0] > 0:
        preprocess = pipeline.named_steps.get("preprocess")
        clf = pipeline.named_steps.get("clf", pipeline)

        if preprocess is None:
            X_fn2_transformed = X_fn2.values
            feature_names = list(X_fn2.columns)
        else:
            X_fn2_transformed = preprocess.transform(X_fn2)
            try:
                feature_names = get_feature_names_from_column_transformer(
                    preprocess, list(X_fn2.columns)
                )
                if len(feature_names) != X_fn2_transformed.shape[1]:
                    feature_names = [
                        f"f{i}" for i in range(X_fn2_transformed.shape[1])
                    ]
            except Exception:
                feature_names = [f"f{i}" for i in range(X_fn2_transformed.shape[1])]

        explainer2 = shap.Explainer(clf, X_fn2_transformed)
        shap_values2 = explainer2(X_fn2_transformed)

        print(f"Model 2: {X_fn2.shape[0]} rows selected from fn for SHAP.")
        shap_data = shap_values2.values if hasattr(shap_values2, "values") else shap_values2
        shap.summary_plot(
            shap_data,
            X_fn2_transformed,
            feature_names=feature_names,
            plot_type="dot",
            max_display=15,
            show=True,
        )
    else:
        print("Model 2: No rows from fn were found in the test features.")

    return shap_values1_class1, shap_values2
