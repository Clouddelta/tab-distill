import openml
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import OrdinalEncoder, LabelEncoder
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score, accuracy_score
import numpy as np
import pandas as pd
import json
import os
import random
from pathlib import Path
from collections import Counter
from functools import lru_cache

import sys

from tabpfn import TabPFNClassifier, TabPFNRegressor
from tabpfn.constants import ModelVersion
import torch

BASE_DIR = Path(__file__).resolve().parent
REPO_ROOT = BASE_DIR.parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import src.spectralexplain as spex


TABPFN_VERSION_CHOICES = ("v2", "v2.5", "v2.6", "v3")
TABPFN_MODEL_VERSIONS = {
    "v2": ModelVersion.V2,
    "v2.5": ModelVersion.V2_5,
    "v2.6": ModelVersion.V2_6,
    "v3": ModelVersion.V3,
}
INTERACTION_INDEX_CHOICES = (
    "fbii",
    "fsii",
    "stii",
    "bii",
    "sii",
    "fourier",
    "mobius",
)
MAX_SAMPLES_PER_CALL = 1000


def normalize_index_types(index_types):
    """Validate interaction index names while preserving the requested order."""
    if index_types is None:
        return list(INTERACTION_INDEX_CHOICES)
    if isinstance(index_types, str):
        index_types = [index_types]
    else:
        index_types = list(index_types)

    if not index_types:
        raise ValueError("At least one interaction index must be selected")

    invalid = [
        index_type
        for index_type in index_types
        if index_type not in INTERACTION_INDEX_CHOICES
    ]
    if invalid:
        choices = ", ".join(INTERACTION_INDEX_CHOICES)
        raise ValueError(
            f"Unsupported interaction index value(s): {invalid}. Choose from: {choices}"
        )

    duplicates = [
        index_type
        for position, index_type in enumerate(index_types)
        if index_type in index_types[:position]
    ]
    if duplicates:
        raise ValueError(f"Duplicate interaction index value(s): {duplicates}")

    return index_types


def _interaction_records(interaction_mapping, value_field):
    """Convert tuple-keyed interaction values to portable JSON records."""
    return [
        {
            "features": [int(feature) for feature in interaction],
            value_field: value,
        }
        for interaction, value in interaction_mapping.items()
    ]


def _write_json(path, data):
    """Write human-readable, standards-compliant UTF-8 JSON."""
    with path.open("w", encoding="utf-8") as file:
        json.dump(data, file, ensure_ascii=False, indent=2, allow_nan=False)
        file.write("\n")


def _validate_positive_integer(value, name):
    """Return an integer configuration value after strict validation."""
    if not isinstance(value, int) or isinstance(value, bool):
        raise TypeError(f"{name} must be an integer")
    if value <= 0:
        raise ValueError(f"{name} must be greater than zero")
    return value


def _categorical_feature_indices(X, categorical_indicator):
    """Combine OpenML metadata with a dtype fallback for categorical columns."""
    metadata_flags = np.zeros(X.shape[1], dtype=bool)
    if categorical_indicator is not None:
        try:
            indicator = np.asarray(categorical_indicator, dtype=bool).reshape(-1)
        except (TypeError, ValueError):
            indicator = np.array([], dtype=bool)
        if len(indicator) == X.shape[1]:
            metadata_flags = indicator
        else:
            print(
                "Warning: OpenML categorical_indicator has an unexpected length; "
                "using dtype-based detection for those columns"
            )

    dtype_flags = np.array(
        [
            pd.api.types.is_object_dtype(dtype)
            or pd.api.types.is_string_dtype(dtype)
            or pd.api.types.is_bool_dtype(dtype)
            or isinstance(dtype, pd.CategoricalDtype)
            for dtype in X.dtypes
        ],
        dtype=bool,
    )
    return np.flatnonzero(metadata_flags | dtype_flags).astype(int).tolist()


def _masking_baseline(X_train, categorical_feature_indices):
    """Use training means for numeric features and training modes for categoricals."""
    categorical_indices = set(categorical_feature_indices)
    baseline = np.empty(X_train.shape[1], dtype=np.float64)
    for feature_idx in range(X_train.shape[1]):
        values = np.asarray(X_train[:, feature_idx], dtype=np.float64)
        finite_values = values[np.isfinite(values)]
        if finite_values.size == 0:
            baseline[feature_idx] = 0.0
        elif feature_idx in categorical_indices:
            modes = pd.Series(finite_values).mode(dropna=True)
            baseline[feature_idx] = float(modes.iloc[0])
        else:
            baseline[feature_idx] = float(np.mean(finite_values))
    return baseline


@lru_cache(maxsize=None)
def _minimum_spex_sample_budget(num_features, recovery_max_order=5):
    """Ask the bundled SPEX sampler for its hard minimum budget."""
    _, budget_thresholds = spex.sampling_strategy(
        lambda masks: [0] * len(masks),
        3,
        12,
        num_features,
        sample_save_dir=None,
        t=recovery_max_order,
    )
    return int(budget_thresholds[3])


def _sample_seed(base_seed, task_id, absolute_sample_index):
    """Derive a stable per-sample seed independent of chunk boundaries."""
    seed_sequence = np.random.SeedSequence(
        [int(base_seed), int(task_id), int(absolute_sample_index)]
    )
    return int(seed_sequence.generate_state(1, dtype=np.uint32)[0])


def process_task(
    task_id,
    num_samples=2,
    index_types=None,
    output_dir=str(BASE_DIR / 'interaction_1_14_2026_500'),
    tabpfn_version="v3",
    ignore_pretraining_limits=False,
    sample_start=0,
    include_sample_range_in_filename=False,
    write_output_files=True,
    sample_budget=1000,
    top_k=10,
    min_interaction_order=2,
    max_interaction_order=4,
    random_seed=0,
):
    """
    Process a single task and save interaction results
    
    Args:
        task_id: OpenML task ID
        num_samples: Number of training samples to process (default: 2)
        index_types: List of interaction index types to compute
        output_dir: Output directory for saved files (default: 'interaction_result')
        tabpfn_version: TabPFN model generation to use (v2, v2.5, v2.6, or v3)
        ignore_pretraining_limits: Allow datasets beyond the model's official limits
        sample_start: Zero-based training-row index at which interaction search starts
        include_sample_range_in_filename: Add the processed sample range to JSON names
        write_output_files: Write the normal detail and summary JSON files
        sample_budget: Requested SPEX sampling budget; raised to its hard minimum if needed
        top_k: Number of strongest interactions to retain per sample
        min_interaction_order: Smallest retained interaction order
        max_interaction_order: Largest retained interaction order
        random_seed: Base seed for TabPFN and deterministic per-sample SPEX seeds
    
    Returns:
        tuple: (result_data, summary_data) dictionaries
    """
    index_types = normalize_index_types(index_types)
    sample_budget = _validate_positive_integer(sample_budget, "sample_budget")
    top_k = _validate_positive_integer(top_k, "top_k")
    min_interaction_order = _validate_positive_integer(
        min_interaction_order, "min_interaction_order"
    )
    max_interaction_order = _validate_positive_integer(
        max_interaction_order, "max_interaction_order"
    )
    if min_interaction_order > max_interaction_order:
        raise ValueError(
            "min_interaction_order must be less than or equal to "
            "max_interaction_order"
        )
    if not isinstance(random_seed, int) or isinstance(random_seed, bool):
        raise TypeError("random_seed must be an integer")
    if random_seed < 0:
        raise ValueError("random_seed must be non-negative")
    if not isinstance(sample_start, int) or isinstance(sample_start, bool):
        raise TypeError("sample_start must be an integer")
    if sample_start < 0:
        raise ValueError("sample_start must be non-negative")
    if (
        sample_start > 0
        and write_output_files
        and not include_sample_range_in_filename
    ):
        raise ValueError(
            "include_sample_range_in_filename must be enabled when writing "
            "a chunk with sample_start > 0"
        )
    if tabpfn_version not in TABPFN_MODEL_VERSIONS:
        choices = ", ".join(TABPFN_VERSION_CHOICES)
        raise ValueError(
            f"Unsupported TabPFN version {tabpfn_version!r}. Choose one of: {choices}"
        )
    model_version = TABPFN_MODEL_VERSIONS[tabpfn_version]

    # Keep outputs from different TabPFN generations isolated from one another.
    output_path = Path(output_dir).expanduser()
    if not output_path.is_absolute():
        output_path = (REPO_ROOT / output_path).resolve()
    output_path = output_path / f"tabpfn_{tabpfn_version.replace('.', '_')}"
    output_path.mkdir(parents=True, exist_ok=True)
    
    # Load task and data
    task = openml.tasks.get_task(task_id)
    dataset = task.get_dataset()
    print(f"Task ID: {task_id}")
    print(f"Dataset ID: {dataset.id}, Dataset Name: {dataset.name}")

    # Determine task type (classification or regression)
    # OpenML task_type_id: 1 = Supervised Classification, 2 = Supervised Regression
    task_type_id = getattr(task, 'task_type_id', None)
    if task_type_id == 1:
        task_type = "classification"
    elif task_type_id == 2:
        task_type = "regression"
    else:
        # Fallback: try to infer from evaluation measure
        eval_measure = getattr(task, 'evaluation_measure', None)
        if eval_measure is not None:
            eval_measure = str(eval_measure).lower()
            if 'auc' in eval_measure or 'accuracy' in eval_measure or 'log_loss' in eval_measure:
                task_type = "classification"
            elif 'rmse' in eval_measure or 'mse' in eval_measure or 'r2' in eval_measure or 'mae' in eval_measure:
                task_type = "regression"
            else:
                task_type = None  # Will be determined from y data
        else:
            task_type = None  # Will be determined from y data

    print(f"Task type (from OpenML): {task_type} (task_type_id: {task_type_id})")

    # Get target column name
    target_name = getattr(task, 'target_name', None) or dataset.default_target_attribute

    # Get data
    X, y, categorical_indicator, attribute_names = dataset.get_data(
        target=target_name, 
        dataset_format="dataframe"
    )

    # Ensure X is a DataFrame
    if not isinstance(X, pd.DataFrame):
        X = pd.DataFrame(X)
    if not isinstance(y, pd.Series):
        y = pd.Series(y)

    # Determine final task type based on y data if not determined from OpenML
    if task_type is None:
        # Check if y contains strings or if unique values suggest classification
        y_series = pd.Series(y) if not isinstance(y, pd.Series) else y
        y_unique = y_series.nunique()
        y_total = len(y_series)
        # If unique values are few relative to total (e.g., < 10% of total or < 20 unique values)
        # and y contains non-numeric data, likely classification
        y_dtype_str = str(y_series.dtype)
        if y_dtype_str == 'object' or 'string' in y_dtype_str.lower() or (y_unique < 20 and y_unique / y_total < 0.1):
            task_type = "classification"
        else:
            task_type = "regression"
        print(f"Task type (inferred from data): {task_type} (unique values: {y_unique}/{y_total})")

    # Get train/test split
    train_indices, test_indices = task.get_train_test_split_indices(fold=0, repeat=0)

    # Detect categoricals from OpenML's schema, with dtype-based detection as a
    # fallback. Fit the encoder on the training split only to avoid leakage.
    categorical_feature_indices = _categorical_feature_indices(
        X, categorical_indicator
    )
    X_train_frame = X.iloc[train_indices].copy()
    X_test_frame = X.iloc[test_indices].copy()
    if categorical_feature_indices:
        encoder = OrdinalEncoder(
            handle_unknown="use_encoded_value",
            unknown_value=-1,
        )
        training_categories = X_train_frame.iloc[
            :, categorical_feature_indices
        ].astype(object)
        test_categories = X_test_frame.iloc[
            :, categorical_feature_indices
        ].astype(object)
        training_categories = training_categories.where(
            pd.notna(training_categories), np.nan
        )
        test_categories = test_categories.where(
            pd.notna(test_categories), np.nan
        )
        encoded_train = encoder.fit_transform(training_categories)
        encoded_test = encoder.transform(test_categories)
        for encoded_position, feature_idx in enumerate(
            categorical_feature_indices
        ):
            X_train_frame.isetitem(feature_idx, encoded_train[:, encoded_position])
            X_test_frame.isetitem(feature_idx, encoded_test[:, encoded_position])
        print(
            f"\nEncoded {len(categorical_feature_indices)} categorical features "
            "using the training split only"
        )

    # Coerce every feature to a numeric matrix after categorical encoding.
    for feature_idx in range(X.shape[1]):
        X_train_frame.isetitem(
            feature_idx,
            pd.to_numeric(X_train_frame.iloc[:, feature_idx], errors="coerce"),
        )
        X_test_frame.isetitem(
            feature_idx,
            pd.to_numeric(X_test_frame.iloc[:, feature_idx], errors="coerce"),
        )
    X_train = X_train_frame.to_numpy(dtype=np.float64)
    X_test = X_test_frame.to_numpy(dtype=np.float64)

    # Convert y based on task type (don't convert to float64 yet for classification)
    y_train_raw = y.iloc[train_indices]
    y_test_raw = y.iloc[test_indices]

    # Ensure y_train and y_test are properly formatted based on task type
    if task_type == "classification":
        # For classification, encode labels to integers
        y_train_series = pd.Series(y_train_raw) if not isinstance(y_train_raw, pd.Series) else y_train_raw
        y_test_series = pd.Series(y_test_raw) if not isinstance(y_test_raw, pd.Series) else y_test_raw
        
        # Check if we need to encode (if contains non-numeric values)
        # Try to convert to numeric first to check if all values are numeric
        try:
            # Try numeric conversion - if successful and no NaN, use numeric labels
            y_train_test_series = pd.to_numeric(y_train_series, errors='coerce')
            # Check if conversion produced any NaN values (indicates non-numeric input)
            has_nan = pd.isna(y_train_test_series).any() if isinstance(y_train_test_series, pd.Series) else False
            
            if has_nan:
                # Contains non-numeric values, use LabelEncoder
                raise ValueError("Contains non-numeric values")
            
            # All numeric, proceed with numeric conversion
            y_train = np.asarray(pd.to_numeric(y_train_series, errors='coerce'), dtype=np.int64)
            y_test = np.asarray(pd.to_numeric(y_test_series, errors='coerce'), dtype=np.int64)
            # Ensure labels start from 0
            unique_labels = np.unique(y_train)
            if len(unique_labels) > 0 and unique_labels.min() != 0:
                label_map = {old_label: new_label for new_label, old_label in enumerate(unique_labels)}
                y_train = np.array([label_map.get(label, -1) for label in y_train], dtype=np.int64)
                y_test = np.array([label_map.get(label, -1) for label in y_test], dtype=np.int64)
                print(f"\nMapped labels to start from 0. Original labels: {unique_labels}")
        except (ValueError, TypeError, AttributeError):
            # Contains non-numeric values (strings, etc.), use LabelEncoder
            label_encoder = LabelEncoder()
            # Convert to string array first to handle categorical types
            y_train_str = y_train_series.astype(str).values
            y_test_str = y_test_series.astype(str).values
            y_train = label_encoder.fit_transform(y_train_str)
            y_test = label_encoder.transform(y_test_str)
            print(f"\nEncoded labels using LabelEncoder. Classes: {label_encoder.classes_}")
    else:
        # For regression, ensure numeric float64
        y_train_series = pd.Series(y_train_raw) if not isinstance(y_train_raw, pd.Series) else y_train_raw
        y_test_series = pd.Series(y_test_raw) if not isinstance(y_test_raw, pd.Series) else y_test_raw
        
        y_train_dtype_str = str(y_train_series.dtype)
        if 'object' in y_train_dtype_str or 'string' in y_train_dtype_str.lower():
            # Try to convert to numeric
            y_train = np.asarray(pd.to_numeric(y_train_series, errors='coerce'), dtype=np.float64)
            y_test = np.asarray(pd.to_numeric(y_test_series, errors='coerce'), dtype=np.float64)
            print("\nConverted labels to numeric for regression")
        else:
            # Already numeric, just convert to float64 and ensure 1D
            y_train = np.asarray(y_train_series.values, dtype=np.float64).ravel()
            y_test = np.asarray(y_test_series.values, dtype=np.float64).ravel()

    # Ensure y is a 1D array
    y_train = y_train.flatten() if y_train.ndim > 1 else y_train
    y_test = y_test.flatten() if y_test.ndim > 1 else y_test

    print(f"\nTraining set shape: {X_train.shape}, dtype: {X_train.dtype}")
    print(f"Test set shape: {X_test.shape}, dtype: {X_test.dtype}")
    print(f"Number of features: {X_train.shape[1]}")
    print(f"\ny_train dtype: {y_train.dtype}, shape: {y_train.shape}, unique values: {np.unique(y_train)[:10]}")
    print(f"y_test dtype: {y_test.dtype}, shape: {y_test.shape}, unique values: {np.unique(y_test)[:10]}")

    sample_budget_requested = sample_budget
    spex_minimum_sample_budget = _minimum_spex_sample_budget(X_train.shape[1])
    sample_budget_effective = max(
        sample_budget_requested, spex_minimum_sample_budget
    )
    if sample_budget_effective > sample_budget_requested:
        print(
            f"\nRaised SPEX sample budget from {sample_budget_requested} to "
            f"the required minimum {sample_budget_effective} for "
            f"{X_train.shape[1]} features"
        )

    ######################################################## TABPFN ########################################################

    # Check if GPU is available
    print("\n=== GPU Detection ===")
    print(f"CUDA available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"GPU device: {torch.cuda.get_device_name(0)}")
        print(f"Number of GPUs: {torch.cuda.device_count()}")
        print(f"Current GPU: {torch.cuda.current_device()}")
        device_to_use = "cuda"
    else:
        print("Warning: CUDA is not available, will use CPU")
        print("If you have a GPU, please check if PyTorch is correctly installed with CUDA version")
        device_to_use = "auto"
        # If must run on CPU, set environment variable to allow large datasets
        os.environ["TABPFN_ALLOW_CPU_LARGE_DATASET"] = "1"

    # Train model using training set - select appropriate model based on task type
    print(f"\n=== Training TabPFN {tabpfn_version} Model ({task_type}) ===")
    print(f"Using device: {device_to_use}")
    print(f"Training set size: {X_train.shape[0]} samples")

    # Explicitly select the model generation instead of relying on TabPFN's default.
    if task_type == "classification":
        estimator_class = TabPFNClassifier
        n_classes = len(np.unique(y_train))
        print(f"Number of classes: {n_classes}")
        classification_output = (
            "positive_class_clipped_logit"
            if n_classes == 2
            else "max_class_probability"
        )
    else:
        estimator_class = TabPFNRegressor
        classification_output = "regression_prediction"

    model = estimator_class.create_default_for_version(
        model_version,
        device=device_to_use,
        ignore_pretraining_limits=ignore_pretraining_limits,
        categorical_features_indices=categorical_feature_indices,
        random_state=random_seed,
    )
    
    model.fit(X_train, y_train)
    print(f"TabPFN {task_type} model training completed!")

    # Evaluate model performance
    print(f"\n=== Model Evaluation ===")
    if task_type == "classification":
        y_train_pred = model.predict(X_train[:100])  # Sample for speed
        y_test_pred = model.predict(X_test[:100])
        train_acc = accuracy_score(y_train[:100], y_train_pred)
        test_acc = accuracy_score(y_test[:100], y_test_pred)
        print(f"Training Accuracy (100 samples): {train_acc:.4f}")
        print(f"Test Accuracy (100 samples): {test_acc:.4f}")
    else:
        y_train_pred = model.predict(X_train[:100])  # Sample for speed
        y_test_pred = model.predict(X_test[:100])
        train_mse = mean_squared_error(y_train[:100], y_train_pred)
        test_mse = mean_squared_error(y_test[:100], y_test_pred)
        train_r2 = r2_score(y_train[:100], y_train_pred)
        test_r2 = r2_score(y_test[:100], y_test_pred)
        print(f"Training MSE (100 samples): {train_mse:.4f}, R²: {train_r2:.4f}")
        print(f"Test MSE (100 samples): {test_mse:.4f}, R²: {test_r2:.4f}")

    ######################################################## SPEX ########################################################

    print("\nLoaded:", spex.__file__)

    train_set = X_train.copy().astype(np.float64)
    train_labels = y_train.copy().astype(np.float64)
    print(f"\nTotal training set size: {X_train.shape}")
    if sample_start >= len(train_set):
        raise ValueError(
            f"sample_start={sample_start} is outside the training set "
            f"with {len(train_set)} rows"
        )
    remaining_samples = len(train_set) - sample_start
    num_samples_to_use = (
        remaining_samples
        if (num_samples is None or num_samples <= 0)
        else min(num_samples, remaining_samples)
    )
    num_samples_to_process = min(num_samples_to_use, MAX_SAMPLES_PER_CALL)
    sample_stop = sample_start + num_samples_to_process
    print(
        f"Will process {num_samples_to_process} samples "
        f"(zero-based slice [{sample_start}:{sample_stop}])"
    )

    masking_baseline = _masking_baseline(
        X_train, categorical_feature_indices
    )

    print(f"\n=== TabPFN Feature Interaction Analysis (Processing {num_samples_to_process} Samples) ===")
    print(f"Index types: {index_types}")

    all_interactions = {index_type: [] for index_type in index_types}
    processed_sample_indices = {index_type: [] for index_type in index_types}
    print(f"Task type: {task_type}")
    sample_slice = train_set[sample_start:sample_stop]

    for idx, train_point in enumerate(sample_slice):
        absolute_idx = sample_start + idx
        sample_random_seed = _sample_seed(random_seed, task_id, absolute_idx)
        np.random.seed(sample_random_seed)
        random.seed(sample_random_seed)
        torch.manual_seed(sample_random_seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(sample_random_seed)
        print(
            f"\nProcessing training sample {absolute_idx} "
            f"({idx + 1}/{len(sample_slice)} in this chunk, "
            f"SPEX seed={sample_random_seed})..."
        )
        # if idx ==3:
        #     break
        def tabular_masking(X):
            # X is a boolean mask array (batch_size x num_features), indicating which features are kept
            # For each sample, if X[i, j] == True, use train_point[j], otherwise use the
            # training-only mean (numeric) or mode (categorical).
            # Need to handle batch input
            if X.ndim == 1:
                # Single sample, convert to batch
                X = X.reshape(1, -1)
            
            # Expand the sample and baseline to match batch size.
            batch_size = X.shape[0]
            train_point_expanded = np.tile(train_point, (batch_size, 1))
            masking_baseline_expanded = np.tile(
                masking_baseline, (batch_size, 1)
            )
            
            # Apply mask
            masked_data = np.where(
                X, train_point_expanded, masking_baseline_expanded
            )
            
            # Ensure float64 type
            masked_data = masked_data.astype(np.float64)
            
            # For classification, use predict_proba to get continuous probability values
            # For regression, use predict to get continuous prediction values
            if task_type == "classification":
                proba = model.predict_proba(masked_data)
                
                # Binary classification always uses the same clipped-logit value
                # function, even if a query batch has a very small output range.
                if proba.shape[1] == 2:
                    probability = np.clip(proba[:, 1], 1e-10, 1.0 - 1e-10)
                    return np.log(probability) - np.log1p(-probability)
                else:
                    # Multiclass: return probability of most confident class directly
                    # Probability values are already continuous (0-1), which is what spectral explain needs
                    # This avoids numerical issues with log-odds conversion for multiclass
                    p_max = proba.max(axis=1)  # probability of most likely class
                    # Ensure values are in valid range and return directly
                    p_max = np.clip(p_max, 1e-10, 1.0 - 1e-10)
                    
                    # Debug: check if values are too similar
                    if len(p_max) > 1:
                        value_range = np.max(p_max) - np.min(p_max)
                        if value_range < 1e-6 and idx == 0:
                            print(f"Warning: Probability values too similar (range: {value_range:.2e})")
                    
                    return p_max
            else:
                # Regression: return continuous predictions
                predictions = model.predict(masked_data)
                
                # Debug: check if values are too similar
                if len(predictions) > 1:
                    value_range = np.max(predictions) - np.min(predictions)
                    if value_range < 1e-6 and idx == 0:
                        print(f"Warning: Prediction values too similar (range: {value_range:.2e})")
                
                return predictions
        
        explainer = spex.Explainer(
            value_function=tabular_masking,
            features=range(len(train_point)),
            sample_budget=sample_budget_effective,
        )
        
        for index_type in index_types:
            interactions = explainer.interactions(index=index_type)
            all_interactions[index_type].append(interactions)
            processed_sample_indices[index_type].append(absolute_idx)

            print(f"Interactions for sample {absolute_idx} (index={index_type}):")
            print(interactions)

    print(f"\n=== Completed! Processed {num_samples_to_process} training samples ===")
    print(f"All interaction results saved in all_interactions dict keyed by index type")



    ######################################################## SAVE RESULTS ########################################################
    # Extract top interactions information from interaction objects
    def extract_interaction_info(interaction_obj):
        """Extract key information from interaction object, only keeping top K interactions"""
        interactions_dict = interaction_obj.interactions
        # Retain true interactions in the requested order range before applying
        # top-k, so singleton main effects cannot consume the saved slots.
        filtered_interactions = {
            interaction: float(value)
            for interaction, value in interactions_dict.items()
            if min_interaction_order
            <= len(interaction)
            <= max_interaction_order
        }
        sorted_interactions = dict(
            sorted(
                filtered_interactions.items(),
                key=lambda item: abs(item[1]),
                reverse=True,
            )[:top_k]
        )
        
        return {
            'index': interaction_obj.index,
            'max_order': int(interaction_obj.max_order),
            'baseline_value': float(interaction_obj.baseline_value),
            'num_features': int(interaction_obj.num_features),
            'sample_budget': int(interaction_obj.sample_budget),
            'top_interactions': sorted_interactions  # Only save top k interactions
        }

    # Extract top interactions information for all samples per index type
    interactions_data = {
        index_type: [
            extract_interaction_info(interaction)
            for interaction in interactions_list
        ]
        for index_type, interactions_list in all_interactions.items()
    }

    # Save JSON results per index type - only store top interactions information.
    range_suffix = (
        f"_{sample_start + 1:06d}-{sample_stop:06d}"
        if include_sample_range_in_filename
        else ""
    )
    # Initialize result_data and summary_data for return (will store last index_type's data)
    result_data = None
    summary_data = None
    
    for index_type in index_types:
        result_data = {
            'task_id': task_id,
            'dataset_id': dataset.id,
            'dataset_name': dataset.name,
            'task_type': task_type,  # Add task type to result
            'tabpfn_version': tabpfn_version,
            'sample_start_index': sample_start,
            'sample_stop_index_exclusive': sample_stop,
            'num_samples_requested': num_samples_to_process,
            'num_samples_processed': len(interactions_data[index_type]),
            'sample_indices': processed_sample_indices[index_type],
            'num_features': X_train.shape[1],
            'sample_budget_requested': sample_budget_requested,
            'sample_budget_effective': sample_budget_effective,
            'spex_minimum_sample_budget': spex_minimum_sample_budget,
            'top_k': top_k,
            'min_interaction_order': min_interaction_order,
            'max_interaction_order': max_interaction_order,
            'random_seed': random_seed,
            'categorical_feature_indices': categorical_feature_indices,
            'categorical_masking_strategy': 'numeric_mean_categorical_mode',
            'classification_output': classification_output,
            'index_type': index_type,
            'interactions': [
                {
                    **interaction,
                    'top_interactions': _interaction_records(
                        interaction['top_interactions'], 'value'
                    ),
                }
                for interaction in interactions_data[index_type]
            ]  # Only save extracted info, not full objects
        }

        if write_output_files:
            filename = output_path / (
                f'interactions_{task_id}_{index_type}{range_suffix}.json'
            )
            _write_json(filename, result_data)

            print(f"\n=== Results Saved ({index_type}) ===")
            print(f"Saved to: {filename}")
            print(f"Task ID: {task_id}")
            print(f"Dataset: {dataset.name}")
            print(f"Task Type: {task_type}")
            print(f"Number of samples: {len(interactions_data[index_type])}")
            print(
                f"Each sample contains up to {top_k} interactions of orders "
                f"{min_interaction_order} through {max_interaction_order}"
            )

    # Calculate interaction summary statistics
    print(f"\n=== Calculating Interaction Summary ===")

    # Extract retained top interactions from every sample per index type.
    per_index_summary = {}
    for index_type, interaction_list in interactions_data.items():
        all_top_interactions = []
        for interaction_data in interaction_list:
            top_interactions_dict = interaction_data['top_interactions']
            top_interactions = list(top_interactions_dict.keys())

            # Convert interactions to hashable tuples (ensure feature index ordering is consistent)
            for interaction in top_interactions:
                if isinstance(interaction, (list, tuple)):
                    interaction_tuple = tuple(sorted(interaction))
                    all_top_interactions.append(interaction_tuple)
                else:
                    all_top_interactions.append(interaction)

        interaction_counts = Counter(all_top_interactions)
        sorted_interactions = sorted(interaction_counts.items(), key=lambda x: x[1], reverse=True)
        num_samples_processed = len(interaction_list)

        per_index_summary[index_type] = {
            'num_samples': num_samples_processed,
            'num_unique_interactions': len(interaction_counts),
            'interaction_counts': dict(sorted_interactions),
            'interaction_frequencies': {
                interaction: (count / num_samples_processed * 100) if num_samples_processed > 0 else 0
                for interaction, count in sorted_interactions
            }
        }

    # Save summary as JSON records so multi-feature interactions remain unambiguous.
    for index_type, summary in per_index_summary.items():
        summary_data = {
            'task_id': task_id,
            'dataset_id': dataset.id,
            'dataset_name': dataset.name,
            'task_type': task_type,  # Add task type to summary
            'tabpfn_version': tabpfn_version,
            'sample_start_index': sample_start,
            'sample_stop_index_exclusive': sample_stop,
            'sample_indices': processed_sample_indices[index_type],
            'num_samples': summary['num_samples'],
            'sample_budget_requested': sample_budget_requested,
            'sample_budget_effective': sample_budget_effective,
            'spex_minimum_sample_budget': spex_minimum_sample_budget,
            'top_k': top_k,
            'min_interaction_order': min_interaction_order,
            'max_interaction_order': max_interaction_order,
            'random_seed': random_seed,
            'categorical_feature_indices': categorical_feature_indices,
            'categorical_masking_strategy': 'numeric_mean_categorical_mode',
            'classification_output': classification_output,
            'index_type': index_type,
            'num_unique_interactions': summary['num_unique_interactions'],
            'interaction_counts': _interaction_records(
                summary['interaction_counts'], 'count'
            ),
            'interaction_frequencies': _interaction_records(
                summary['interaction_frequencies'], 'frequency_percent'
            )
        }

        if write_output_files:
            summary_filename = output_path / (
                f'interactions_summary_{task_id}_{index_type}{range_suffix}.json'
            )
            _write_json(summary_filename, summary_data)

            print(f"\n=== Summary Saved ({index_type}) ===")
            print(f"Saved to: {summary_filename}")
            print(f"  Task Type: {task_type}")
            print(f"  Samples: {summary['num_samples']}")
            print(f"  Unique interactions: {summary['num_unique_interactions']}")
            print(f"  Top 10 most common interactions:")
            sorted_interactions = list(summary['interaction_counts'].items())
            for interaction, count in sorted_interactions[:10]:
                percentage = summary['interaction_frequencies'].get(interaction, 0)
                print(f"    {interaction}: {count} occurrences ({percentage:.1f}%)")
    
    # Return the last processed index_type's data (for backward compatibility)
    # If no interactions were computed, return None
    if result_data is None or summary_data is None:
        print("Warning: No interactions were computed successfully")
        result_data = {
            'task_id': task_id,
            'dataset_id': dataset.id,
            'dataset_name': dataset.name,
            'task_type': task_type,
            'tabpfn_version': tabpfn_version,
            'sample_start_index': sample_start,
            'sample_stop_index_exclusive': sample_stop,
            'num_samples_processed': 0,
            'sample_indices': [],
            'num_features': X_train.shape[1],
            'sample_budget_requested': sample_budget_requested,
            'sample_budget_effective': sample_budget_effective,
            'spex_minimum_sample_budget': spex_minimum_sample_budget,
            'top_k': top_k,
            'min_interaction_order': min_interaction_order,
            'max_interaction_order': max_interaction_order,
            'random_seed': random_seed,
            'categorical_feature_indices': categorical_feature_indices,
            'categorical_masking_strategy': 'numeric_mean_categorical_mode',
            'classification_output': classification_output,
            'index_type': 'none',
            'interactions': []
        }
        summary_data = {
            'task_id': task_id,
            'dataset_id': dataset.id,
            'dataset_name': dataset.name,
            'task_type': task_type,
            'tabpfn_version': tabpfn_version,
            'sample_start_index': sample_start,
            'sample_stop_index_exclusive': sample_stop,
            'num_samples': 0,
            'sample_indices': [],
            'sample_budget_requested': sample_budget_requested,
            'sample_budget_effective': sample_budget_effective,
            'spex_minimum_sample_budget': spex_minimum_sample_budget,
            'top_k': top_k,
            'min_interaction_order': min_interaction_order,
            'max_interaction_order': max_interaction_order,
            'random_seed': random_seed,
            'categorical_feature_indices': categorical_feature_indices,
            'categorical_masking_strategy': 'numeric_mean_categorical_mode',
            'classification_output': classification_output,
            'index_type': 'none',
            'num_unique_interactions': 0,
            'interaction_counts': {},
            'interaction_frequencies': {}
        }
    
    return result_data, summary_data


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Run TabDistill interaction search for a single OpenML task"
    )
    parser.add_argument("task_id", type=int, help="OpenML task ID")
    parser.add_argument(
        "--num-samples", type=int, default=0,
        help=(
            "Number of training samples to process "
            f"(0 = all, capped at {MAX_SAMPLES_PER_CALL})"
        ),
    )
    parser.add_argument(
        "--output-dir", type=str,
        default=str(BASE_DIR / "interaction_output"),
        help="Base output directory; results are saved in a version-specific subdirectory",
    )
    parser.add_argument(
        "--tabpfn-version",
        choices=TABPFN_VERSION_CHOICES,
        default="v3",
        help="TabPFN model generation to use (default: v3)",
    )
    parser.add_argument(
        "--indices",
        nargs="+",
        choices=INTERACTION_INDEX_CHOICES,
        default=None,
        help="Interaction indices to compute (default: all supported indices)",
    )
    parser.add_argument(
        "--ignore-pretraining-limits",
        action="store_true",
        help="Allow data beyond the selected TabPFN model's official size limits",
    )
    parser.add_argument(
        "--sample-start",
        type=int,
        default=0,
        help="Zero-based training-row index at which interaction search starts",
    )
    parser.add_argument(
        "--include-sample-range-in-filename",
        action="store_true",
        help="Append the processed sample range to each output JSON filename",
    )
    parser.add_argument(
        "--sample-budget",
        type=int,
        default=1000,
        help="Requested SPEX sample budget (automatically raised to its hard minimum)",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=10,
        help="Number of strongest retained interactions per sample (default: 10)",
    )
    parser.add_argument(
        "--min-interaction-order",
        type=int,
        default=2,
        help="Smallest interaction order to save (default: 2)",
    )
    parser.add_argument(
        "--max-interaction-order",
        type=int,
        default=4,
        help="Largest interaction order to save (default: 4)",
    )
    parser.add_argument(
        "--random-seed",
        type=int,
        default=0,
        help="Base random seed for TabPFN and per-sample SPEX seeds",
    )
    args = parser.parse_args()
    process_task(
        args.task_id,
        num_samples=args.num_samples,
        index_types=args.indices,
        output_dir=args.output_dir,
        tabpfn_version=args.tabpfn_version,
        ignore_pretraining_limits=args.ignore_pretraining_limits,
        sample_start=args.sample_start,
        include_sample_range_in_filename=args.include_sample_range_in_filename,
        sample_budget=args.sample_budget,
        top_k=args.top_k,
        min_interaction_order=args.min_interaction_order,
        max_interaction_order=args.max_interaction_order,
        random_seed=args.random_seed,
    )
