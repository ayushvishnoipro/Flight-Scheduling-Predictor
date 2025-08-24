# TASK: Build scikit-learn pipelines with ColumnTransformer.
# Use OneHotEncoder for categorical, SimpleImputer and StandardScaler for numeric.
# Provide train_and_eval that splits by time, fits both cls/reg, returns metrics and fitted models.

import pandas as pd
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.pipeline import Pipeline
from sklearn.metrics import classification_report, roc_auc_score, f1_score, mean_absolute_error, mean_squared_error
from sklearn.model_selection import train_test_split
import joblib
import json
import os
from typing import Tuple, Dict, Any
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def build_pipelines(num_cols: list, cat_cols: list) -> Tuple[Pipeline, Pipeline]:
    """
    Build classification and regression pipelines with preprocessing.
    
    Args:
        num_cols: List of numeric column names
        cat_cols: List of categorical column names
    
    Returns:
        Tuple of (classifier_pipeline, regressor_pipeline)
    """
    logger.info(f"Building pipelines with {len(num_cols)} numeric and {len(cat_cols)} categorical features")
    
    # Preprocessing for numeric features
    numeric_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler())
    ])
    
    # Preprocessing for categorical features
    categorical_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='most_frequent')),
        ('onehot', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
    ])
    
    # Combine preprocessing steps
    preprocessor = ColumnTransformer(
        transformers=[
            ('num', numeric_transformer, num_cols),
            ('cat', categorical_transformer, cat_cols)
        ]
    )
    
    # Classification pipeline (for delay prediction)
    classifier = Pipeline(steps=[
        ('preprocessor', preprocessor),
        ('classifier', HistGradientBoostingClassifier(
            random_state=42,
            max_iter=100,
            learning_rate=0.1,
            max_depth=6,
            min_samples_leaf=20,
            l2_regularization=0.1
        ))
    ])
    
    # Regression pipeline (for delay minutes prediction)
    regressor = Pipeline(steps=[
        ('preprocessor', preprocessor),
        ('regressor', HistGradientBoostingRegressor(
            random_state=42,
            max_iter=100,
            learning_rate=0.1,
            max_depth=6,
            min_samples_leaf=20,
            l2_regularization=0.1
        ))
    ])
    
    return classifier, regressor

def time_split(df: pd.DataFrame, time_col: str = "STD_dt", test_days: int = 2) -> Tuple[pd.Index, pd.Index]:
    """
    Split data by time - use last N days for testing, rest for training.
    
    Args:
        df: DataFrame with time column
        time_col: Name of datetime column
        test_days: Number of days to use for testing
    
    Returns:
        Tuple of (train_indices, test_indices)
    """
    if time_col not in df.columns or df[time_col].isna().all():
        logger.warning(f"Time column {time_col} not available, using random split")
        train_idx, test_idx = train_test_split(df.index, test_size=0.2, random_state=42)
        return train_idx, test_idx
    
    # Find the cutoff date
    max_date = df[time_col].max()
    cutoff_date = max_date - pd.Timedelta(days=test_days)
    
    train_mask = df[time_col] <= cutoff_date
    test_mask = df[time_col] > cutoff_date
    
    train_idx = df[train_mask].index
    test_idx = df[test_mask].index
    
    logger.info(f"Time split: {len(train_idx)} train samples, {len(test_idx)} test samples")
    logger.info(f"Train period: {df.loc[train_idx, time_col].min()} to {df.loc[train_idx, time_col].max()}")
    logger.info(f"Test period: {df.loc[test_idx, time_col].min()} to {df.loc[test_idx, time_col].max()}")
    
    return train_idx, test_idx

def evaluate_classifier(y_true: pd.Series, y_pred: np.ndarray, y_pred_proba: np.ndarray = None) -> Dict[str, float]:
    """Evaluate classification model performance."""
    metrics = {}
    
    # Basic metrics
    metrics['f1_score'] = f1_score(y_true, y_pred)
    metrics['accuracy'] = (y_true == y_pred).mean()
    
    # ROC AUC if probabilities available
    if y_pred_proba is not None:
        try:
            metrics['roc_auc'] = roc_auc_score(y_true, y_pred_proba[:, 1])
        except:
            metrics['roc_auc'] = 0.5
    
    # Class distribution
    metrics['positive_rate'] = y_true.mean()
    metrics['predicted_positive_rate'] = y_pred.mean()
    
    return metrics

def evaluate_regressor(y_true: pd.Series, y_pred: np.ndarray) -> Dict[str, float]:
    """Evaluate regression model performance."""
    # Filter out NaN values
    mask = ~(pd.isna(y_true) | pd.isna(y_pred))
    y_true_clean = y_true[mask]
    y_pred_clean = y_pred[mask]
    
    if len(y_true_clean) == 0:
        return {'mae': 0, 'rmse': 0, 'mean_actual': 0, 'mean_predicted': 0}
    
    metrics = {
        'mae': mean_absolute_error(y_true_clean, y_pred_clean),
        'rmse': np.sqrt(mean_squared_error(y_true_clean, y_pred_clean)),
        'mean_actual': y_true_clean.mean(),
        'mean_predicted': y_pred_clean.mean()
    }
    
    return metrics

def train_and_eval(
    X: pd.DataFrame, 
    y_cls: pd.Series, 
    y_reg: pd.Series, 
    train_idx: pd.Index, 
    test_idx: pd.Index,
    num_cols: list,
    cat_cols: list
) -> Dict[str, Any]:
    """
    Train and evaluate both classification and regression models.
    
    Args:
        X: Feature matrix
        y_cls: Classification target
        y_reg: Regression target
        train_idx: Training indices
        test_idx: Test indices
        num_cols: Numeric column names
        cat_cols: Categorical column names
    
    Returns:
        Dictionary with models and metrics
    """
    logger.info("Training and evaluating models...")
    
    # Split data
    X_train, X_test = X.loc[train_idx], X.loc[test_idx]
    y_cls_train, y_cls_test = y_cls.loc[train_idx], y_cls.loc[test_idx]
    y_reg_train, y_reg_test = y_reg.loc[train_idx], y_reg.loc[test_idx]
    
    # Build pipelines
    classifier, regressor = build_pipelines(num_cols, cat_cols)
    
    # Train classifier
    logger.info("Training classification model...")
    classifier.fit(X_train, y_cls_train)
    
    # Predict classification
    y_cls_pred = classifier.predict(X_test)
    y_cls_pred_proba = classifier.predict_proba(X_test)
    
    # Evaluate classifier
    cls_metrics = evaluate_classifier(y_cls_test, y_cls_pred, y_cls_pred_proba)
    
    # Train regressor
    logger.info("Training regression model...")
    regressor.fit(X_train, y_reg_train)
    
    # Predict regression
    y_reg_pred = regressor.predict(X_test)
    
    # Evaluate regressor
    reg_metrics = evaluate_regressor(y_reg_test, y_reg_pred)
    
    # Feature importance (from the model's perspective)
    try:
        # Get feature names after preprocessing
        feature_names = (
            num_cols + 
            list(classifier.named_steps['preprocessor']
                 .named_transformers_['cat']
                 .named_steps['onehot']
                 .get_feature_names_out(cat_cols))
        )
        
        cls_importance = classifier.named_steps['classifier'].feature_importances_
        reg_importance = regressor.named_steps['regressor'].feature_importances_
        
        # Top 10 features for each model
        cls_top_features = sorted(
            zip(feature_names, cls_importance), 
            key=lambda x: x[1], 
            reverse=True
        )[:10]
        
        reg_top_features = sorted(
            zip(feature_names, reg_importance), 
            key=lambda x: x[1], 
            reverse=True
        )[:10]
        
    except Exception as e:
        logger.warning(f"Could not extract feature importance: {e}")
        cls_top_features = []
        reg_top_features = []
    
    # Compile results
    results = {
        'models': {
            'classifier': classifier,
            'regressor': regressor
        },
        'metrics': {
            'classification': cls_metrics,
            'regression': reg_metrics
        },
        'feature_importance': {
            'classification': cls_top_features,
            'regression': reg_top_features
        },
        'data_split': {
            'train_size': len(train_idx),
            'test_size': len(test_idx),
            'train_positive_rate': y_cls_train.mean(),
            'test_positive_rate': y_cls_test.mean()
        }
    }
    
    # Log results
    logger.info("Model Training Complete!")
    logger.info(f"Classification - F1: {cls_metrics['f1_score']:.3f}, ROC-AUC: {cls_metrics.get('roc_auc', 0):.3f}")
    logger.info(f"Regression - MAE: {reg_metrics['mae']:.1f}min, RMSE: {reg_metrics['rmse']:.1f}min")
    
    return results

def save_artifacts(classifier: Pipeline, regressor: Pipeline, metrics: Dict, out_dir: str = "models") -> None:
    """Save trained models and metrics."""
    os.makedirs(out_dir, exist_ok=True)
    
    # Save models
    joblib.dump(classifier, os.path.join(out_dir, 'classifier.joblib'))
    joblib.dump(regressor, os.path.join(out_dir, 'regressor.joblib'))
    
    # Save metrics (make them JSON serializable)
    serializable_metrics = {}
    for key, value in metrics.items():
        if key == 'models':
            continue  # Skip models in metrics
        elif isinstance(value, dict):
            serializable_metrics[key] = {k: float(v) if isinstance(v, (np.integer, np.floating)) else v 
                                       for k, v in value.items()}
        else:
            serializable_metrics[key] = value
    
    with open(os.path.join(out_dir, 'metrics.json'), 'w') as f:
        json.dump(serializable_metrics, f, indent=2, default=str)
    
    logger.info(f"Saved models and metrics to {out_dir}")

def load_artifacts(model_dir: str = "models") -> Tuple[Pipeline, Pipeline, Dict]:
    """Load trained models and metrics."""
    try:
        classifier = joblib.load(os.path.join(model_dir, 'classifier.joblib'))
        regressor = joblib.load(os.path.join(model_dir, 'regressor.joblib'))
        
        with open(os.path.join(model_dir, 'metrics.json'), 'r') as f:
            metrics = json.load(f)
        
        logger.info(f"Loaded models from {model_dir}")
        return classifier, regressor, metrics
        
    except Exception as e:
        logger.error(f"Error loading models: {e}")
        return None, None, {}

def predict_flight_delay(
    classifier: Pipeline, 
    regressor: Pipeline, 
    flight_features: pd.DataFrame
) -> Dict[str, float]:
    """
    Predict delay for a single flight.
    
    Args:
        classifier: Trained classification pipeline
        regressor: Trained regression pipeline
        flight_features: Single-row DataFrame with flight features
    
    Returns:
        Dictionary with predictions
    """
    try:
        # Classification prediction
        delay_prob = classifier.predict_proba(flight_features)[0, 1]
        will_delay = classifier.predict(flight_features)[0]
        
        # Regression prediction
        predicted_delay = regressor.predict(flight_features)[0]
        
        return {
            'delay_probability': float(delay_prob),
            'will_delay_15min': bool(will_delay),
            'predicted_delay_minutes': float(max(0, predicted_delay))  # Ensure non-negative
        }
        
    except Exception as e:
        logger.error(f"Prediction error: {e}")
        return {
            'delay_probability': 0.5,
            'will_delay_15min': False,
            'predicted_delay_minutes': 0.0
        }
