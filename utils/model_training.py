"""
Model training utilities for machine learning pipeline.
Handles model selection, training, and fitting.
"""

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor


def select_model(model_name):
    """
    Select and instantiate machine learning model.
    
    Args:
        model_name: Name of model (Linear Regression, Decision Tree, Random Forest)
        
    Returns:
        sklearn model: Instantiated model
    """
    if model_name == "Linear Regression":
        return LinearRegression()
    elif model_name == "Decision Tree":
        return DecisionTreeRegressor(random_state=42, max_depth=10)
    elif model_name == "Random Forest":
        return RandomForestRegressor(n_estimators=100, random_state=42, max_depth=10)
    else:
        raise ValueError(f"Model '{model_name}' not recognized")


def get_available_models():
    """
    Get list of available models.
    
    Returns:
        list: Available model names
    """
    return ["Linear Regression", "Decision Tree", "Random Forest"]


def split_data(X, y, test_size=0.2, random_state=42):
    """
    Split data into training and testing sets.
    
    Args:
        X: Feature matrix
        y: Target vector
        test_size: Fraction of data to use for testing
        random_state: Random seed for reproducibility
        
    Returns:
        tuple: (X_train, X_test, y_train, y_test)
    """
    return train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state
    )


def train_model(model, X_train, y_train):
    """
    Train machine learning model.
    
    Args:
        model: Model to train
        X_train: Training features
        y_train: Training target
        
    Returns:
        sklearn model: Trained model
    """
    model.fit(X_train, y_train)
    return model


def make_predictions(model, X):
    """
    Make predictions using trained model.
    
    Args:
        model: Trained model
        X: Features for prediction
        
    Returns:
        np.ndarray: Predictions
    """
    return model.predict(X)


def get_feature_importance(model, feature_names):
    """
    Get feature importance from model (if available).
    
    Args:
        model: Trained model
        feature_names: List of feature names
        
    Returns:
        pd.DataFrame or None: DataFrame with feature importance or None if not available
    """
    import pandas as pd
    
    if hasattr(model, 'feature_importances_'):
        importance_df = pd.DataFrame({
            'Feature': feature_names,
            'Importance': model.feature_importances_
        })
        return importance_df.sort_values(by='Importance', ascending=False)
    else:
        return None
