import pytest
import pandas as pd
import numpy as np
import os
from src.feature_engineering import feature_engineering
from src.model_building import train_model

@pytest.fixture
def sample_data():
    """Creates a mock dataframe representing the raw bike-sharing data."""
    data = {
        'season': [1, 1, 1],
        'hr': [10, 11, 12],
        'temp': [0.2, 0.22, 0.24],
        'cnt': [100, 120, 150],
        'instant': [1, 2, 3], # To be deleted
        'dteday': ['2011-01-01', '2011-01-01', '2011-01-01'], # To be deleted
        'casual': [10, 20, 30], # To be deleted
        'registered': [90, 100, 120] # To be deleted
    }
    return pd.DataFrame(data)

@pytest.fixture
def mock_config():
    """Mock subset of params.yaml for testing."""
    return {
        'cols_to_delete': ['instant', 'dteday', 'casual', 'registered'],
        'features': ['season', 'hr', 'temp'],
        'target': 'cnt'
    }

def test_feature_engineering_removes_columns(sample_data, mock_config):
    """Test if specified columns are correctly dropped."""
    train_df, _ = feature_engineering(sample_data.copy(), sample_data.copy(), mock_config)
    
    for col in mock_config['cols_to_delete']:
        assert col not in train_df.columns
    assert 'cnt' in train_df.columns

def test_feature_engineering_output_shape(sample_data, mock_config):
    """Verify that the number of features matches the config."""
    train_df, _ = feature_engineering(sample_data, sample_data, mock_config)
    
    # Expected: 3 features + 1 target = 4 columns
    expected_col_count = len(mock_config['features']) + 1
    assert train_df.shape[1] == expected_col_count

def test_train_model_execution():
    """Verifies the model can train on dummy numpy arrays with YAML params."""
    X = np.random.rand(10, 3)
    y = np.random.rand(10)
    model_params = {
        'n_estimators': 5,
        'max_depth': 2,
        'learning_rate': 0.1
    }
    
    model = train_model(X, y, model_params)
    assert model is not None
    assert hasattr(model, "predict")

def test_directory_structure():
    
    required_dirs = ['data/raw', 'data/processed', 'logs', 'models']
    for folder in required_dirs:
        assert os.path.exists(folder), f"Directory {folder} is missing!"