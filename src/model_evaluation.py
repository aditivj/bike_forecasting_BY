import os
import numpy as np
import pandas as pd
import pickle
import json
from sklearn.metrics import mean_absolute_error
from src.utils import setup_logger, load_params 


logger = setup_logger('model_evaluation', 'model_evaluation.log')

def load_model(file_path: str):
    """Load the trained model artifact"""
    try:
        with open(file_path, 'rb') as file:
            model = pickle.load(file)
        logger.info(f'Model loaded successfully from {file_path}')
        return model
    except Exception as e:
        logger.error(f'Error loading model: {e}')
        raise

def load_data(file_path: str) -> pd.DataFrame:
    """Load the processed test data"""
    try:
        df = pd.read_csv(file_path)
        logger.info(f'Test data loaded from {file_path}')
        return df
    except Exception as e:
        logger.error(f'Error loading test data: {e}')
        raise

def evaluate_model(model, X_test: np.ndarray, y_test: np.ndarray) -> dict:
    """
    Calculate metrics
    """
    try:
        y_pred = model.predict(X_test)
        mae = mean_absolute_error(y_test, y_pred)
        
        metrics_dict = {
            'mean_absolute_error': float(mae)
        }
        logger.info(f'Evaluation complete. MAE: {mae:.4f}')
        return metrics_dict
    except Exception as e:
        logger.error(f'Error during model evaluation: {e}')
        raise

def save_metrics(metrics: dict, file_path: str) -> None:
    """Save metrics to JSON"""
    try:
        os.makedirs(os.path.dirname(file_path), exist_ok=True)
        with open(file_path, 'w') as file:
            json.dump(metrics, file, indent=4)
        logger.info(f'Metrics saved to {file_path}')
    except Exception as e:
        logger.error(f'Error saving metrics: {e}')
        raise

def main():
    try:
       # load params
        params = load_params('params.yaml')
        target_col = params['feature_engineering']['target']
        
        # Load model
        model = load_model('./models/model.pkl')
        test_data = load_data('./data/processed/test.csv')
        
        X_test = test_data.drop(columns=[target_col]).values
        y_test = test_data[target_col].values

        # calculate metrics - mae
        metrics = evaluate_model(model, X_test, y_test)
        
        save_metrics(metrics, 'reports/metrics.json')
        
    except Exception as e:
        logger.critical(f'Model evaluation pipeline failed: {e}')

if __name__ == '__main__':
    main()