import os
import pandas as pd
import pickle
from xgboost import XGBRegressor
from src.utils import setup_logger, load_params 


logger = setup_logger('model_building', 'model_building.log')

def load_data(file_path: str) -> pd.DataFrame:
    """Load the processed training data."""
    try:
        df = pd.read_csv(file_path)
        logger.info(f'Training data loaded from {file_path}')
        return df
    except Exception as e:
        logger.error(f'Error loading training data: {e}')
        raise

def train_model(X_train, y_train, model_params: dict) -> XGBRegressor:
    """
    Initialize and train the XGBoost model
    """
    try:
        logger.debug(f'Initializing XGBRegressor with params: {model_params}')
        
        
        model = XGBRegressor(**model_params)
        
        model.fit(X_train, y_train)
        logger.info('Model training successfully completed.')
        return model
    except Exception as e:
        logger.error(f'Error during model training: {e}')
        raise

def save_model(model, file_path: str) -> None:
    """Save the trained model artifact for evaluation/production."""
    try:
        os.makedirs(os.path.dirname(file_path), exist_ok=True)
        with open(file_path, 'wb') as file:
            pickle.dump(model, file)
        logger.info(f'Model saved to {file_path}')
    except Exception as e:
        logger.error(f'Error saving the model: {e}')
        raise

def main():
    try:
        
        params = load_params('params.yaml')
        model_config = params['model_building']
        
        # Load processed data 
        train_data = load_data('./data/processed/train.csv')
        
        # last column is target(cnt)
        X_train = train_data.iloc[:, :-1].values
        y_train = train_data.iloc[:, -1].values

        # model training
        model = train_model(X_train, y_train, model_config)
        
        # Save model for evaluation
        save_model(model, 'models/model.pkl')
        
    except Exception as e:
        logger.critical(f'Model building pipeline failed: {e}')

if __name__ == '__main__':
    main()