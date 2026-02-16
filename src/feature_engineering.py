import pandas as pd
import os
from src.utils import setup_logger, load_params 


logger = setup_logger('feature_engineering', 'feature_engineering.log')

def load_data(file_path: str) -> pd.DataFrame:
    """Load intermediate data from the raw directory."""
    try:
        df = pd.read_csv(file_path)
        logger.info(f'Data loaded for engineering from {file_path}')
        return df
    except Exception as e:
        logger.error(f'Error loading data: {e}')
        raise

def feature_engineering(train_data: pd.DataFrame, test_data: pd.DataFrame, config: dict) -> tuple:
    """
    Apply transformations based on YAML configuration & define features/target

    """
    try:
        
        cols_to_delete = config['cols_to_delete']
        features = config['features']
        target = config['target']

        #delete redundant information/data leaking columns
        train_data = train_data.drop(columns=cols_to_delete)
        test_data = test_data.drop(columns=cols_to_delete)

       #Features & target
        X_train = train_data[features].values
        y_train = train_data[target].values
        X_test = test_data[features].values
        y_test = test_data[target].values

        
        train_df = pd.DataFrame(X_train, columns=features)
        train_df[target] = y_train
        test_df = pd.DataFrame(X_test, columns=features)
        test_df[target] = y_test

        logger.debug(f'Feature engineering complete. Features used: {features}')
        return train_df, test_df
    except Exception as e:
        logger.error(f'Error during Feature Engineering: {e}')
        raise

def save_data(df: pd.DataFrame, file_path: str) -> None:
    """Save processed data to the processed directory."""
    try:
        os.makedirs(os.path.dirname(file_path), exist_ok=True)
        df.to_csv(file_path, index=False)
        logger.info(f'Processed data saved to {file_path}')
    except Exception as e:
        logger.error(f'Error saving processed data: {e}')
        raise

def main():
    try:
       
        params = load_params('params.yaml')
        config = params['feature_engineering']
        
       
        train_data = load_data('./data/raw/train.csv')
        test_data = load_data('./data/raw/test.csv')

        
        train_df, test_df = feature_engineering(train_data, test_data, config)

        save_data(train_df, './data/processed/train.csv')
        save_data(test_df, './data/processed/test.csv')
        
    except Exception as e:
        logger.error(f'Feature engineering pipeline failed: {e}')

if __name__ == '__main__':
    main()