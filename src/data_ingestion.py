import pandas as pd
import os
# Import from your utils.py
from src.utils import setup_logger, load_params 


logger = setup_logger('data_ingestion', 'data_ingestion.log')

#load data
def load_data(data_url: str) -> pd.DataFrame:
    try:
        df = pd.read_csv(data_url)
        logger.info(f'Data loaded successfully from {data_url}')
        return df
    except Exception as e:
        logger.error(f'Error loading data: {e}')
        raise

#preprocess data
def preprocess_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Convert object datatypes to Dates
    """
    try:
        df['dteday'] = pd.to_datetime(df['dteday'])
        df = df.sort_values(["dteday", "hr"])
        return df
    except Exception as e:
        logger.error(f'Preprocessing failed: {e}')
        raise

def save_data(train_data, test_data, base_path):
    raw_path = os.path.join(base_path, 'raw')
    os.makedirs(raw_path, exist_ok=True)
    train_data.to_csv(os.path.join(raw_path, "train.csv"), index=False)
    test_data.to_csv(os.path.join(raw_path, "test.csv"), index=False)
    logger.info(f'Data saved to {raw_path}')

def main():
    try:

        params = load_params('params.yaml')
        
        config = params['data_ingestion']
        test_size = config['test_size']
        data_url = config['data_path']
        
        df = load_data(data_url)
        final_df = preprocess_data(df)
        
        split_index = int(len(final_df) * (1 - test_size))
        train_data = final_df.iloc[:split_index]
        test_data = final_df.iloc[split_index:]
        
        save_data(train_data, test_data, './data')
        
    except Exception as e:
        logger.error(f'Failed to complete the data ingestion process: {e}')

if __name__ == '__main__':
    main()