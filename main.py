import logging
from src.data_ingestion import main as ingest_data
from src.feature_engineering import main as engineer_features
from src.model_building import main as build_model
from src.model_evaluation import main as evaluate_model
from src.utils import setup_logger

# Initialize a global pipeline logger
logger = setup_logger('pipeline_orchestrator', 'pipeline.log')

def run_pipeline():
    try:
        logger.info("Starting Data Ingestion")
        ingest_data()
        
        logger.info(">>> Starting Feature Engineering Stage")
        engineer_features()
        
        logger.info(">>> Starting Model Building Stage")
        build_model()
        
        logger.info(">>> Starting Model Evaluation Stage")
        evaluate_model()
        
        logger.info("PIPELINE EXECUTION COMPLETED SUCCESSFULLY")
        
    except Exception as e:
        logger.error(f"PIPELINE FAILED at some stage: {e}")
        raise

if __name__ == "__main__":
    run_pipeline()