import pandas as pd
import os

def load_parking_data():
    """
    Loads the historical parking dataset from the local CSV file.
    This function assumes the data has already been collected/generated.
    """
    data_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(__file__))), 'data')
    csv_path = os.path.join(data_dir, 'parking_dataset.csv')
    
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"Parking dataset not found at {csv_path}. Please ensure the data file is present.")
    
    df = pd.read_csv(csv_path)
    return df
