import sys
from data_preprocessing import DataPreprocessor
from model import HousePriceModel
from sklearn.model_selection import train_test_split

def train_pipeline(data_path):
    """Complete training pipeline"""
    
    # Preprocess data
    print("Starting data preprocessing...")
    preprocessor = DataPreprocessor()
    data = preprocessor.preprocess(data_path)
    print(f"Preprocessed data shape: {data.shape}")
    
    # Prepare features
    print("Preparing features...")
    model = HousePriceModel()
    X, y = model.prepare_features(data)
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=10
    )
    
    # Train model
    print("Training model...")
    model.train(X_train, y_train)
    
    # Evaluate
    print("Evaluating model...")
    score = model.evaluate(X_test, y_test)
    print(f"Model R² Score: {score:.4f}")
    
    # Save model
    print("Saving model...")
    model.save_model()
    
    # Save unique locations
    import joblib
    unique_locations = sorted(data.location.unique())
    joblib.dump(unique_locations, 'unique_locations.pkl')
    
    print("Training complete!")
    return model, score

if __name__ == "__main__":
    data_path = sys.argv[1] if len(sys.argv) > 1 else "data/raw/Bengaluru_House_Data.csv"
    train_pipeline(data_path)