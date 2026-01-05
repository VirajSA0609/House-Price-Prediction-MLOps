import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
import joblib
import mlflow
import mlflow.sklearn
from datetime import datetime

class HousePriceModel:
    def __init__(self):
        self.model = LinearRegression()
        self.feature_columns = None
        
    def prepare_features(self, data):
        """Prepare features including one-hot encoding"""
        # One-hot encode location
        dummies = pd.get_dummies(data.location)
        # Drop 'other' to avoid dummy variable trap
        dummies = dummies.drop('other', axis='columns', errors='ignore')
        
        # Combine with other features
        X = pd.concat([data[['total_sqft', 'bath', 'BHK']], dummies], axis='columns')
        y = data.price
        
        self.feature_columns = X.columns
        return X, y
    
    def train(self, X_train, y_train, experiment_name="house-price-prediction"):
        """Train model with MLflow tracking"""
        mlflow.set_experiment(experiment_name)
        
        with mlflow.start_run():
            # Train model
            self.model.fit(X_train, y_train)
            
            # Log parameters
            mlflow.log_param("model_type", "LinearRegression")
            mlflow.log_param("n_features", X_train.shape[1])
            mlflow.log_param("n_samples", X_train.shape[0])
            
            # Log model
            mlflow.sklearn.log_model(self.model, "model")
            
            # Log timestamp
            mlflow.log_param("training_date", datetime.now().isoformat())
            
        return self.model
    
    def evaluate(self, X_test, y_test):
        """Evaluate model performance"""
        score = self.model.score(X_test, y_test)
        
        with mlflow.start_run():
            mlflow.log_metric("r2_score", score)
            
        return score
    
    def predict(self, location, sqft, bath, bhk):
        """Make prediction for a single property"""
        x = np.zeros(len(self.feature_columns))
        x[0] = sqft
        x[1] = bath
        x[2] = bhk
        
        if location in self.feature_columns:
            loc_index = np.where(self.feature_columns == location)[0][0]
            x[loc_index] = 1
            
        return self.model.predict([x])[0]
    
    def save_model(self, filepath='model.pkl'):
        """Save trained model"""
        joblib.dump(self.model, filepath)
        joblib.dump(self.feature_columns, 'feature_columns.pkl')
        
    def load_model(self, filepath='model.pkl'):
        """Load trained model"""
        self.model = joblib.load(filepath)
        self.feature_columns = joblib.load('feature_columns.pkl')