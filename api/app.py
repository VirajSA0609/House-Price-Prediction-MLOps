from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
import joblib
import numpy as np
from typing import List
import logging

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Initialize FastAPI
app = FastAPI(
    title="House Price Prediction API",
    description="MLOps project for Bangalore house price prediction",
    version="1.0.0"
)

# Load model at startup
model = None
feature_columns = None
unique_locations = None

@app.on_event("startup")
async def load_model():
    """Load model and artifacts on startup"""
    global model, feature_columns, unique_locations
    try:
        model = joblib.load('model.pkl')
        feature_columns = joblib.load('feature_columns.pkl')
        unique_locations = joblib.load('unique_locations.pkl')
        logger.info("Model loaded successfully")
    except Exception as e:
        logger.error(f"Error loading model: {e}")
        raise

# Request model
class HousePredictionRequest(BaseModel):
    location: str = Field(..., description="Location of the property")
    sqft: float = Field(..., gt=0, description="Total square feet")
    bath: int = Field(..., ge=1, le=10, description="Number of bathrooms")
    bhk: int = Field(..., ge=1, le=10, description="Number of bedrooms")
    
    class Config:
        schema_extra = {
            "example": {
                "location": "Whitefield",
                "sqft": 1500,
                "bath": 2,
                "bhk": 3
            }
        }

# Response model
class HousePredictionResponse(BaseModel):
    predicted_price: float = Field(..., description="Predicted price in lakhs")
    location: str
    sqft: float
    bath: int
    bhk: int

@app.get("/")
async def root():
    """Root endpoint"""
    return {
        "message": "House Price Prediction API",
        "version": "1.0.0",
        "endpoints": {
            "/predict": "POST - Make price prediction",
            "/locations": "GET - Get available locations",
            "/health": "GET - Health check"
        }
    }

@app.get("/health")
async def health_check():
    """Health check endpoint"""
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    return {"status": "healthy", "model_loaded": True}

@app.get("/locations", response_model=List[str])
async def get_locations():
    """Get list of available locations"""
    if unique_locations is None:
        raise HTTPException(status_code=503, detail="Locations not loaded")
    return sorted(unique_locations)

@app.post("/predict", response_model=HousePredictionResponse)
async def predict_price(request: HousePredictionRequest):
    """Predict house price"""
    try:
        # Validate location
        if request.location not in unique_locations:
            raise HTTPException(
                status_code=400,
                detail=f"Location '{request.location}' not found. Use /locations to see available locations."
            )
        
        # Prepare features
        loc_index = np.where(feature_columns == request.location)[0][0]
        x = np.zeros(len(feature_columns))
        x[0] = request.sqft
        x[1] = request.bath
        x[2] = request.bhk
        if loc_index >= 0:
            x[loc_index] = 1
        
        # Make prediction
        prediction = model.predict([x])[0]
        
        logger.info(f"Prediction made: {prediction:.2f} lakhs for {request.location}")
        
        return HousePredictionResponse(
            predicted_price=round(prediction, 2),
            location=request.location,
            sqft=request.sqft,
            bath=request.bath,
            bhk=request.bhk
        )
    
    except Exception as e:
        logger.error(f"Prediction error: {e}")
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)