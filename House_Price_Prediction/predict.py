import joblib
import numpy as np
import os

def load_trained_model():
    """Load the trained model and scaler"""
    model_path = os.path.join('models', 'house_price_model.joblib')
    scaler_path = os.path.join('models', 'feature_scaler.joblib')
    
    if not os.path.exists(model_path) or not os.path.exists(scaler_path):
        raise FileNotFoundError("Model files not found. Please run train.py first.")
    
    model = joblib.load(model_path)
    scaler = joblib.load(scaler_path)
    
    return model, scaler

def predict_house_price(bedrooms, bathrooms, sqft, location_score, age_years, garage):
    """
    Predict house price based on features
    
    Parameters:
    - bedrooms: Number of bedrooms (int)
    - bathrooms: Number of bathrooms (int)  
    - sqft: Square footage (int)
    - location_score: Location score 1-10 (int)
    - age_years: Age of house in years (int)
    - garage: Number of garage spaces (int)
    
    Returns:
    - predicted_price: Predicted price in dollars (float)
    """
    
    # Load model and scaler
    model, scaler = load_trained_model()
    
    # Prepare features
    features = np.array([[bedrooms, bathrooms, sqft, location_score, age_years, garage]])
    
    # Scale features
    features_scaled = scaler.transform(features)
    
    # Make prediction
    prediction = model.predict(features_scaled)[0]
    
    return prediction

def interactive_prediction():
    """Interactive mode for making predictions"""
    print("🏠 House Price Predictor")
    print("=" * 30)
    
    try:
        # Get user input
        print("Enter house details:")
        bedrooms = int(input("Number of bedrooms: "))
        bathrooms = int(input("Number of bathrooms: "))
        sqft = int(input("Square footage: "))
        location_score = int(input("Location score (1-10): "))
        age_years = int(input("Age in years: "))
        garage = int(input("Number of garage spaces: "))
        
        # Validate inputs
        if not (1 <= location_score <= 10):
            print("⚠️ Warning: Location score should be between 1-10")
        
        # Make prediction
        predicted_price = predict_house_price(bedrooms, bathrooms, sqft, location_score, age_years, garage)
        
        # Display result
        print(f"\n🎯 Predicted Price: ${predicted_price:,.0f}")
        
        # Show house summary
        print(f"\nHouse Summary:")
        print(f"  • {bedrooms} bedrooms, {bathrooms} bathrooms")
        print(f"  • {sqft:,} square feet")
        print(f"  • Location score: {location_score}/10")
        print(f"  • {age_years} years old")
        print(f"  • {garage} garage space(s)")
        
    except ValueError:
        print("❌ Error: Please enter valid numbers")
    except FileNotFoundError as e:
        print(f"❌ Error: {e}")
    except Exception as e:
        print(f"❌ Error: {str(e)}")

if __name__ == "__main__":
    interactive_prediction()
