import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
from sklearn.preprocessing import StandardScaler
import joblib
import os

def load_data():
    """Load the house price dataset"""
    print("Loading dataset...")
    data_path = os.path.join('data', 'house_prices.csv')
    df = pd.read_csv(data_path)
    print(f"Dataset loaded successfully! Shape: {df.shape}")
    return df

def explore_data(df):
    """Perform exploratory data analysis"""
    print("\n=== Dataset Overview ===")
    print(df.head())
    print("\n=== Dataset Info ===")
    print(df.info())
    print("\n=== Statistical Summary ===")
    print(df.describe())
    
    # Check for missing values
    print("\n=== Missing Values ===")
    missing_values = df.isnull().sum()
    print(missing_values[missing_values > 0] if missing_values.sum() > 0 else "No missing values found!")
    
    return df

def visualize_data(df):
    """Create visualizations for better understanding"""
    print("\nCreating visualizations...")
    
    # Set up the plotting style
    plt.style.use('default')
    sns.set_palette("husl")
    
    # Create subplots
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    fig.suptitle('House Price Prediction - Exploratory Data Analysis', fontsize=16, fontweight='bold')
    
    # 1. Price distribution
    axes[0, 0].hist(df['price'], bins=20, alpha=0.7, color='skyblue', edgecolor='black')
    axes[0, 0].set_title('Price Distribution')
    axes[0, 0].set_xlabel('Price ($)')
    axes[0, 0].set_ylabel('Frequency')
    
    # 2. Price vs Square Footage
    axes[0, 1].scatter(df['sqft'], df['price'], alpha=0.6, color='coral')
    axes[0, 1].set_title('Price vs Square Footage')
    axes[0, 1].set_xlabel('Square Feet')
    axes[0, 1].set_ylabel('Price ($)')
    
    # 3. Price vs Location Score
    axes[0, 2].scatter(df['location_score'], df['price'], alpha=0.6, color='lightgreen')
    axes[0, 2].set_title('Price vs Location Score')
    axes[0, 2].set_xlabel('Location Score (1-10)')
    axes[0, 2].set_ylabel('Price ($)')
    
    # 4. Price vs Bedrooms
    bedroom_avg = df.groupby('bedrooms')['price'].mean()
    axes[1, 0].bar(bedroom_avg.index, bedroom_avg.values, alpha=0.7, color='gold', edgecolor='black')
    axes[1, 0].set_title('Average Price by Number of Bedrooms')
    axes[1, 0].set_xlabel('Bedrooms')
    axes[1, 0].set_ylabel('Average Price ($)')
    
    # 5. Correlation heatmap
    correlation_matrix = df.corr()
    sns.heatmap(correlation_matrix, annot=True, cmap='coolwarm', center=0, 
                square=True, ax=axes[1, 1], fmt='.2f')
    axes[1, 1].set_title('Feature Correlation Matrix')
    
    # 6. Price vs Age
    axes[1, 2].scatter(df['age_years'], df['price'], alpha=0.6, color='mediumpurple')
    axes[1, 2].set_title('Price vs House Age')
    axes[1, 2].set_xlabel('Age (Years)')
    axes[1, 2].set_ylabel('Price ($)')
    
    plt.tight_layout()
    plt.show()
    
    print("Visualizations displayed!")

def prepare_features(df):
    """Prepare features for training"""
    print("\nPreparing features for training...")
    
    # Define features and target
    feature_columns = ['bedrooms', 'bathrooms', 'sqft', 'location_score', 'age_years', 'garage']
    X = df[feature_columns]
    y = df['price']
    
    print(f"Features: {feature_columns}")
    print(f"Target: price")
    print(f"Feature matrix shape: {X.shape}")
    print(f"Target vector shape: {y.shape}")
    
    return X, y

def train_model(X, y):
    """Train the linear regression model"""
    print("\n=== Training Model ===")
    
    # Split the data
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    print(f"Training set size: {X_train.shape[0]} samples")
    print(f"Test set size: {X_test.shape[0]} samples")
    
    # Scale the features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # Train the model
    model = LinearRegression()
    model.fit(X_train_scaled, y_train)
    
    # Make predictions
    y_train_pred = model.predict(X_train_scaled)
    y_test_pred = model.predict(X_test_scaled)
    
    return model, scaler, X_train, X_test, y_train, y_test, y_train_pred, y_test_pred

def evaluate_model(model, y_train, y_test, y_train_pred, y_test_pred, X_train):
    """Evaluate the model performance"""
    print("\n=== Model Evaluation ===")
    
    # Calculate metrics
    train_mse = mean_squared_error(y_train, y_train_pred)
    test_mse = mean_squared_error(y_test, y_test_pred)
    train_rmse = np.sqrt(train_mse)
    test_rmse = np.sqrt(test_mse)
    train_mae = mean_absolute_error(y_train, y_train_pred)
    test_mae = mean_absolute_error(y_test, y_test_pred)
    train_r2 = r2_score(y_train, y_train_pred)
    test_r2 = r2_score(y_test, y_test_pred)
    
    print(f"Training Metrics:")
    print(f"  RMSE: ${train_rmse:,.2f}")
    print(f"  MAE:  ${train_mae:,.2f}")
    print(f"  R²:   {train_r2:.4f}")
    
    print(f"\nTesting Metrics:")
    print(f"  RMSE: ${test_rmse:,.2f}")
    print(f"  MAE:  ${test_mae:,.2f}")
    print(f"  R²:   {test_r2:.4f}")
    
    # Feature importance (coefficients)
    feature_names = ['bedrooms', 'bathrooms', 'sqft', 'location_score', 'age_years', 'garage']
    coefficients = model.coef_
    
    print(f"\nFeature Importance (Coefficients):")
    for feature, coef in zip(feature_names, coefficients):
        print(f"  {feature}: {coef:,.2f}")
    
    return train_rmse, test_rmse, test_r2

def visualize_predictions(y_test, y_test_pred, test_rmse, test_r2):
    """Visualize model predictions"""
    print("\nCreating prediction visualizations...")
    
    fig, axes = plt.subplots(1, 2, figsize=(15, 6))
    fig.suptitle('Model Performance Visualization', fontsize=16, fontweight='bold')
    
    # 1. Actual vs Predicted scatter plot
    axes[0].scatter(y_test, y_test_pred, alpha=0.6, color='blue')
    axes[0].plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--', lw=2)
    axes[0].set_xlabel('Actual Price ($)')
    axes[0].set_ylabel('Predicted Price ($)')
    axes[0].set_title(f'Actual vs Predicted Prices\nR² = {test_r2:.4f}, RMSE = ${test_rmse:,.0f}')
    axes[0].grid(True, alpha=0.3)
    
    # 2. Residuals plot
    residuals = y_test - y_test_pred
    axes[1].scatter(y_test_pred, residuals, alpha=0.6, color='green')
    axes[1].axhline(y=0, color='r', linestyle='--')
    axes[1].set_xlabel('Predicted Price ($)')
    axes[1].set_ylabel('Residuals ($)')
    axes[1].set_title('Residuals Plot')
    axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.show()

def save_model(model, scaler):
    """Save the trained model and scaler"""
    print("\n=== Saving Model ===")
    
    # Create models directory if it doesn't exist
    os.makedirs('models', exist_ok=True)
    
    # Save model and scaler
    model_path = os.path.join('models', 'house_price_model.joblib')
    scaler_path = os.path.join('models', 'feature_scaler.joblib')
    
    joblib.dump(model, model_path)
    joblib.dump(scaler, scaler_path)
    
    print(f"Model saved to: {model_path}")
    print(f"Scaler saved to: {scaler_path}")

def make_sample_predictions(model, scaler):
    """Make some sample predictions"""
    print("\n=== Sample Predictions ===")
    
    # Sample house features: [bedrooms, bathrooms, sqft, location_score, age_years, garage]
    sample_houses = [
        [3, 2, 1600, 7, 15, 1],  # Average house
        [5, 4, 3000, 9, 5, 2],   # Luxury house
        [2, 1, 900, 4, 25, 0],   # Budget house
        [4, 3, 2200, 8, 10, 2]   # Nice family house
    ]
    
    house_descriptions = [
        "Average house (3br, 2ba, 1600sqft)",
        "Luxury house (5br, 4ba, 3000sqft)",
        "Budget house (2br, 1ba, 900sqft)",
        "Nice family house (4br, 3ba, 2200sqft)"
    ]
    
    for i, (house, desc) in enumerate(zip(sample_houses, house_descriptions)):
        house_scaled = scaler.transform([house])
        prediction = model.predict(house_scaled)[0]
        print(f"{i+1}. {desc}: ${prediction:,.0f}")

def main():
    """Main training pipeline"""
    print("🏠 House Price Prediction Model Training")
    print("=" * 50)
    
    try:
        # Load and explore data
        df = load_data()
        df = explore_data(df)
        
        # Visualize data
        visualize_data(df)
        
        # Prepare features
        X, y = prepare_features(df)
        
        # Train model
        model, scaler, X_train, X_test, y_train, y_test, y_train_pred, y_test_pred = train_model(X, y)
        
        # Evaluate model
        train_rmse, test_rmse, test_r2 = evaluate_model(model, y_train, y_test, y_train_pred, y_test_pred, X_train)
        
        # Visualize predictions
        visualize_predictions(y_test, y_test_pred, test_rmse, test_r2)
        
        # Save model
        save_model(model, scaler)
        
        # Make sample predictions
        make_sample_predictions(model, scaler)
        
        print("\n🎉 Training completed successfully!")
        print(f"📊 Model Performance: R² = {test_r2:.4f}, RMSE = ${test_rmse:,.0f}")
        
    except Exception as e:
        print(f"❌ Error during training: {str(e)}")
        raise

if __name__ == "__main__":
    main()
