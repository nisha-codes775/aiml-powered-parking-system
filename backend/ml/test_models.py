import sys
import os

# Add the backend directory to sys.path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from ml.models import ParkingMLModels

def test_ml_models():
    print("--- Starting ML Model Integration Test ---")
    ml_manager = ParkingMLModels()
    
    # Train models
    print("\n[Step 1] Training Models...")
    try:
        accuracies = ml_manager.train_models()
        print("\nFinal Accuracies:")
        for name, acc in accuracies.items():
            print(f" - {name}: {acc:.4f}")
    except Exception as e:
        print(f"Error during training: {e}")
        return

    # Test predictions
    print("\n[Step 2] Testing Predictions...")
    test_params = {
        "time_of_day": 12,
        "day_of_week": 2,
        "occupancy_rate": 0.5
    }
    
    models_to_test = ["random_forest", "svm", "decision_tree", "ann", "logistic", "knn", "kmeans"]
    
    for model_name in models_to_test:
        try:
            res = ml_manager.predict_availability(
                test_params["time_of_day"],
                test_params["day_of_week"],
                test_params["occupancy_rate"],
                model_name=model_name
            )
            print(f"Model: {model_name} -> Result: {res}")
        except Exception as e:
            print(f"Error testing model {model_name}: {e}")

    print("\n--- Test Complete ---")

if __name__ == "__main__":
    test_ml_models()
