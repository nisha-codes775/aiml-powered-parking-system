import sys
import os
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

# Add backend to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ml.models import ParkingMLModels
from ml.dataset import load_parking_data

def generate_visualizations():
    print("--- Generating ML Visualizations ---")
    
    # Setup directory for plots
    plots_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(__file__))), 'plots')
    if not os.path.exists(plots_dir):
        os.makedirs(plots_dir)
        
    ml_manager = ParkingMLModels()
    accuracies = ml_manager.train_models()
    df = load_parking_data()
    
    # 1. Model Accuracy Comparison (Bar Chart)
    plt.figure(figsize=(10, 6))
    names = list(accuracies.keys())
    values = list(accuracies.values())
    
    colors = ['#4f46e5', '#10b981', '#f59e0b', '#ef4444', '#8b5cf6', '#06b6d4']
    plt.bar([n.replace('_', ' ').upper() for n in names], values, color=colors[:len(names)])
    plt.ylim(0, 1.0)
    plt.ylabel('Accuracy Score')
    plt.title('ML Model Performance Comparison')
    for i, v in enumerate(values):
        plt.text(i, v + 0.02, f"{v:.2f}", ha='center', fontweight='bold')
    
    acc_path = os.path.join(plots_dir, 'model_accuracy_comparison.png')
    plt.savefig(acc_path)
    print(f"Saved: {acc_path}")
    plt.close()

    # Prepare data for remaining plots
    X = df[['time_of_day', 'day_of_week', 'occupancy_rate']]
    y = df['is_available']


    # 3. K-Means Elbow Method
    print("Generating Elbow Method plot...")
    X_scaled_all = ml_manager.scaler.transform(X)
    wcss = []
    max_clusters = 10
    for i in range(1, max_clusters + 1):
        kmeans = KMeans(n_clusters=i, n_init=10, random_state=42)
        kmeans.fit(X_scaled_all[:1000]) # Use subset for speed
        wcss.append(kmeans.inertia_)
        
    plt.figure(figsize=(10, 6))
    plt.plot(range(1, max_clusters + 1), wcss, marker='o', linestyle='--', color='red')
    plt.xlabel('Number of Clusters')
    plt.ylabel('WCSS (Inertia)')
    plt.title('K-Means Elbow Method')
    plt.grid(True)
    
    elbow_path = os.path.join(plots_dir, 'kmeans_elbow_method.png')
    plt.savefig(elbow_path)
    print(f"Saved: {elbow_path}")
    plt.close()

    # 4. Random Forest Feature Importance
    rf_model = ml_manager.models['random_forest'].model
    importances = rf_model.feature_importances_
    features = ['Time of Day', 'Day of Week', 'Occupancy Rate']
    
    plt.figure(figsize=(10, 6))
    plt.barh(features, importances, color='#3b82f6')
    plt.xlabel('Importance Score')
    plt.title('Random Forest Feature Importance')
    
    feat_path = os.path.join(plots_dir, 'feature_importance.png')
    plt.savefig(feat_path)
    print(f"Saved: {feat_path}")
    plt.close()

    print("\nAll visualizations generated successfully in the 'plots/' directory!")

if __name__ == "__main__":
    generate_visualizations()
