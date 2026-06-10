import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import accuracy_score
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.cluster import KMeans
from .dataset import load_parking_data

# ==========================================
# ML METHOD BLOCKS
# ==========================================

# --- LOGISTIC REGRESSION ---
class LogisticModel:
    def __init__(self):
        self.model = LogisticRegression()
    def train(self, X_train, y_train):
        self.model.fit(X_train, y_train)
    def predict(self, features):
        return self.model.predict(features)[0]
    def predict_proba(self, features):
        return self.model.predict_proba(features)[0]

# --- K-NEAREST NEIGHBORS (KNN) ---
class KNNModel:
    def __init__(self, n_neighbors=5):
        self.model = KNeighborsClassifier(n_neighbors=n_neighbors)
    def train(self, X_train, y_train):
        self.model.fit(X_train, y_train)
    def predict(self, features):
        return self.model.predict(features)[0]
    def predict_proba(self, features):
        return self.model.predict_proba(features)[0]

# --- RANDOM FOREST ---
class RandomForestModel:
    def __init__(self, n_estimators=50, max_depth=5):
        self.model = RandomForestClassifier(n_estimators=n_estimators, max_depth=max_depth, random_state=42)
    def train(self, X_train, y_train):
        self.model.fit(X_train, y_train)
    def predict(self, features):
        return self.model.predict(features)[0]
    def predict_proba(self, features):
        return self.model.predict_proba(features)[0]

# --- ARTIFICIAL NEURAL NETWORK (ANN) ---
class ANNModel:
    def __init__(self):
        self.model = MLPClassifier(hidden_layer_sizes=(10, 10), max_iter=500, random_state=42)
    def train(self, X_train, y_train):
        self.model.fit(X_train, y_train)
    def predict(self, features):
        return self.model.predict(features)[0]
    def predict_proba(self, features):
        return self.model.predict_proba(features)[0]

# --- SUPPORT VECTOR MACHINE (SVM) ---
class SVMModel:
    def __init__(self, kernel='rbf', C=1, gamma=0.1):
        self.model = SVC(kernel=kernel, C=C, gamma=gamma, probability=True)
    def train(self, X_train, y_train):
        self.model.fit(X_train, y_train)
    def predict(self, features):
        return self.model.predict(features)[0]
    def predict_proba(self, features):
        return self.model.predict_proba(features)[0]

# --- DECISION TREE ---
class DecisionTreeModel:
    def __init__(self, max_depth=5):
        self.model = DecisionTreeClassifier(max_depth=max_depth, random_state=42)
    def train(self, X_train, y_train):
        self.model.fit(X_train, y_train)
    def predict(self, features):
        return self.model.predict(features)[0]
    def predict_proba(self, features):
        return self.model.predict_proba(features)[0]

# --- K-MEANS CLUSTERING ---
class KMeansModel:
    def __init__(self, n_clusters=3):
        self.model = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    def train(self, X):
        self.model.fit(X)
    def predict(self, features):
        return self.model.predict(features)[0]
    def get_labels(self):
        return self.model.labels_

# ==========================================
# MAIN COORDINATOR CLASS
# ==========================================

class ParkingMLModels:
    def __init__(self):
        self.models = {
            "logistic": LogisticModel(),
            "knn": KNNModel(),
            "random_forest": RandomForestModel(),
            "ann": ANNModel(),
            "svm": SVMModel(),
            "decision_tree": DecisionTreeModel()
        }
        self.clustering_model = KMeansModel()
        self.accuracies = {}
        self.is_trained = False
        self.scaler = StandardScaler()
        self.label_encoder = LabelEncoder()
        
    def train_models(self):
        print("Loading historical data from CSV...")
        df = load_parking_data()
        
        X = df[['time_of_day', 'day_of_week', 'occupancy_rate']]
        y = df['is_available']
        
        # Scaling features
        X_scaled = self.scaler.fit_transform(X)
        # Label Encoding target
        y_encoded = self.label_encoder.fit_transform(y)
        
        X_train, X_test, y_train, y_test = train_test_split(X_scaled, y_encoded, test_size=0.2, random_state=42)
        
        print("Training classification models...")
        for name, model_obj in self.models.items():
            model_obj.train(X_train, y_train)
            # Prediction on test set for accuracy
            y_pred = [model_obj.predict([row]) for row in X_test]
            acc = accuracy_score(y_test, y_pred)
            self.accuracies[name] = acc
            print(f" - {name.replace('_', ' ').upper()} trained (Accuracy: {acc:.2f})")
            
        print("Training clustering model (K-Means)...")
        self.clustering_model.train(X_scaled)
        
        self.is_trained = True
        return self.accuracies

    def predict_availability(self, time_of_day, day_of_week, occupancy_rate, model_name="random_forest"):
        if not self.is_trained:
            self.train_models()
            
        if model_name == "kmeans":
            features = self.scaler.transform([[time_of_day, day_of_week, occupancy_rate]])
            cluster = self.clustering_model.predict(features)
            return {
                "model": "kmeans",
                "cluster": int(cluster)
            }

        model_obj = self.models.get(model_name)
        if not model_obj:
            return None
            
        features = self.scaler.transform([[time_of_day, day_of_week, occupancy_rate]])
        prob = model_obj.predict_proba(features) 
        prediction = model_obj.predict(features)
        
        return {
            "model": model_name,
            "prediction": int(prediction),
            "probability_available": float(prob[1])
        }
