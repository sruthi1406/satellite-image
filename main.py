import os
import cv2
import numpy as np
from tqdm import tqdm
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.multioutput import MultiOutputRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score, accuracy_score
import joblib

# === Classes and Paths ===
CLASSES = ['cloud', 'land', 'water']
DATA_DIR = "C:/Users/Administrator/Desktop/satellite image/cubesatdataset" # Modify as per your folder

# === Feature Extraction ===
def extract_features(image_path):
    image = cv2.imread(image_path)
    image = cv2.resize(image, (128, 128))
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    r_mean, g_mean, b_mean = cv2.mean(image)[:3]
    r_std, g_std, b_std = np.std(image[:,:,2]), np.std(image[:,:,1]), np.std(image[:,:,0])
    h_mean, s_mean, v_mean = cv2.mean(hsv)[:3]
    h_std, s_std, v_std = np.std(hsv[:,:,0]), np.std(hsv[:,:,1]), np.std(hsv[:,:,2])
    lap_var = cv2.Laplacian(gray, cv2.CV_64F).var()

    return [r_mean, g_mean, b_mean, r_std, g_std, b_std,
            h_mean, s_mean, v_mean, h_std, s_std, v_std,
            lap_var]

# === Load Dataset ===
def load_dataset():
    features = []
    labels = []
    class_labels = []

    for i, label in enumerate(CLASSES):
        class_path = os.path.join(DATA_DIR, label)
        for img_file in tqdm(os.listdir(class_path), desc=f"Loading {label}"):
            img_path = os.path.join(class_path, img_file)
            try:
                feats = extract_features(img_path)
                one_hot = [0] * len(CLASSES)
                one_hot[i] = 1
                features.append(feats)
                labels.append(one_hot)
                class_labels.append(i)  # for classification accuracy
            except Exception as e:
                print(f"Error reading {img_path}: {e}")
    
    return np.array(features), np.array(labels), np.array(class_labels)

# === Train & Evaluate Model ===
def train_model(X, y, y_class):
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # Split into train & test
    X_train, X_test, y_train, y_test, y_class_train, y_class_test = train_test_split(
        X_scaled, y, y_class, test_size=0.2, random_state=42)

    model = MultiOutputRegressor(RandomForestRegressor(n_estimators=100, random_state=42))
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    mse = mean_squared_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)

    # Classification accuracy by predicting dominant class
    pred_class = np.argmax(y_pred, axis=1)
    acc = accuracy_score(y_class_test, pred_class)

    print(f"\n✅ Model Evaluation:")
    print(f" - Mean Squared Error (MSE): {mse:.4f}")
    print(f" - R² Score: {r2:.4f} (closer to 1 is better)")
    print(f" - Classification Accuracy (dominant class): {acc * 100:.2f}%")

    return model, scaler

# === Run Script ===
if __name__ == "__main__":
    print("📥 Loading data...")
    X, y, y_class = load_dataset()

    print("\n🚀 Training model...")
    model, scaler = train_model(X, y, y_class)

    joblib.dump(model, "model.pkl")
    joblib.dump(scaler, "scaler.pkl")
    print("\n✅ Model and scaler saved.")
