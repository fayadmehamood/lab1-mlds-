import os
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
from sklearn.model_selection import train_test_split
from sklearn.utils import shuffle
def load_and_verify():
    paths = {
        "Car": r"C:\Users\fayad\Downloads\Lab-1\transport\cars",
        "Bike": r"C:\Users\fayad\Downloads\Lab-1\transport\bike"
    }
    try:
        num_to_display = int(input("Enter number of images to display for each class: "))
    except ValueError:
        print("Invalid input. Defaulting to 5.")
        num_to_display = 5

    X, Y = [], []
    num_px = 64 
    fig, axes = plt.subplots(2, num_to_display, figsize=(num_to_display * 2.5, 6))
    fig.suptitle(f"Verification: {num_to_display} Images per class (Fixed size: {num_px}x{num_px})")

    for row, (class_name, directory) in enumerate(paths.items()):
        label = 1 if class_name == "Car" else 0
        all_files = [f for f in os.listdir(directory) if f.lower().endswith('.bmp')]
        for i in range(num_to_display):
            img_path = os.path.join(directory, all_files[i])
            img_view = Image.open(img_path).convert('RGB').resize((num_px, num_px))
            ax = axes[row, i] if num_to_display > 1 else axes[row]
            ax.imshow(img_view)
            ax.set_title(f"{class_name} {i+1}")
            ax.axis('on')
        for filename in all_files:
            try:
                img_path = os.path.join(directory, filename)
                img = Image.open(img_path).convert('RGB').resize((num_px, num_px))
                X.append(np.array(img).flatten() / 255.0) 
                Y.append(label)
            except:
                continue
    plt.tight_layout()
    plt.show()
    X, Y = np.array(X), np.array(Y).reshape(-1, 1)
    print(f"Total images loaded: {len(X)}")
    X_train, X_test, Y_train, Y_test = train_test_split(X, Y, test_size=0.2, random_state=42, shuffle=True)
    print(f"Data split into {len(X_train)} training and {len(X_test)} testing samples.")
    return X_train, X_test, Y_train, Y_test
def sigmoid(z):
    return 1 / (1 + np.exp(-z))
def propagate(w, b, X, Y):
    m = X.shape[1]
    A = sigmoid(np.dot(w.T, X) + b)
    cost = -1/m * np.sum(Y * np.log(A + 1e-15) + (1 - Y) * np.log(1 - A + 1e-15))
    dw = 1/m * np.dot(X, (A - Y).T)
    db = 1/m * np.sum(A - Y)
    return dw, db, cost
def train_model(X_train, Y_train, X_test, Y_test, iterations=2000, lr=0.005):
    X_tr, X_ts = X_train.T, X_test.T
    Y_tr, Y_ts = Y_train.T, Y_test.T
    w = np.zeros((X_tr.shape[0], 1))
    b = 0.0
    costs = []

    print("\nStarting Training...")
    for i in range(iterations):
        dw, db, cost = propagate(w, b, X_tr, Y_tr)
        w -= lr * dw
        b -= lr * db
        if i % 100 == 0:
            costs.append(cost)
            print(f"Iteration {i}: Cost {cost:.4f}")
    train_pred = (sigmoid(np.dot(w.T, X_tr) + b) > 0.5).astype(int)
    test_pred = (sigmoid(np.dot(w.T, X_ts) + b) > 0.5).astype(int)
    train_acc = (1 - np.mean(np.abs(train_pred - Y_tr))) * 100
    test_acc = (1 - np.mean(np.abs(test_pred - Y_ts))) * 100
    return costs, train_acc, test_acc
try:
    X_train, X_test, Y_train, Y_test = load_and_verify()
    costs, train_acc, test_acc = train_model(X_train, Y_train, X_test, Y_test)
    print(f"Final Training Accuracy: {train_acc:.2f}%")
    print(f"Final Testing Accuracy: {test_acc:.2f}%")
    plt.plot(costs, color='red', marker='x')
    plt.title("Model Learning Curve (Cost vs Iterations)")
    plt.xlabel("Iterations (per hundreds)")
    plt.ylabel("Cost Value")
    plt.grid(True)
    plt.show()

except Exception as e:
    print(f"An error occurred: {e}")
