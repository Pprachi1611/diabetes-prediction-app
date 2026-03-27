# main.py
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix
import tkinter as tk
from tkinter import ttk, messagebox
import matplotlib.pyplot as plt
import seaborn as sns


data = pd.read_csv("diabetes.csv")
for col in ['Glucose','BloodPressure','SkinThickness','Insulin','BMI']:
    data[col] = data[col].replace(0, data[col].median())

X = data.drop("Outcome", axis=1)
y = data["Outcome"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)

y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)
cm = confusion_matrix(y_test, y_pred)

print(f"Model Accuracy: {accuracy*100:.2f} %")
print("Confusion Matrix:\n", cm)


def calculate_risk(prob):
    if prob < 0.10: return "Very Low Risk ", "green"
    elif prob < 0.30: return "Low Risk ", "green"
    elif prob < 0.60: return "Moderate Risk ", "orange"
    elif prob < 0.85: return "High Risk ", "red"
    else: return "Very High Risk ", "red"

def predict_diabetes(user_input):
    input_array = np.array(user_input).reshape(1, -1)
    input_array = scaler.transform(input_array)
    probability = model.predict_proba(input_array)[0][1]
    risk_level, color = calculate_risk(probability)
    return probability*100, risk_level, color

def save_history(user_input, probability, risk_level):
    df = pd.DataFrame([user_input + [probability, risk_level]],
                      columns=list(X.columns)+["Probability","RiskLevel"])
    try:
        history = pd.read_csv("user_history.csv")
        history = pd.concat([history, df], ignore_index=True)
    except FileNotFoundError:
        history = df
    history.to_csv("user_history.csv", index=False)

def on_predict():
    try:
        user_data = [int(e1.get()), int(e2.get()), int(e3.get()), int(e4.get()),
                     int(e5.get()), float(e6.get()), float(e7.get()), int(e8.get())]

        if not 0 <= user_data[6] <= 2.5:
            messagebox.showerror("Input Error","DPF must be 0.0 – 2.5")
            return

        prob, risk, color = predict_diabetes(user_data)
        save_history(user_data, prob, risk)

        # Show results in label
        result_label.config(text=f"Probability: {prob:.2f}%\nRisk Level: {risk}", fg=color)
    except ValueError:
        messagebox.showerror("Input Error","Enter valid numeric values")

def clear_inputs():
    for entry in [e1,e2,e3,e4,e5,e6,e7,e8]:
        entry.delete(0, tk.END)
    result_label.config(text="")

def view_history():
    try:
        history = pd.read_csv("user_history.csv")
    except FileNotFoundError:
        messagebox.showinfo("History","No past predictions found.")
        return

    hist_window = tk.Toplevel(root)
    hist_window.title("Prediction History")
    hist_window.geometry("700x300")

    tree = ttk.Treeview(hist_window, columns=list(history.columns), show='headings')
    tree.pack(fill=tk.BOTH, expand=True)

    for col in history.columns:
        tree.heading(col, text=col)
        tree.column(col, width=90, anchor='center')

    for _, row in history.iterrows():
        tree.insert("", tk.END, values=list(row))

def show_confusion_matrix():
    
    fig, ax = plt.subplots(figsize=(4,3))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title("Confusion Matrix")
    plt.show()


root = tk.Tk()
root.title("Diabetes Prediction App")
root.geometry("400x500")

labels = ["Pregnancies","Glucose","Blood Pressure","Skin Thickness",
          "Insulin","BMI","Diabetes Pedigree Function (0-2.5)","Age"]
entries = []

for i, text in enumerate(labels):
    tk.Label(root, text=text).grid(row=i, column=0, sticky='w', padx=10, pady=5)
    ent = tk.Entry(root); ent.grid(row=i, column=1, padx=10, pady=5)
    entries.append(ent)

e1,e2,e3,e4,e5,e6,e7,e8 = entries


tk.Button(root, text="Predict", command=on_predict, bg="lightgreen").grid(row=8, column=0, pady=10, padx=10)
tk.Button(root, text="Clear Inputs", command=clear_inputs, bg="lightblue").grid(row=8, column=1, pady=10)
tk.Button(root, text="View History", command=view_history, bg="orange").grid(row=9, column=0, columnspan=2, pady=10)
tk.Button(root, text="Show Confusion Matrix", command=show_confusion_matrix, bg="purple", fg="white").grid(row=10,column=0,columnspan=2,pady=5)


result_label = tk.Label(root, text="", font=("Helvetica",14), justify="center")
result_label.grid(row=11, column=0, columnspan=2, pady=20)

root.mainloop()
