import matplotlib.pyplot as plt
import numpy as np

# ==================================
# RESULTS FROM YOUR EVALUATIONS
# (edit later if needed)
# ==================================

models = [
    "CNN+LSTM",
    "CNN+Transformer",
    "CNN+BiLSTM+Transformer",
    "CNN+Conformer"
]

# ---------- FakeAVCeleb ----------
fakeavceleb_accuracy = [
    0.6651,
    0.9803,
    0.99908,
    0.99965
]

fakeavceleb_f1 = [
    0.6623,
    0.9818,
    0.99915,
    0.99967
]

# ---------- ASVspoof ----------
asvspoof_accuracy = [
    0.90,
    0.9001,
    0.97075,
    0.9290
]

asvspoof_f1 = [
    0.9473,
    0.9473,
    0.95075,
    0.9613
]

# ---------- Fake-or-Real ----------
fake_real_accuracy = [
    0.9651,
    0.9731,
    0.9934,
    0.9985
]

fake_real_f1 = [
    0.9639,
    0.9723,
    0.9934,
    0.9985
]

# ==================================
# PLOT FUNCTION
# ==================================

def plot_comparison(title, accuracy, f1):

    x = np.arange(len(models))
    width = 0.35

    plt.figure(figsize=(10,6))

    plt.bar(x - width/2, accuracy, width, label="Accuracy")
    plt.bar(x + width/2, f1, width, label="F1 Score")

    plt.xticks(x, models, rotation=20)
    plt.ylabel("Score")
    plt.title(title)
    plt.legend()
    plt.tight_layout()

    plt.show()

# ==================================
# DRAW GRAPHS
# ==================================

plot_comparison("FakeAVCeleb Results", fakeavceleb_accuracy, fakeavceleb_f1)

plot_comparison("ASVspoof Results", asvspoof_accuracy, asvspoof_f1)

plot_comparison("Fake-or-Real Results", fake_real_accuracy, fake_real_f1)
