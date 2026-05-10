# ================== IMPORT ==================
import pickle
import numpy as np

# ================== LOAD MODEL ==================

# ================== TEST PROTEIN ==================
test_protein = "PQTQLPPAYTNSFTRGVYYPDKVFRSSVLHSTQDLFLPFF"

# ================== SLIDING WINDOW ==================
def sliding_window(sequence, window_size=10):
    peptides = []
    for i in range(len(sequence) - window_size + 1):
        peptides.append(sequence[i:i+window_size])
    return peptides

peptides = sliding_window(test_protein, window_size=10)

# ================== AAC ==================
amino_acids = list("ACDEFGHIKLMNPQRSTVWY")

def compute_aac(seq):
    length = len(seq)
    return [seq.count(aa)/length for aa in amino_acids]

X_real = np.array([compute_aac(p) for p in peptides])

# ================== SCALING ==================
X_real = scaler.transform(X_real)

# ================== PREDICTION ==================
probs = model.predict_proba(X_real)[:,1]

threshold = 0.5
predicted_epitopes = []

for pep, prob in zip(peptides, probs):
    if prob >= threshold:
        predicted_epitopes.append((pep, prob))

# ================== OUTPUT ==================
print("Predicted Epitopes:")
for ep, score in predicted_epitopes:
    print(ep, round(score, 3))