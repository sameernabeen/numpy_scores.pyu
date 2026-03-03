import numpy as np

# -------------------------------
# Task 1 — Generate and Inspect
# -------------------------------

np.random.seed(42)

# Generate scores (5 students, 4 subjects)
scores = np.random.randint(50, 101, size=(5, 4))

print("Scores:\n", scores)

# 1. Score of 3rd student in 2nd subject
print("\n3rd student, 2nd subject:", scores[2, 1])

# 2. All scores of last 2 students
print("\nLast 2 students:\n", scores[-2:])

# 3. First 3 students, subjects 2 and 3 only
print("\nFirst 3 students, subjects 2 & 3:\n", scores[:3, 1:3])


# -------------------------------
# Task 2 — Broadcasting
# -------------------------------

# Column-wise mean (per subject)
column_mean = np.round(scores.mean(axis=0), 2)
print("\nColumn-wise mean:", column_mean)

# Add curve using broadcasting
curve = np.array([5, 3, 7, 2])
curved_scores = np.clip(scores + curve, 0, 100)

print("\nCurved Scores:\n", curved_scores)

# Row-wise max (best subject per student)
row_max = curved_scores.max(axis=1)
print("\nBest score per student:", row_max)


# -------------------------------
# Task 3 — Normalize and Identify
# -------------------------------

# Min and max per row
row_min = curved_scores.min(axis=1, keepdims=True)
row_max = curved_scores.max(axis=1, keepdims=True)

# Min-Max normalization per row
normalized = (curved_scores - row_min) / (row_max - row_min)

print("\nNormalized Scores:\n", normalized)

# Index of highest value in entire normalized array
max_index = np.unravel_index(np.argmax(normalized), normalized.shape)
print("\nHighest normalized score at (student, subject):", max_index)

# All curved scores strictly above 90
above_90 = curved_scores[curved_scores > 90]
print("\nScores above 90:", above_90)