# -*- coding: utf-8 -*-
"""
Created on Mon Aug  3 14:47:52 2026

@author: Kamyar
"""

   
######## All Datasets #######    
    
    
import random
import numpy as np
from scipy.spatial.distance import pdist
from sklearn.datasets import load_iris
from sklearn.preprocessing import StandardScaler

# ==========================================================
# Real Data  Iris dataset
# ==========================================================

iris = load_iris()
X = iris.data
y_true = iris.target

# Standardization is important because Gaussian distance is used
scaler = StandardScaler()
X = scaler.fit_transform(X)

n_samples = X.shape[0]

n_samples = X.shape[0]

classes, counts = np.unique(y_true, return_counts=True)

# Calculate percentages
percentages = (counts / counts.sum()) * 100

for cls, count, pct in zip(classes, counts, percentages):
    print(f"Class {cls}: {count} ({pct:.2f}%)")
# ==========================================================
# Real Data  WISCONSIN
# ==========================================================

from sklearn.datasets import load_breast_cancer
from sklearn.preprocessing import StandardScaler

wisconsin = load_breast_cancer()

X = wisconsin.data
y_true = wisconsin.target

# Standardization is important because Gaussian distance is used
scaler = StandardScaler()
X = scaler.fit_transform(X)

n_samples = X.shape[0]

classes, counts = np.unique(y_true, return_counts=True)

# Calculate percentages
percentages = (counts / counts.sum()) * 100

for cls, count, pct in zip(classes, counts, percentages):
    print(f"Class {cls}: {count} ({pct:.2f}%)")

# ==========================================================
# Real Data  WINE
# ==========================================================


from sklearn.datasets import load_wine
from sklearn.preprocessing import StandardScaler

wine = load_wine()

X = wine.data
y_true = wine.target

# Standardization is important because Gaussian distance is used
scaler = StandardScaler()
X = scaler.fit_transform(X)

n_samples = X.shape[0]

classes, counts = np.unique(y_true, return_counts=True)

# Calculate percentages
percentages = (counts / counts.sum()) * 100

for cls, count, pct in zip(classes, counts, percentages):
    print(f"Class {cls}: {count} ({pct:.2f}%)")

# ==========================================================
# Real Data  WINEQUALITY-RED
# ==========================================================


from sklearn.datasets import load_wine
from sklearn.preprocessing import StandardScaler

df = pd.read_csv(r"D:\Kahypar\winequality-white.csv", sep=";")
X = df.iloc[:, :-1].values
scaler = StandardScaler()
X = scaler.fit_transform(X)
n_samples = X.shape[0]

y_true = df.iloc[:, -1].values
# ==========================================================
# Real Data  Ionosphere
# ==========================================================
import pandas as pd

df = pd.read_csv("D:\KahyPar\Ionosphere.csv", header=None)
y_true = df.iloc[:, -1].values
X = df.iloc[:, :-1].values

scaler = StandardScaler()
X = scaler.fit_transform(X)
n_samples = X.shape[0]
classes, counts = np.unique(y_true, return_counts=True)

# Calculate percentages
percentages = (counts / counts.sum()) * 100

for cls, count, pct in zip(classes, counts, percentages):
    print(f"Class {cls}: {count} ({pct:.2f}%)")




# ==========================================================
# Real Data  Diabetes
# ==========================================================
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler

df = pd.read_csv(r"D:\KahyPar\diabetes.csv")

y_true = df.iloc[:, -1].values
X = df.iloc[:, :-1].values

scaler = StandardScaler()
X = scaler.fit_transform(X)
n_samples = X.shape[0]

classes, counts = np.unique(y_true, return_counts=True)
percentages = (counts / counts.sum()) * 100

for cls, count, pct in zip(classes, counts, percentages):
    print(f"Class {cls}: {count} ({pct:.2f}%)")
# ==========================================================
# Real Data  Sonar
# ==========================================================

import pandas as pd

df = pd.read_csv("D:\\DataS Projects\\DataS\\Asghari data\\sonar.csv", header=None)
X = df.iloc[:, :-1].values
scaler = StandardScaler()
X = scaler.fit_transform(X)
n_samples = X.shape[0]

y_true = df.iloc[:, -1].values
classes, counts = np.unique(y_true, return_counts=True)
percentages = (counts / counts.sum()) * 100

for cls, count, pct in zip(classes, counts, percentages):
    print(f"Class {cls}: {count} ({pct:.2f}%)")
# ==========================================================
# Real Data  ECOLI
# ==========================================================

df = pd.read_csv(r"D:\KahyPar\ecoli.csv", header=None, sep=r'\s+')

# Ecoli format: col 0 = sequence name (string), cols 1-7 = features, col -1 = class label (string)
X = df.iloc[:, 1:-1].values.astype(np.float64)   # drop name column AND label column
y_labels = df.iloc[:, -1].values                  # class label strings, e.g. 'cp', 'im', 'pp'...

scaler = StandardScaler()
X = scaler.fit_transform(X)
n_samples = X.shape[0]

# convert string labels to numeric for ARI/NMI
from sklearn.preprocessing import LabelEncoder
y_true = LabelEncoder().fit_transform(y_labels)

classes, counts = np.unique(y_true, return_counts=True)

# Calculate percentages
percentages = (counts / counts.sum()) * 100

for cls, count, pct in zip(classes, counts, percentages):
    print(f"Class {cls}: {count} ({pct:.2f}%)")


# ==========================================================
# Real Data  LIVER
# ==========================================================
import pandas as pd


import pandas as pd

# Direct UCI raw data URL
url = "https://archive.ics.uci.edu/ml/machine-learning-databases/00225/Indian%20Liver%20Patient%20Dataset%20(ILPD).csv"

# Column names matching the 10 features + target
column_names = [
    "Age", "Gender", "Total_Bilirubin", "Direct_Bilirubin", 
    "Alkphos", "Spt", "Sgot", "Total_Proteins", 
    "Albumin", "A_G_Ratio", "Target"
]

# Read CSV (dataset has no header row)
df = pd.read_csv(url, header=None, names=column_names)
df["Gender"] = df["Gender"].map({"Male": 0, "Female": 1})

# Separate features (X) and target (y)
X = df.drop(columns=["Target"])
y_true = df["Target"]
scaler = StandardScaler()
X = scaler.fit_transform(X)
n_samples = X.shape[0]

classes, counts = np.unique(y_true, return_counts=True)

# Calculate percentages
percentages = (counts / counts.sum()) * 100

for cls, count, pct in zip(classes, counts, percentages):
    print(f"Class {cls}: {count} ({pct:.2f}%)")




# ==========================================================
# Real Data  Yeast
# ==========================================================


import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, LabelEncoder

df = pd.read_csv(r"D:\KahyPar\yeast.xls", sep=",")   # header row is real, so no header=None
y_labels = df["name"].values                    # e.g. 'MIT', 'NUC', 'CYT', ...
X = df.drop(columns=["name"]).values.astype(np.float64)

y_true = LabelEncoder().fit_transform(y_labels)  # convert strings to integer labels

scaler = StandardScaler()
X = scaler.fit_transform(X)
n_samples = X.shape[0]
classes, counts = np.unique(y_true, return_counts=True)

# Calculate percentages
percentages = (counts / counts.sum()) * 100

for cls, count, pct in zip(classes, counts, percentages):
    print(f"Class {cls}: {count} ({pct:.2f}%)")

# ==========================================================
# Real Data  CTG 3-class
# ==========================================================
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, LabelEncoder

# 1. Read the sheet and drop the empty top header row
df = pd.read_excel(r"D:\KahyPar\CTG.xls", sheet_name="Raw Data")
df = df.dropna(subset=["FileName"]).reset_index(drop=True)

# 2. Define target and non-predictive metadata columns
target_col = "NSP"  # 1: Normal, 2: Suspect, 3: Pathological
metadata_cols = ["FileName", "Date", "SegFile", "b", "e", "CLASS"]

# 3. Separate target y_true
y_true = df[target_col].astype(int)

# 4. Separate feature matrix X
X = df.drop(columns=metadata_cols + [target_col])
n_samples = X.shape[0]
classes, counts = np.unique(y_true, return_counts=True)

# Calculate percentages
percentages = (counts / counts.sum()) * 100

for cls, count, pct in zip(classes, counts, percentages):
    print(f"Class {cls}: {count} ({pct:.2f}%)")

# ==========================================================
# Real Data  CTG 10-class
# ==========================================================

import pandas as pd

# 1. Read the sheet and drop the empty top header row
df = pd.read_excel(r"D:\KahyPar\CTG.xls", sheet_name="Raw Data")
df = df.dropna(subset=["FileName"]).reset_index(drop=True)

# 2. Define target and non-predictive metadata columns
target_col = "CLASS"  # 10-class target (Morphological patterns 1 to 10)
metadata_cols = ["FileName", "Date", "SegFile", "b", "e", "NSP"]

# 3. Separate target y_true
y_true = df[target_col].astype(int)

# 4. Separate feature matrix X
X = df.drop(columns=metadata_cols + [target_col])
n_samples = X.shape[0]

# ==========================================================
# Real Data  Australian Credit Approval
# ==========================================================


# ==========================================================
# Real Data  German Credit Data
# ==========================================================
#!pip install ucimlrepo
import pandas as pd
from ucimlrepo import fetch_ucirepo 
from sklearn.preprocessing import LabelEncoder

# Fetch Statlog (German Credit Data) ID 144
german_credit = fetch_ucirepo(id=144) 

# Load as pandas DataFrames
X = german_credit.data.features   # 1000 samples x 24 numeric features
y_true = german_credit.data.targets    # 2 classes (1: Good, 2: Bad)

y_true = np.ravel(y_true)

X_numeric = X.copy()

# Automatically encode all non-numeric (string/object) columns
for col in X_numeric.select_dtypes(include=['object', 'category']).columns:
    le = LabelEncoder()
    X_numeric[col] = le.fit_transform(X_numeric[col].astype(str))



scaler = StandardScaler()
X = scaler.fit_transform(X_numeric)
n_samples = X.shape[0]
classes, counts = np.unique(y_true, return_counts=True)

# Calculate percentages
percentages = (counts / counts.sum()) * 100

for cls, count, pct in zip(classes, counts, percentages):
    print(f"Class {cls}: {count} ({pct:.2f}%)")



# ==========================================================
# Real Data  Parkinson dataset: class imbalance Class 0: 24.62% (48 samples)
#                                               Class 1: 75.38% (147 samples)
# ==========================================================
import pandas as pd


df = pd.read_csv(r"D:\KahyPar\parkinsons.data")
# 2. Extract ground-truth labels (y_true)
y_true = df['status'].values

# 3. Build feature matrix X (drop non-feature identifier and ground truth)
X_raw = df.drop(columns=['name', 'status']).values

# 4. Standardize features (CRITICAL for Parkinson's due to frequency vs ratio scale differences)
scaler = StandardScaler()
X = scaler.fit_transform(X_raw)

# 5. Metadata for your GA and Spectral Hypergraph Pipeline
n_samples, n_features = X.shape
target_k = len(np.unique(y_true))  # 2 classes (0 and 1)

print(f"Feature Matrix X Shape : {X.shape}")      # (195, 22)
print(f"Ground Truth y_true Shape: {y_true.shape}") # (195,)
print(f"Target Clusters (k)     : {target_k}")      # 2
classes, counts = np.unique(y_true, return_counts=True)

# Calculate percentages
percentages = (counts / counts.sum()) * 100

for cls, count, pct in zip(classes, counts, percentages):
    print(f"Class {cls}: {count} ({pct:.2f}%)")




# ==========================================================
# Real Data  Zoo dataset: 
#                                              
# ==========================================================

import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler

# 1. Define explicit UCI Zoo column names
column_names = [
    'animal_name', 'hair', 'feathers', 'eggs', 'milk', 'airborne', 
    'aquatic', 'predator', 'toothed', 'backbone', 'breathes', 
    'venomous', 'fins', 'legs', 'tail', 'domestic', 'catsize', 'class_type'
]

# 2. Read CSV with header=None and names=column_names
df = pd.read_csv(r"D:\KahyPar\zoo.data", header=None, names=column_names)

# 3. Extract ground truth y_true (class_type: 1 to 7)
y_true = df['class_type'].values

# 4. Drop identifier ('animal_name') and label ('class_type') to build X
X_raw = df.drop(columns=['animal_name', 'class_type']).values

# 5. Scale features
scaler = StandardScaler()
X = scaler.fit_transform(X_raw)

n_samples, n_features = X.shape
target_k = len(np.unique(y_true))  # 7 classes for Zoo dataset

print(f"Feature Matrix X Shape : {X.shape}")        # Output: (101, 16)
print(f"Ground Truth y_true Shape: {y_true.shape}")   # Output: (101,)
print(f"Target Clusters (k)     : {target_k}")        # Output: 7
classes, counts = np.unique(y_true, return_counts=True)

# Calculate percentages
percentages = (counts / counts.sum()) * 100

for cls, count, pct in zip(classes, counts, percentages):
    print(f"Class {cls}: {count} ({pct:.2f}%)")

classes, counts = np.unique(y_true, return_counts=True)

# Calculate percentages
percentages = (counts / counts.sum()) * 100

for cls, count, pct in zip(classes, counts, percentages):
    print(f"Class {cls}: {count} ({pct:.2f}%)")

###########################################
####  Glass Identification
###########################################

import pandas as pd

url = "https://archive.ics.uci.edu/ml/machine-learning-databases/glass/glass.data"

# Column schema according to UCI metadata
columns = ['Id', 'RI', 'Na', 'Mg', 'Al', 'Si', 'K', 'Ca', 'Ba', 'Fe', 'Type']
df = pd.read_csv(url, names=columns)

# Drop 'Id' and separate features X from target y
X = df.drop(columns=['Id', 'Type']).values
y_true = df['Type'].values
n_samples, n_features = X.shape

print(f"Features shape: {X.shape}")  # (214, 9)
print(f"Target shape: {y_true.shape}")    # (214,)
classes, counts = np.unique(y_true, return_counts=True)

# Calculate percentages
percentages = (counts / counts.sum()) * 100

for cls, count, pct in zip(classes, counts, percentages):
    print(f"Class {cls}: {count} ({pct:.2f}%)")
    
    
############################################################
##### Vertebral Column    
############################################################
import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder, StandardScaler

# 1. Define explicit column names for Vertebral Column
column_names = [
    "pelvic_incidence",
    "pelvic_tilt",
    "lumbar_lordosis_angle",
    "sacral_slope",
    "pelvic_radius",
    "degree_spondylolisthesis",
    "class",
]

# 2. Read local file (whitespace-separated)
file_path = r"D:\KahyPar\verterbal.dat"  # Replace with full path if in another folder (e.g., r"D:\KahyPar\column_3C.dat")
df = pd.read_csv(file_path, sep=r"\s+", names=column_names)

# 3. Extract features and encode targets ('DH', 'SL', 'NO' -> 0, 1, 2)
X_raw = df.drop(columns=["class"]).values
y_raw = df["class"].values

label_encoder = LabelEncoder()
y_true = label_encoder.fit_transform(y_raw)

# 4. Standardize numerical features for Euclidean/Gaussian metric space
scaler = StandardScaler()
X = scaler.fit_transform(X_raw)

# 5. Dataset Summary & Class Counts
n_samples, n_features = X.shape
target_k = len(np.unique(y_true))

print(f"Feature Matrix X Shape : {X.shape}")  # (310, 6)
print(f"Ground Truth y_true Shape: {y_true.shape}")  # (310,)
print(f"Target Clusters (k)     : {target_k}")  # 3
print("-" * 40)

classes, counts = np.unique(y_true, return_counts=True)
percentages = (counts / counts.sum()) * 100

for cls, count, pct in zip(classes, counts, percentages):
    original_label = label_encoder.inverse_transform([cls])[0]
    print(
        f"Class {cls} ({original_label}): {count} samples ({pct:.2f}%)"
    )

# ==========================================================
# Real Data  bupa liver: 
#                                              
# ==========================================================

import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler

# 1. Official UCI Liver Disorders column names
column_names = ['mcv', 'alkphos', 'sgpt', 'sgot', 'gammagt', 'drinks', 'selector']

# 2. Load dataset directly from UCI repository raw endpoint
# url = "https://archive.ics.uci.edu/ml/machine-learning-databases/liver-disorders/bupa.data"
df = pd.read_csv(r"D:\KahyPar\bupa.data", header=None, names=column_names)

# 3. Extract ground truth y_true (selector column: values 1 or 2)
y_true = df['selector'].values

# 4. Extract feature matrix X (columns 1 through 6: blood tests + drinks)
X_raw = df.drop(columns=['selector']).values

# 5. Standardize features (essential due to large variance in blood enzyme levels like gammagt)
scaler = StandardScaler()
X = scaler.fit_transform(X_raw)

# Metadata for clustering pipeline
n_samples, n_features = X.shape
target_k = len(np.unique(y_true))  # 2 classes

print(f"Feature Matrix X Shape : {X.shape}")        # Expected: (345, 6)
print(f"Ground Truth y_true Shape: {y_true.shape}")   # Expected: (345,)
print(f"Target Clusters (k)     : {target_k}")        # Expected: 2





# ==========================================================
# Real Data  ILPD   Indian Liver Patient Dataset
# ==========================================================
df = pd.read_csv(r"D:\KahyPar\Indian Liver Patient Dataset (ILPD).csv", header=None, names=column_names)

# 3. Handle Missing Values (4 missing values in Albumin_and_Globulin_Ratio)
df['Albumin_and_Globulin_Ratio'] = df['Albumin_and_Globulin_Ratio'].fillna(
    df['Albumin_and_Globulin_Ratio'].median()
)

# 4. Encode Categorical Feature (Gender: Female -> 0, Male -> 1)
df['Gender'] = LabelEncoder().fit_transform(df['Gender'])

# 5. Extract Ground Truth y_true (Selector: 1 or 2)
# Optional: convert labels to 0 and 1 by mapping (1 -> 1, 2 -> 0)
y_true = df['Selector'].values

# 6. Build Feature Matrix X (drop the label column)
X_raw = df.drop(columns=['Selector']).values

# 7. Scale features (CRITICAL: liver enzymes like Alkphos, Sgpt, Sgot have massive variances)
scaler = StandardScaler()
X = scaler.fit_transform(X_raw)

# Pipeline metadata
n_samples, n_features = X.shape
target_k = len(np.unique(y_true))

print(f"Feature Matrix X Shape : {X.shape}")        # Expected: (583, 10)
print(f"Ground Truth y_true Shape: {y_true.shape}")   # Expected: (583,)
print(f"Target Clusters (k)     : {target_k}")        # Expected: 2


# ==========================================================
# Data: Two Convex Spheres 
# ==========================================================

from sklearn.datasets import make_blobs
from sklearn.preprocessing import StandardScaler

X, y_true = make_blobs(
    n_samples=150,
    centers=[(-2, 0), (2, 0)],
    cluster_std=0.5,
    random_state=42
)

X = StandardScaler().fit_transform(X)

n_samples = X.shape[0]
import matplotlib.pyplot as plt

plt.figure(figsize=(8, 7))

plt.scatter(
    X[:, 0],
    X[:, 1],
    c=y_true,
    s=50
)

plt.xlabel("Feature 1", fontsize=20)
plt.ylabel("Feature 2", fontsize=20)
plt.title("Two Convex Balanced Spherical Clusters", fontsize=24)

plt.xticks(fontsize=18)
plt.yticks(fontsize=18)

plt.show()



# ==========================================================
# Data: Two Convex Unbalanced Spherical Clusters
# ==========================================================

from sklearn.datasets import make_blobs
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt

# Generate two unbalanced spherical clusters (50 samples and 100 samples)
X, y_true = make_blobs(
    n_samples=[50, 100],
    centers=[(-2, 0), (2, 0)],
    cluster_std=0.5,
    random_state=42
)

X = StandardScaler().fit_transform(X)
n_samples = X.shape[0]

# Plotting
plt.figure(figsize=(8, 7))

plt.scatter(
    X[:, 0],
    X[:, 1],
    c=y_true,             # Fixed from y_true to y
    s=50,
    cmap='viridis'
)

plt.xlabel("Feature 1", fontsize=20)
plt.ylabel("Feature 2", fontsize=20)
plt.title("Two Unbalanced Spherical Clusters (50 & 100)", fontsize=22)

plt.xticks(fontsize=18)
plt.yticks(fontsize=18)

plt.show()
# ==========================================================
# Data: Two Overlapping Spherical Clusters
# ==========================================================

from sklearn.datasets import make_blobs
from sklearn.preprocessing import StandardScaler

X, y_true = make_blobs(
    n_samples=150,
    centers=[(-1.5, 0), (0.3, 0)],
    cluster_std=0.8,
    random_state=1234
)

# Standardization
X = StandardScaler().fit_transform(X)

n_samples = X.shape[0]
# # ==========================================================
# # Data: Two Spheres
# # ==========================================================

from sklearn.datasets import make_blobs
from sklearn.preprocessing import StandardScaler

X, y_true = make_blobs(
    n_samples=150,
    centers=[(-2.0, 0), (2.0, 0)],  # small distance between centers
    cluster_std=0.5,                 # larger, more spread-out blobs
    random_state=42
)



scaler = StandardScaler()
X = scaler.fit_transform(X)
n_samples = X.shape[0]






# ==========================================================
# Data: Two very Overlapping Spheres Dataset:limitation
# ==========================================================

from sklearn.datasets import make_blobs
from sklearn.preprocessing import StandardScaler

X, y_true = make_blobs(
    n_samples=150,
    centers=[(-1.2, 0), (1.2, 0)],  # closer centers
    cluster_std=1,                 # larger spread -> strong overlap
    random_state=42
)

X = StandardScaler().fit_transform(X)

n_samples = X.shape[0]
# ==========================================================
# Data: Two Overlapping Spheres Dataset
# ==========================================================

import numpy as np

n_per_cluster = 75
random_state = 42
rng = np.random.RandomState(random_state)

# Correlated features -> elongated diagonal shape (like petal length vs width)
cov = [[1.0, 0.85],
       [0.85, 1.0]]

center0 = np.array([0.0, 0.0])
center1 = np.array([3.5, 4])   # shifted along the same diagonal

X0 = rng.multivariate_normal(mean=center0, cov=cov, size=n_per_cluster)
X1 = rng.multivariate_normal(mean=center1, cov=cov, size=n_per_cluster)

X = np.vstack([X0, X1])
y_true = np.array([0]*n_per_cluster + [1]*n_per_cluster)

idx = rng.permutation(len(X))
X, y_true = X[idx], y_true[idx]
X = StandardScaler().fit_transform(X)
n_samples = X.shape[0]


# ==========================================================
# Data: Two Moons Dataset
# ==========================================================

from sklearn.datasets import make_moons
from sklearn.preprocessing import StandardScaler

X, y_true = make_moons(
    n_samples=150,
    noise=0.03,
    random_state=42
)

X = StandardScaler().fit_transform(X)

n_samples = X.shape[0]

print("Number of samples:", n_samples)
print("Number of features:", X.shape[1])
print("Number of true clusters:", len(np.unique(y_true)))
import matplotlib.pyplot as plt

plt.figure(figsize=(8, 7))

plt.scatter(
    X[:, 0],
    X[:, 1],
    c=y_true,
    s=50
)

plt.xlabel("Feature 1", fontsize=20)
plt.ylabel("Feature 2", fontsize=20)
plt.title("Two Overlapping Spherical Clusters", fontsize=24)

plt.xticks(fontsize=18)
plt.yticks(fontsize=18)

plt.show()

##############################################
###  FLAME
##############################################

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from sklearn.datasets import make_moons
from sklearn.preprocessing import StandardScaler

# Flame-like dataset: 240 points = crescent (153) + inner blob (87)
N_CRESCENT = 153
N_BLOB = 87
N_OUTLIERS = 2          # blob points lying outside the main blob (top-left in Flame)
SEED = 42

rng = np.random.RandomState(SEED)

# 1) Crescent: make_moons returns two moons. The lower moon (y == 1) is a
#    cup-shaped arc: x = 1 - cos(t), y = 0.5 - sin(t), t in [0, pi].
#    Requesting 2 * N_CRESCENT samples gives exactly N_CRESCENT per moon.
moons, moon_labels = make_moons(
    n_samples=2 * N_CRESCENT,
    noise=0.05,          # larger than 0.03 to get the thick Flame crescent
    random_state=SEED
)
crescent = moons[moon_labels == 1]

# 2) Inner cluster: Gaussian blob sitting in the mouth of the cup
blob = rng.normal(
    loc=[1.0, 0.65],
    scale=[0.22, 0.16],
    size=(N_BLOB - N_OUTLIERS, 2)
)

# 3) Two outliers belonging to the blob cluster (top-left, as in Flame)
outliers = np.array([[0.30, 1.05],
                     [0.40, 1.20]]) + rng.normal(0, 0.02, size=(N_OUTLIERS, 2))

X = np.vstack([crescent, blob, outliers])
y_true = np.concatenate([
    np.zeros(len(crescent), dtype=int),            # 0 = crescent
    np.ones(len(blob) + len(outliers), dtype=int)  # 1 = inner cluster
])

X = StandardScaler().fit_transform(X)

n_samples = X.shape[0]

print("Number of samples:", n_samples)
print("Number of features:", X.shape[1])
print("Number of true clusters:", len(np.unique(y_true)))
print("Cluster sizes:", np.bincount(y_true))

plt.figure(figsize=(8, 7))

plt.scatter(
    X[:, 0],
    X[:, 1],
    c=y_true,
    cmap=ListedColormap(["red", "blue"]),
    s=50
)

plt.xlabel("Feature 1", fontsize=20)
plt.ylabel("Feature 2", fontsize=20)
plt.title("Flame-like Dataset", fontsize=24)

plt.xticks(fontsize=18)
plt.yticks(fontsize=18)

plt.show()


############################################################
#### Pathbased
############################################################

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from sklearn.datasets import make_circles
from sklearn.preprocessing import StandardScaler

# Pathbased-like dataset: 300 points = open ring (110) + two Gaussian blobs (97, 93)
N_RING = 110
N_LEFT = 90
N_RIGHT = 90
SEED = 42

# Geometry estimated from the real Pathbased data
RING_CENTER = np.array([18.9, 17.7])
RING_RADIUS = 13.6
GAP_DEG = (-120, -80)    # empty sector at the bottom of the ring

rng = np.random.RandomState(SEED)

# 1) Ring: make_circles returns an outer circle (y == 0, radius 1) and an inner
#    one (y == 1). Keep the outer circle, cut a gap at the bottom, and keep
#    exactly N_RING points of what is left.
circles, circle_labels = make_circles(
    n_samples=2 * 128,       # 128 points on the outer circle, before the gap
    factor=0.5,
    noise=0.01,              # radial scatter of the ring (~0.9 / 13.6 in real data)
    random_state=SEED
)
outer = circles[circle_labels == 0]

angles = np.degrees(np.arctan2(outer[:, 1], outer[:, 0]))
outer = outer[~((angles > GAP_DEG[0]) & (angles < GAP_DEG[1]))]
outer = outer[rng.choice(len(outer), size=N_RING, replace=False)]

ring = RING_CENTER + RING_RADIUS * outer

MAX_SIGMA = 2.5
 
def sample_blob(center, scale, n, max_sigma, rng):
    center, scale = np.asarray(center), np.asarray(scale)
    pts = np.empty((0, 2))
    while len(pts) < n:
        cand = rng.normal(center, scale, size=(n, 2))
        keep = np.hypot(*((cand - center) / scale).T) <= max_sigma
        pts = np.vstack([pts, cand[keep]])
    return pts[:n]
 
left = sample_blob([12.5, 16.0], [2.25, 2.55], N_LEFT, MAX_SIGMA, rng)
right = sample_blob([24.9, 16.2], [2.35, 2.75], N_RIGHT, MAX_SIGMA, rng)
 
X = np.vstack([ring, left, right])
y_true = np.concatenate([
    np.zeros(N_RING, dtype=int),   # 0 = ring
    np.ones(N_LEFT, dtype=int),    # 1 = left blob
    np.full(N_RIGHT, 2, dtype=int) # 2 = right blob
])
 
X = StandardScaler().fit_transform(X)
 
n_samples = X.shape[0]
 
print("Number of samples:", n_samples)
print("Number of features:", X.shape[1])
print("Number of true clusters:", len(np.unique(y_true)))
print("Cluster sizes:", np.bincount(y_true))
 
plt.figure(figsize=(8, 7))
 
plt.scatter(
    X[:, 0],
    X[:, 1],
    c=y_true,
    cmap=ListedColormap(["blue", "red", "green"]),
    s=50
)
 
plt.xlabel("Feature 1", fontsize=20)
plt.ylabel("Feature 2", fontsize=20)
plt.title("Pathbased-like Dataset", fontsize=24)
 
plt.xticks(fontsize=18)
plt.yticks(fontsize=18)
 
plt.show()
 

# ==========================================================
# Data: Two Nested Circles Dataset
# ==========================================================
import random
import numpy as np
import matplotlib.pyplot as plt
from scipy.spatial.distance import pdist
from sklearn.datasets import make_circles
from sklearn.preprocessing import StandardScaler

X, y_true = make_circles(
    n_samples=150,
    noise=0.03,
    factor=0.5,
    random_state=42
)

X = StandardScaler().fit_transform(X)

n_samples = X.shape[0]

classes, counts = np.unique(y_true, return_counts=True)

# Calculate percentages
percentages = (counts / counts.sum()) * 100

for cls, count, pct in zip(classes, counts, percentages):
    print(f"Class {cls}: {count} ({pct:.2f}%)")

# ==========================================================
# Data:  XOR 
# ==========================================================
import numpy as np
from sklearn.datasets import make_blobs
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt

# 1. Generate 4 Gaussian blobs representing the four corners of the XOR space
centers = [[-1, -1], [1, 1], [-1, 1], [1, -1]]
X, blob_labels = make_blobs(
    n_samples=150, 
    centers=centers, 
    cluster_std=0.25, 
    random_state=42
)

# 2. Map the 4 blobs into 2 XOR classes 
# (Diagonal corners share the same class label)
y_true = np.array([0 if (l == 0 or l == 1) else 1 for l in blob_labels])

# 3. Standardize features
X = StandardScaler().fit_transform(X)

n_samples = X.shape[0]

print("Number of samples:", n_samples)
print("Number of features:", X.shape[1])
print("Number of true classes:", len(np.unique(y_true)))

# 4. Plotting the XOR dataset
plt.figure(figsize=(8, 7))

plt.scatter(
    X[:, 0],
    X[:, 1],
    c=y_true,
    cmap="coolwarm",
    edgecolors="k",
    s=70
)

plt.xlabel("Feature 1", fontsize=20)
plt.ylabel("Feature 2", fontsize=20)
plt.title("XOR Classification Dataset", fontsize=24)

plt.xticks(fontsize=18)
plt.yticks(fontsize=18)
plt.grid(True, linestyle="--", alpha=0.5)

plt.show()
# ==========================================================
# Data:  Spiral Dataset with 3 cluster
# ==========================================================

import numpy as np
from sklearn.preprocessing import StandardScaler
n_clusters = 3
samples_per_cluster = 50
n_samples = n_clusters * samples_per_cluster

X = []
y_true = []

np.random.seed(42)

for cluster in range(n_clusters):

    theta = np.linspace(0, 2.5 * np.pi, samples_per_cluster)

    r = np.linspace(0.2, 2.5, samples_per_cluster)

    angle = theta + cluster * (2 * np.pi / n_clusters)

    x = r * np.cos(angle)
    y = r * np.sin(angle)

    # Small noise
    x += np.random.normal(0, 0.03, samples_per_cluster)
    y += np.random.normal(0, 0.03, samples_per_cluster)

    X.extend(np.column_stack((x, y)))
    y_true.extend([cluster] * samples_per_cluster)

X = np.array(X)
y_true = np.array(y_true)

# Standardization
X = StandardScaler().fit_transform(X)

n_samples = X.shape[0]

plt.figure(figsize=(7, 6))

plt.scatter(
    X[:, 0],
    X[:, 1],
    c=y_true,
    s=40
)

plt.xlabel("Feature 1")
plt.ylabel("Feature 2")
plt.title("5-Pin Pinwheel Dataset")

plt.grid(alpha=0.2)
plt.axis("equal")

plt.show()
# ==========================================================
# Data: 3-Cluster Spiral Dataset
# ==========================================================

n_clusters = 3
samples_per_cluster = 50
n_samples = n_clusters * samples_per_cluster

X = []
y_true = []

np.random.seed(42)

for cluster in range(n_clusters):

    theta = np.linspace(0, 2.5 * np.pi, samples_per_cluster)

    r = np.linspace(0.2, 2.5, samples_per_cluster)

    angle = theta + cluster * (2 * np.pi / n_clusters)

    x = r * np.cos(angle)
    y = r * np.sin(angle)

    # Small noise
    x += np.random.normal(0, 0.03, samples_per_cluster)
    y += np.random.normal(0, 0.03, samples_per_cluster)

    X.extend(np.column_stack((x, y)))
    y_true.extend([cluster] * samples_per_cluster)

X = np.array(X)
y_true = np.array(y_true)

# Standardization
X = StandardScaler().fit_transform(X)

n_samples = X.shape[0]




# ==========================================================
# Data: 5-Pin Pinwheel Dataset
# 5 clusters × 30 samples = 150 samples
# ==========================================================

import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler

n_clusters = 5
samples_per_cluster = 30
n_samples = n_clusters * samples_per_cluster

X = []
y_true = []

np.random.seed(42)

for cluster in range(n_clusters):

    # ------------------------------------------------------
    # Short curved arm
    # ------------------------------------------------------
    theta = np.linspace(
        0,
        0.85 * np.pi,
        samples_per_cluster
    )

    # ------------------------------------------------------
    # Start far from the center and move toward the center
    # ------------------------------------------------------
    r = np.linspace(
        2.1,
        0.25,
        samples_per_cluster
    )

    # ------------------------------------------------------
    # Rotate each arm by 72 degrees
    # ------------------------------------------------------
    angle = (
        theta
        + cluster * (2 * np.pi / n_clusters)
    )

    # ------------------------------------------------------
    # Polar -> Cartesian
    # ------------------------------------------------------
    x = r * np.cos(angle)
    y_coord = r * np.sin(angle)

    # ------------------------------------------------------
    # Noise
    # ------------------------------------------------------
    x += np.random.normal(
        0,
        0.03,
        samples_per_cluster
    )

    y_coord += np.random.normal(
        0,
        0.03,
        samples_per_cluster
    )

    X.extend(
        np.column_stack((x, y_coord))
    )

    y_true.extend(
        [cluster] * samples_per_cluster
    )


# ==========================================================
# Convert to arrays
# ==========================================================

X = np.array(X)
y_true = np.array(y_true)


# ==========================================================
# Standardization
# ==========================================================

X = StandardScaler().fit_transform(X)



# ==========================================================
# Visualization
# ==========================================================

plt.figure(figsize=(7, 6))

plt.scatter(
    X[:, 0],
    X[:, 1],
    c=y_true,
    s=40
)

plt.xlabel("Feature 1")
plt.ylabel("Feature 2")
plt.title("5-Pin Pinwheel Dataset")

plt.grid(alpha=0.2)
plt.axis("equal")

plt.show()


######
### Transfusion (Blood)
#######
import io
import urllib.request
import pandas as pd
import numpy as np

# 1. Transfusion (Blood) Service Center (N=748, D=4, K=2)
url_transfusion = "https://archive.ics.uci.edu/ml/machine-learning-databases/blood-transfusion/transfusion.data"
df_transfusion = pd.read_csv(url_transfusion)
X = df_transfusion.iloc[:, :4].values
y_true = df_transfusion.iloc[:, 4].values
classes, counts = np.unique(y_true, return_counts=True)

# Calculate percentages
percentages = (counts / counts.sum()) * 100

for cls, count, pct in zip(classes, counts, percentages):
    print(f"Class {cls}: {count} ({pct:.2f}%)")

######
### Haberman
#######
import io
import urllib.request
import pandas as pd
import numpy as np

url_haberman = "https://archive.ics.uci.edu/ml/machine-learning-databases/haberman/haberman.data"
df_haberman = pd.read_csv(url_haberman, header=None)
X = df_haberman.iloc[:, :3].values
y_true = df_haberman.iloc[:, 3].values - 1  # Remap {1, 2} -> {0, 1}
scaler = StandardScaler()
X = scaler.fit_transform(X)
n_samples = X.shape[0]

classes, counts = np.unique(y_true, return_counts=True)

# Calculate percentages
percentages = (counts / counts.sum()) * 100

for cls, count, pct in zip(classes, counts, percentages):
    print(f"Class {cls}: {count} ({pct:.2f}%)")
    
    
###############    
    # 3. Cryotherapy (N=90, D=6, K=2)
################
import io
import urllib.request
import pandas as pd
import numpy as np
url_cryo = "https://archive.ics.uci.edu/ml/machine-learning-databases/00429/Cryotherapy.xlsx"
content_cryo = urllib.request.urlopen(url_cryo).read()
df_cryo = pd.read_excel(io.BytesIO(content_cryo))
X = df_cryo.iloc[:, :6].values
y_true = df_cryo.iloc[:, 6].values
scaler = StandardScaler()
X = scaler.fit_transform(X)
n_samples = X.shape[0]

classes, counts = np.unique(y_true, return_counts=True)

# Calculate percentages
percentages = (counts / counts.sum()) * 100

for cls, count, pct in zip(classes, counts, percentages):
    print(f"Class {cls}: {count} ({pct:.2f}%)")
    
###############    
    # 4. Immunotherapy (N=90, D=7, K=2)
################
import io
import urllib.request
import pandas as pd
import numpy as np    
    
url_immuno = "https://archive.ics.uci.edu/ml/machine-learning-databases/00428/Immunotherapy.xlsx"
content_immuno = urllib.request.urlopen(url_immuno).read()
df_immuno = pd.read_excel(io.BytesIO(content_immuno))
X= df_immuno.iloc[:, :7].values
y_true = df_immuno.iloc[:, 7].values
scaler = StandardScaler()
X = scaler.fit_transform(X)
n_samples = X.shape[0]

classes, counts = np.unique(y_true, return_counts=True)

# Calculate percentages
percentages = (counts / counts.sum()) * 100

for cls, count, pct in zip(classes, counts, percentages):
    print(f"Class {cls}: {count} ({pct:.2f}%)")   
    
#################################################################
############  Backnote Authentication Dataset
################################################################
import io
import urllib.request
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler

# Load Banknote Authentication dataset from UCI repository
url_banknote = "https://archive.ics.uci.edu/ml/machine-learning-databases/00267/data_banknote_authentication.txt"
content_banknote = urllib.request.urlopen(url_banknote).read()
df_banknote = pd.read_csv(io.BytesIO(content_banknote), header=None)

# 4 features (columns 0-3) and target label (column 4)
X = df_banknote.iloc[:, :4].values
y_true = df_banknote.iloc[:, 4].values

scaler = StandardScaler()
X = scaler.fit_transform(X)
n_samples = X.shape[0]

classes, counts = np.unique(y_true, return_counts=True)

# Calculate percentages
percentages = (counts / counts.sum()) * 100

for cls, count, pct in zip(classes, counts, percentages):
    print(f"Class {cls}: {count} ({pct:.2f}%)")

#################### FAST GA
#########################################
#########################################
#########################################
### This GA record best fitness and average fitness
#########################################

import math
import random
import time
import matplotlib.pyplot as plt
import numpy as np
from scipy.spatial.distance import pdist, squareform


# ==========================================================
# Gaussian Similarity
# ==========================================================

def gaussian_similarity(distance, sigma):
    return np.exp(-(distance**2) / (2 * (sigma**2)))


# ==========================================================
# Precomputed Full Pairwise Distance Matrix
# ==========================================================

def compute_distance_matrix(X):
    """
    Computes the full (n_samples x n_samples) Euclidean distance
    matrix ONCE.
    """
    return squareform(pdist(X, metric="euclidean"))


# ==========================================================
# Sigma Estimation
# ==========================================================

def estimate_global_sigma(X, percentile=50):
    """Global sigma computed once for pairwise cohesion."""
    distances = pdist(X, metric="euclidean")
    return np.percentile(distances, percentile)


def estimate_local_sigma(center_idx, D_full, k=25, min_sigma=1e-8):
    """Local sigma around center_idx."""
    distances = D_full[center_idx]
    k_dists = np.sort(distances)[1:k + 1]
    return max(np.median(k_dists), min_sigma)


# ==========================================================
# Vectorized Fitness Function
# ==========================================================

def batch_fitness(chromosomes, center_idx, D_full, sigma_center, sigma_pair, m):
    """
    Scores an ENTIRE population of chromosomes in one call.
    Returns a NumPy array of fitness values, one per chromosome.
    """
    C = np.asarray(chromosomes)                        # (P, m)

    # ---- Term 1: Center Similarity (vectorized) ----
    center_dists = D_full[center_idx, C]                # (P, m)
    center_profit = gaussian_similarity(center_dists, sigma_center).mean(axis=1)

    # ---- Term 2: Pairwise Cohesion (vectorized) ----
    pair_dists = D_full[C[:, :, None], C[:, None, :]]   # (P, m, m)
    pair_sims = gaussian_similarity(pair_dists, sigma_pair)
    upper_tri_mask = np.triu(np.ones((m, m), dtype=bool), k=1)
    pair_score = pair_sims[:, upper_tri_mask].mean(axis=1)  # (P,)

    return 0.7 * center_profit + 0 * pair_score


# ==========================================================
# GA COMPONENTS
# ==========================================================

def initialize_population(center_idx, n_samples, population_size, m):
    candidates = list(range(n_samples))
    candidates.remove(center_idx)
    return [random.sample(candidates, m) for _ in range(population_size)]


def tournament_selection(population, fitness_values, tournament_size=3):
    parents = []
    for _ in range(len(population)):
        competitors = random.sample(range(len(population)), tournament_size)
        winner = max(competitors, key=lambda idx: fitness_values[idx])
        parents.append(population[winner])
    return parents


def crossover(parent1, parent2, m):
    gene_pool = list(set(parent1 + parent2))
    if len(gene_pool) < m:
        raise ValueError(
            "Not enough unique genes to create "
            f"a chromosome with {m} neighbors."
        )
    child1 = random.sample(gene_pool, m)
    child2 = random.sample(gene_pool, m)
    return child1, child2


def mutation(chromosome, center_idx, n_samples, m, mutation_rate=1.0):
    chromosome = chromosome.copy()
    if random.random() < mutation_rate:
        candidates = list(range(n_samples))
        candidates.remove(center_idx)
        available = list(set(candidates) - set(chromosome))
        if available:
            position = random.randrange(m)
            chromosome[position] = random.choice(available)
    assert len(chromosome) == m
    return chromosome


def generate_crossover_population(population, Pc, m):
    selected = [c for c in population if random.random() < Pc]
    if len(selected) % 2 != 0:
        selected.pop()
    crossover_population = []
    for i in range(0, len(selected), 2):
        child1, child2 = crossover(selected[i], selected[i + 1], m)
        crossover_population.extend([child1, child2])
    return crossover_population


def generate_mutation_population(population, center_idx, n_samples, Pm, m):
    mutation_population = []
    for chromosome in population:
        if random.random() < Pm:
            mutation_population.append(mutation(chromosome, center_idx, n_samples, m))
    return mutation_population


# ==========================================================
# Optimization Loop (Records NFA, Avg Fitness, Best Fitness)
# ==========================================================

def optimize_neighborhood(
    center_idx,
    D_full,
    sigma_pair,
    m,
    n_samples,
    k_for_sigma=None,
    population_size=50,
    generations=100,
    Pc=0.8,
    Pm=0.2,
    patience=20,
):
    if k_for_sigma is None:
        k_for_sigma = int(n_samples * 0.1)

    sigma_center = estimate_local_sigma(center_idx, D_full, k=k_for_sigma)

    population = initialize_population(center_idx, n_samples, population_size, m)

    # Evaluate initial population once (population_size fitness evaluations)
    fitness_values = batch_fitness(population, center_idx, D_full, sigma_center, sigma_pair, m)
    nfa = len(population)

    best_solution = None
    best_fitness = -np.inf
    no_improvement_count = 0

    history = {
        "generation": [],
        "nfa": [],
        "avg_fitness": [],
        "best_fitness": [],
        "so_far_best_fitness": [],
    }

    for generation in range(generations):
        idx = int(np.argmax(fitness_values))
        current_best_fitness = float(fitness_values[idx])
        current_avg_fitness = float(np.mean(fitness_values))

        if current_best_fitness > best_fitness:
            best_fitness = current_best_fitness
            best_solution = list(population[idx])
            no_improvement_count = 0
        else:
            no_improvement_count += 1

        # Record metrics for this generation
        history["generation"].append(generation + 1)
        history["nfa"].append(nfa)
        history["avg_fitness"].append(current_avg_fitness)
        history["best_fitness"].append(current_best_fitness)
        history["so_far_best_fitness"].append(float(best_fitness))

        if no_improvement_count >= patience:
            print(
                f"Center {center_idx}: "
                f"stopped at generation {generation + 1} "
                f"after {patience} consecutive "
                f"generations without improvement."
            )
            break

        # Last generation: the population is already scored and recorded.
        # Breeding again would evaluate offspring that are never examined
        # and would be missing from history["nfa"][-1].
        if generation == generations - 1:
            break

        parents = tournament_selection(population, fitness_values)
        crossover_pop = generate_crossover_population(parents, Pc, m)
        mutation_pop = generate_mutation_population(population, center_idx, n_samples, Pm, m)

        # Evaluate offspring and increment cumulative NFA
        if crossover_pop:
            crossover_fitness = batch_fitness(
                crossover_pop, center_idx, D_full, sigma_center, sigma_pair, m
            )
            nfa += len(crossover_pop)
        else:
            crossover_fitness = np.array([])

        if mutation_pop:
            mutation_fitness = batch_fitness(
                mutation_pop, center_idx, D_full, sigma_center, sigma_pair, m
            )
            nfa += len(mutation_pop)
        else:
            mutation_fitness = np.array([])

        merged_population = population + crossover_pop + mutation_pop
        merged_fitness = np.concatenate([fitness_values, crossover_fitness, mutation_fitness])

        sorted_idx = np.argsort(merged_fitness)[::-1][:population_size]
        population = [merged_population[i] for i in sorted_idx]
        fitness_values = merged_fitness[sorted_idx]

        assert all(len(chromosome) == m for chromosome in population)

    return best_solution, best_fitness, history





if __name__ == "__main__":
    # ==========================================================
    # 1. SETUP & PRE-PROCESSING
    # ==========================================================
    # Assuming X (n_samples x n_features) is pre-loaded and feature-scaled
    # e.g., X = StandardScaler().fit_transform(raw_X)
    n_samples = X.shape[0]
    m = 4
    START_TIME = time.perf_counter()

    # Precompute pairwise Euclidean distance matrix ONCE
    D_full = compute_distance_matrix(X)

    # Set k-nearest neighbors parameter for local density estimation (10% rule)
    k_for_sigma = max(3, int(n_samples * 0.1))

    # Precompute local bandwidths (sigma) for all center samples
    sigmas_all = np.array([
        estimate_local_sigma(center_idx, D_full, k=k_for_sigma)
        for center_idx in range(n_samples)
    ])

    all_neighborhoods = {}

    # ==========================================================
    # 2. GA NEIGHBORHOOD OPTIMIZATION LOOP
    # ==========================================================
    print(f"Dataset Size: {n_samples} samples")
    print(f"Hyperedge Size (m): {m}")
    print(f"{'Center':<8} | {'Sigma':<8} | {'Size':<6} | {'NFA':<8} | {'Fitness':<10} | {'Members'}")
    print("-" * 86)

    for center in range(n_samples):
        local_sigma = sigmas_all[center]

        solution, score, history = optimize_neighborhood(
            center_idx=center,
            D_full=D_full,
            sigma_pair=local_sigma,
            m=m,
            n_samples=n_samples,
            k_for_sigma=k_for_sigma,
            population_size=50,
            generations=100,
            Pc=0.8,
            Pm=0.2,
            patience=20,
        )

        neighborhood = sorted([center] + solution)
        total_nfa = history["nfa"][-1]

        all_neighborhoods[center] = {
            "members": neighborhood,
            "neighbors": solution,
            "fitness": score,
            "total_nfa": total_nfa,
            "size": len(neighborhood),
            "sigma": local_sigma,
            "history": history,
        }

        print(
            f"{center:<8d} | {local_sigma:<8.4f} | {len(neighborhood):<6d} | "
            f"{total_nfa:<8d} | {score:<10.4f} | {neighborhood}"
        )

    END_TIME = time.perf_counter()
    elapsed_time = END_TIME - START_TIME

    print("-" * 86)
    print("GA Neighborhood Optimization Completed.")
    print(f"Total Execution Time: {elapsed_time:.2f} seconds ({elapsed_time / 60:.2f} mins)")
   
    
############### Performace Graph Generation ###############
###########################################################    
    
    

import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator


def plot_sample_curve(all_neighborhoods, sample_idx, title_prefix="Sample", x_axis="iteration"):
    """
    Plots Best Fitness and Average Fitness against Iteration (or NFA) for `sample_idx`.
    """
    if sample_idx not in all_neighborhoods:
        raise ValueError(f"Sample index {sample_idx} must be in [0, {len(all_neighborhoods) - 1}].")

    hist = all_neighborhoods[sample_idx]["history"]
    best_hist = hist["so_far_best_fitness"]
    avg_hist = hist["avg_fitness"]

    if x_axis == "iteration":
        x_vals = hist["generation"]
        x_label = "Iteration"
    elif x_axis == "nfa":
        x_vals = hist["nfa"]
        x_label = "NFA"
    else:
        raise ValueError("x_axis must be 'iteration' or 'nfa'.")

    plt.figure(figsize=(8, 5))
    plt.plot(x_vals, best_hist, label="Best Fitness", color="green", linewidth=2)
    plt.plot(x_vals, avg_hist, label="Average Fitness", color="orange", linestyle="--", linewidth=2)

    plt.title("Unbalanced Spheres", fontsize=34)
    plt.xlabel(x_label, fontsize=28)
    plt.ylabel("Fitness", fontsize=28)

    ax = plt.gca()
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))

    plt.xticks(fontsize=20)
    plt.yticks(fontsize=20)
    plt.legend(fontsize=18, loc="lower right")
    # plt.ylim(0.76, 0.965)
    plt.grid(True, linestyle="--", alpha=0.7)
    plt.tight_layout()
    plt.show()

# iris = 145,  Wisconsin = 494, Wine = 84
# Ionosphere = 262,  Yeast= 1464 , Sonar =91
# Glass = 10 vertebral = 262 Parkinsons = 56
# Banknote = 1283
run_idx = 109     
plot_sample_curve(all_neighborhoods, run_idx, title_prefix="Sample", x_axis="iteration")

# List of final NFE values for all samples (in sample index order 0 .. n_samples - 1)
nfe_list = [all_neighborhoods[idx]["total_nfa"] for idx in range(len(all_neighborhoods))]
print(nfe_list)
#####################################################
########  BOX PLOT for NFA Distribution #############
#####################################################

import matplotlib.pyplot as plt

Iris = [1635, 1673, 1528, 1403, 2270, 1480, 1449, 1376, 1386, 1373, 2773, 2177, 3136, 2185, 1361, 2235, 1665, 1510, 2396, 1663, 1863, 2077, 1984, 1420, 1790, 1974, 2187, 2390, 1488, 1915, 3023, 1864, 1502, 2874, 1431, 2101, 2605, 1901, 1354, 1279, 2097, 2886, 1267, 1876, 1931, 1497, 1843, 1625, 2381, 2217, 1878, 2334, 1369, 2956, 1393, 1273, 2651, 1203, 1602, 1570, 1406, 3183, 2175, 2244, 2147, 2610, 1748, 2453, 1461, 1989, 1348, 2938, 1780, 1911, 2186, 1348, 2530, 1749, 1569, 1553, 1343, 1388, 1651, 2958, 1447, 1986, 1765, 1476, 1784, 1294, 1488, 2061, 1684, 1342, 1393, 1488, 1726, 1945, 1280, 1561, 1933, 2244, 3126, 2918, 1572, 1487, 1461, 2985, 1454, 1489, 1701, 1653, 1326, 2696, 1335, 1328, 1681, 1868, 2240, 2622, 1346, 1381, 1968, 1655, 1716, 2055, 3785, 2406, 1997, 1477, 2285, 1930, 1615, 2850, 1472, 1478, 1369, 2653, 2422, 1343, 1432, 1611, 1376, 1876, 3421, 1330, 1339, 3335, 2636, 1358]
Wisconsin = [1365, 1619, 1652, 1565, 2053, 1791, 2893, 2710, 1507, 3230, 2382, 2985, 1429, 2959, 2957, 2112, 2355, 2581, 1940, 2891, 3293, 2539, 2528, 1431, 1584, 3044, 3156, 3844, 3018, 2130, 3119, 1888, 1346, 3323, 2693, 2247, 1554, 1511, 2834, 1593, 2439, 2833, 2228, 2465, 2225, 3768, 1626, 4108, 1855, 2586, 1830, 2091, 2055, 2222, 2586, 2782, 4103, 3230, 1849, 2025, 1834, 1866, 2667, 2020, 1936, 2312, 1651, 2184, 2703, 2510, 1346, 1615, 3514, 1631, 2908, 1432, 1800, 2054, 1399, 1889, 1886, 1773, 1863, 2688, 2667, 2902, 1793, 1886, 2366, 2494, 2251, 3316, 2368, 1645, 1787, 4168, 3755, 2609, 1651, 1727, 2392, 2000, 3589, 1706, 1633, 3014, 1841, 2717, 1493, 2098, 1704, 2168, 3206, 3137, 2268, 1644, 2716, 1447, 1673, 2852, 2623, 2539, 1571, 2143, 2824, 3467, 2758, 2817, 3137, 2201, 1906, 2803, 3973, 2348, 2201, 3397, 2630, 1970, 2249, 2561, 1549, 1667, 1195, 1449, 3357, 2038, 2536, 2351, 1718, 2864, 2039, 1553, 1456, 2695, 1475, 2527, 1671, 1838, 3455, 3181, 1347, 1875, 2243, 2425, 3403, 1781, 1914, 2767, 2091, 2610, 1771, 1724, 1455, 2226, 3607, 2263, 2154, 2125, 2891, 1767, 2777, 2760, 2677, 2445, 2232, 2093, 2483, 2022, 3171, 2093, 1378, 3143, 3194, 1874, 3281, 3849, 1306, 4630, 2324, 3535, 1906, 1569, 2255, 1505, 2185, 2828, 2043, 2731, 4644, 3078, 2362, 2205, 3148, 2867, 4002, 3350, 3044, 2388, 1503, 2313, 1708, 2583, 2115, 2511, 2119, 3148, 1221, 2101, 1658, 2653, 2826, 2980, 1737, 2795, 1550, 1374, 2146, 1467, 2263, 1673, 1894, 2007, 2869, 4183, 2578, 3246, 3847, 1679, 3329, 4360, 1390, 3557, 2116, 2354, 2521, 1310, 2566, 2265, 2113, 3434, 1657, 2459, 3467, 3518, 1228, 3369, 2543, 2443, 2366, 1645, 2365, 3384, 2822, 2738, 1679, 1669, 1933, 2799, 3501, 1380, 2463, 1566, 2354, 1552, 1723, 2943, 1768, 4010, 1335, 3347, 2125, 1541, 4197, 2326, 2675, 2991, 2331, 3135, 4726, 4567, 2766, 2951, 3048, 2343, 1923, 3337, 2431, 2463, 1731, 2763, 3400, 1453, 2655, 2538, 1346, 2395, 3041, 1817, 2977, 4620, 1490, 2492, 2555, 1441, 2539, 3697, 3273, 1403, 3290, 1923, 2189, 2931, 1699, 4374, 3040, 2147, 2230, 1612, 4969, 2785, 1573, 4769, 2669, 3912, 1253, 2302, 2937, 1873, 1325, 1548, 1730, 2992, 1648, 2200, 1632, 1412, 2164, 3006, 2485, 2059, 2857, 2568, 3094, 3938, 2188, 1603, 1731, 1383, 3286, 1815, 2179, 3607, 2261, 2693, 3630, 2173, 2703, 1883, 2696, 2358, 4260, 1978, 2952, 2340, 2385, 1594, 2993, 2109, 1299, 2937, 2037, 2287, 1436, 2976, 3255, 2222, 2700, 3492, 3309, 2870, 1365, 3203, 2138, 2326, 2486, 2535, 1923, 2537, 4510, 3026, 1504, 1761, 3251, 2218, 2449, 2423, 4951, 1475, 3238, 2960, 3197, 2018, 3838, 1985, 3948, 2625, 1443, 4042, 2036, 2574, 2622, 2580, 2192, 1648, 4295, 1550, 3463, 2864, 3988, 1499, 2553, 3092, 4701, 2340, 1770, 2061, 1591, 2922, 1521, 4186, 1788, 2400, 1423, 3411, 3117, 2627, 1710, 3130, 1537, 1614, 2719, 2578, 4061, 3549, 2704, 1422, 1454, 2307, 2057, 1966, 2959, 2315, 3167, 2718, 1482, 1948, 2717, 2345, 2009, 3386, 2312, 1779, 1833, 1530, 2417, 1388, 4175, 2599, 2211, 1333, 3583, 2315, 1607, 1474, 2660, 3942, 3055, 3129, 1772, 3067, 2651, 2384, 2340, 4974, 3577, 4748, 4071, 1621, 2306, 2500, 1859, 1582, 1508, 2079, 1694, 2193, 1426, 3289, 1557, 2862, 2057, 1374, 1644, 1879, 3476, 2865, 3001, 2445, 2128, 3037, 2275, 3693, 2318, 2685, 1860, 1721, 2992, 2683, 1768, 2189, 1383, 2353, 3342, 3156, 1537, 3027, 2262, 1492, 4961, 1624, 3093, 3413, 2566, 2879, 3447, 3600, 4352, 2407, 2184, 1904, 3233, 2440, 3100, 1731, 1415, 1878, 3179, 1685, 1558]
Wine = [2052, 2032, 1858, 2372, 1391, 2745, 2028, 1787, 3120, 1618, 1561, 2319, 1405, 2170, 2726, 1720, 1794, 3450, 1910, 1445, 1836, 2431, 2909, 1944, 1464, 2585, 1343, 2406, 1413, 2813, 2463, 1836, 2382, 3228, 2427, 2954, 2574, 1940, 2753, 2262, 1682, 1778, 2793, 2430, 1860, 1838, 2478, 3067, 2496, 1441, 1539, 1811, 1508, 1498, 1551, 1360, 1532, 2079, 2420, 1837, 1383, 3820, 2328, 2768, 1490, 1335, 1391, 1999, 2198, 2472, 2008, 1524, 1839, 1298, 1740, 1448, 1687, 1267, 2642, 1530, 2193, 1552, 2994, 1543, 1878, 3430, 2606, 2190, 2163, 1617, 2196, 2149, 1807, 2329, 1548, 1948, 1632, 1726, 2244, 1588, 1452, 1298, 1473, 1630, 1319, 2063, 3463, 1373, 3000, 2589, 2651, 2920, 3832, 1967, 2825, 1619, 1591, 2138, 1511, 1505, 2567, 2481, 1318, 2021, 2205, 1699, 1509, 2401, 2043, 2173, 1433, 1906, 1770, 1419, 2386, 2203, 1660, 1468, 1870, 2200, 2222, 1593, 1270, 2308, 1718, 2543, 1534, 2605, 1562, 3207, 1930, 1274, 1879, 1986, 1167, 1327, 1474, 2903, 1877, 1447, 1977, 1458, 1448, 1360, 1315, 1276, 1835, 1426, 2306, 1394, 3101, 2238, 1907, 1449, 2094, 1717, 2935, 2367]
Ionosphere = [2841, 1415, 2257, 2764, 3114, 1636, 2543, 2607, 2228, 1530, 2848, 2268, 3045, 3424, 2747, 3177, 1477, 1486, 3930, 3480, 1535, 1859, 2390, 2508, 2593, 1631, 4794, 1353, 2677, 2817, 2232, 2419, 2264, 2030, 3094, 2371, 1411, 2279, 1465, 2327, 3733, 1777, 1379, 2464, 1601, 1932, 3365, 2955, 2096, 2136, 2092, 2728, 3147, 2252, 2046, 2943, 2394, 1363, 1754, 1780, 2821, 2143, 2729, 2313, 2521, 1566, 2297, 1896, 1402, 1923, 2172, 1807, 2212, 1835, 2826, 2556, 1550, 3215, 1517, 2761, 2155, 3382, 3122, 1554, 1661, 3742, 4633, 1675, 1837, 2687, 3059, 1951, 2082, 3083, 1360, 1457, 1396, 1894, 2547, 2238, 1994, 1605, 1285, 2319, 2902, 2473, 2474, 2355, 2498, 2021, 1833, 1263, 2030, 1337, 3254, 2908, 1681, 2786, 3396, 2119, 2426, 3497, 2230, 1625, 2837, 2197, 2524, 1225, 4149, 2467, 2450, 2104, 2361, 2456, 1323, 1398, 1885, 3768, 3573, 2009, 2012, 2874, 1623, 1376, 2853, 1390, 1721, 1470, 3396, 1998, 1681, 2429, 1351, 3543, 2184, 1373, 2779, 1429, 1413, 2252, 2037, 1586, 2957, 1436, 1939, 1405, 1365, 2594, 3578, 1700, 2564, 2166, 2928, 3873, 2294, 3401, 2315, 3874, 3872, 1769, 3386, 2390, 2162, 1391, 3457, 1903, 2527, 2175, 1616, 2638, 4463, 3871, 2739, 1652, 2265, 2595, 3685, 3100, 1432, 1929, 2127, 3000, 2102, 1359, 2130, 2861, 1926, 1474, 3049, 3203, 1646, 4243, 2485, 1846, 2036, 1707, 1895, 1328, 2840, 2394, 1828, 2596, 1538, 2892, 1545, 1587, 2770, 1750, 3255, 2101, 3562, 1528, 2244, 1673, 3035, 1704, 1376, 1302, 1340, 3010, 2230, 2243, 1833, 1338, 2020, 1989, 2680, 1828, 1586, 2777, 3335, 2267, 3580, 1326, 1531, 2001, 2692, 4930, 1530, 1916, 3353, 2066, 3526, 4696, 2329, 1431, 2823, 1428, 2033, 2361, 1368, 2522, 2589, 2642, 1661, 2046, 2570, 2216, 1862, 4141, 1378, 1327, 1550, 2727, 3445, 2961, 1351, 2016, 1416, 2512, 2869, 2002, 3305, 2731, 1624, 1521, 1685, 1750, 2514, 2640, 2452, 2754, 2444, 1836, 1916, 1427, 1504, 1438, 1351, 2309, 2171, 2921, 3006, 3101, 1205, 3135, 1798, 3437, 2830, 1895, 2300, 2987, 1866, 2254, 2354, 1440, 2802, 1645, 2167, 3467, 2632, 2335, 3764, 2295, 2806, 2362, 1720, 2088, 2023, 2590, 2043, 1373, 1469, 1415, 2114, 2938, 1939, 1842, 1480, 2675, 2335]
Yeast = [3247, 3064, 3254, 2602, 2717, 4625, 1868, 2003, 1510, 2131, 3046, 2527, 2170, 1451, 3265, 1445, 1142, 3378, 2994, 2626, 3030, 3618, 3735, 3290, 4003, 3752, 1408, 4067, 2819, 1437, 2295, 2224, 2105, 1772, 1993, 2789, 1572, 2916, 2474, 2325, 2206, 1955, 3293, 3649, 4059, 2661, 4293, 3723, 1621, 1404, 3073, 1511, 1643, 1433, 3857, 1695, 1749, 1352, 2479, 2290, 4517, 1891, 2516, 3421, 2619, 3313, 2545, 2558, 2888, 3478, 4807, 1565, 1739, 2573, 1453, 2580, 3048, 3343, 1227, 4606, 2288, 4655, 1464, 2635, 2443, 2460, 1887, 3972, 2450, 2211, 1249, 2566, 3406, 2708, 2457, 3564, 1634, 2745, 3157, 1275, 1502, 3440, 1511, 2869, 3414, 1880, 1641, 1293, 2375, 2941, 2719, 4149, 1403, 2095, 2517, 2546, 4423, 1969, 1479, 2458, 2378, 1428, 2467, 2207, 2247, 1983, 2318, 2535, 2866, 2844, 2433, 1740, 3370, 2132, 2364, 2395, 1327, 1529, 4986, 4512, 2038, 2354, 1477, 3138, 1334, 1209, 1542, 2291, 2954, 4396, 4336, 1409, 1822, 2576, 2817, 1483, 2071, 2031, 4197, 3060, 2616, 2773, 2154, 2986, 1628, 4099, 2513, 2867, 2372, 3093, 2535, 2759, 3996, 1939, 2954, 1335, 1748, 1468, 1592, 2078, 2390, 3204, 3976, 3772, 3458, 2853, 2354, 3662, 3501, 1707, 2529, 2116, 1416, 1852, 1805, 3206, 2174, 1479, 2622, 4246, 2434, 2700, 3766, 2354, 2406, 2959, 2824, 3448, 2808, 2376, 4232, 2840, 1708, 4285, 3782, 2351, 2906, 1640, 4003, 4223, 4006, 3626, 1542, 2253, 3127, 3362, 3042, 4101, 3118, 2158, 2847, 1250, 2454, 2347, 2480, 1792, 3405, 2443, 1286, 4440, 2398, 4045, 2085, 3428, 2807, 4530, 2308, 2920, 2851, 3434, 2405, 2131, 1496, 1396, 1346, 2301, 2701, 4250, 1882, 3600, 3112, 3827, 3663, 3545, 4665, 2893, 3645, 1987, 2185, 1945, 1912, 2355, 1396, 1884, 1546, 2592, 2688, 1529, 2710, 1735, 2523, 3512, 3253, 2557, 2440, 2797, 1524, 2874, 2607, 1998, 1479, 1981, 2477, 1442, 1389, 2748, 3056, 2177, 2113, 2643, 2022, 2982, 1906, 1633, 1849, 2137, 2484, 2918, 2476, 1321, 1514, 2705, 2575, 1881, 1903, 2475, 1714, 2626, 1853, 3702, 3331, 2638, 3957, 2023, 3682, 2959, 2015, 1655, 2589, 1700, 4291, 1495, 2396, 1751, 2825, 3198, 2244, 2348, 2469, 1587, 3665, 2198, 3107, 2933, 1895, 2382, 1367, 2430, 4235, 4134, 2614, 1952, 3948, 3988, 1909, 2690, 2135, 3076, 2573, 1498, 2900, 3415, 1437, 3146, 2908, 1765, 2431, 2435, 4727, 3851, 1602, 1382, 1942, 3844, 3199, 3687, 2394, 1458, 2140, 1944, 2119, 2643, 2948, 2576, 4352, 1936, 3250, 2311, 1771, 2038, 2833, 2395, 2233, 2572, 1510, 3358, 3413, 3142, 2808, 1629, 2273, 4170, 4232, 3863, 3266, 2603, 3260, 3873, 2263, 1763, 2120, 2158, 1789, 1469, 3045, 4067, 3365, 1992, 2146, 2315, 3864, 2576, 4620, 2304, 3590, 1484, 4070, 2989, 3304, 3580, 3159, 2897, 2115, 2300, 1533, 2558, 3938, 4982, 1943, 2878, 1300, 1553, 4428, 2215, 1912, 2233, 1991, 2254, 2115, 2881, 3100, 1539, 3536, 2903, 3006, 1477, 2201, 3577, 2088, 2980, 2157, 3065, 2438, 1338, 2197, 4961, 4485, 1396, 1365, 1980, 2536, 2117, 1844, 2401, 2555, 2145, 3034, 2139, 1921, 2608, 1419, 3816, 2750, 2866, 4128, 1473, 3059, 2818, 2264, 3295, 2631, 3357, 2474, 1667, 2743, 1428, 1558, 3734, 1540, 2665, 1436, 3466, 3081, 2919, 1669, 1354, 2840, 2020, 4559, 1844, 1616, 1511, 3143, 2211, 3795, 1654, 1523, 2108, 4947, 2552, 1674, 1551, 4186, 1767, 1950, 3650, 3745, 3816, 1271, 3299, 2742, 3516, 1500, 1814, 1884, 1302, 1577, 1658, 2472, 3263, 3569, 2546, 3004, 1530, 1316, 1864, 2930, 1567, 2760, 3176, 2150, 2407, 2051, 1788, 4115, 1919, 2296, 3410, 2590, 2244, 2866, 3467, 2463, 2466, 2769, 3353, 1357, 2259, 2392, 2424, 2216, 2361, 3439, 4742, 2542, 1921, 1869, 3104, 2516, 2949, 1815, 2216, 3170, 4601, 2433, 2741, 2579, 2547, 1959, 1352, 2566, 2927, 3876, 1555, 1554, 3005, 2561, 2203, 2054, 4930, 1514, 2847, 2135, 1957, 2196, 3904, 1408, 2812, 2626, 1837, 2971, 4965, 2488, 1802, 1833, 1764, 3262, 2781, 2221, 3646, 2117, 1985, 1988, 1796, 1673, 2763, 2751, 2245, 1605, 1448, 4501, 3207, 1431, 2245, 2332, 4131, 3728, 2187, 1269, 2758, 1622, 1783, 4281, 2775, 2355, 3341, 2414, 2035, 3836, 2327, 2817, 1526, 1412, 2842, 2883, 3277, 2742, 1222, 2135, 2203, 2161, 1618, 2083, 4840, 3000, 3671, 3790, 2114, 1921, 3936, 4278, 2984, 1511, 1966, 2407, 2017, 2325, 2086, 4584, 3963, 2719, 1731, 1571, 1991, 1521, 2273, 2346, 2816, 2964, 2772, 2328, 4213, 2981, 1886, 1664, 2351, 3632, 1297, 3003, 2783, 2443, 1968, 1421, 2427, 2124, 2278, 1764, 2552, 2761, 2171, 3256, 2125, 2848, 2389, 4756, 4544, 2163, 2004, 1407, 2175, 4929, 1490, 2598, 2191, 1758, 4066, 1435, 2565, 2194, 3872, 4544, 2212, 2428, 2471, 2498, 2997, 3459, 2632, 3655, 2444, 3728, 2599, 1833, 2495, 2462, 3882, 2579, 3177, 1665, 2355, 1609, 3217, 2608, 3057, 2803, 4999, 2728, 3197, 2553, 2070, 2314, 4723, 2899, 1882, 2015, 2489, 2891, 1282, 3596, 2192, 4683, 2277, 2758, 2348, 3252, 2471, 3069, 1754, 2886, 2211, 4089, 2800, 2315, 2919, 3698, 3719, 3236, 3190, 1690, 3148, 1928, 2281, 2362, 2579, 3940, 2843, 1685, 3160, 4914, 1645, 4160, 1411, 1490, 1855, 3561, 2774, 1348, 1806, 1657, 2735, 2960, 2059, 2120, 1785, 3389, 3890, 3585, 2745, 3717, 2549, 1409, 4939, 2137, 3394, 1647, 1720, 2182, 2899, 2161, 1694, 2577, 2648, 1632, 2218, 1515, 4984, 3340, 3558, 1328, 1430, 4718, 2480, 3966, 3299, 2589, 3636, 3341, 2951, 3328, 1610, 3646, 1556, 3227, 2570, 3363, 1921, 1917, 2296, 2180, 3910, 1723, 3691, 1235, 3051, 1910, 2817, 1518, 1339, 2260, 2857, 3415, 3480, 2038, 3158, 3541, 3242, 2163, 3372, 2580, 2818, 2481, 1313, 1601, 2426, 1845, 1679, 3024, 4629, 1350, 3558, 2701, 3549, 2601, 1759, 1432, 3044, 2735, 3727, 3875, 2914, 2416, 2677, 2503, 4379, 2714, 2529, 2695, 2180, 3169, 4382, 3909, 3444, 2591, 2949, 1901, 2990, 2143, 1386, 1609, 2801, 2107, 3212, 3021, 2944, 1876, 1511, 1337, 2743, 1634, 3860, 2199, 1817, 2849, 1333, 3346, 3208, 3253, 3615, 2775, 2413, 3228, 4116, 3082, 3075, 2746, 4935, 2096, 1299, 2261, 3892, 1176, 3700, 2082, 2311, 3238, 3322, 3359, 4326, 1870, 2962, 3083, 2357, 4717, 2170, 1562, 2299, 2775, 2027, 1574, 1998, 2004, 2503, 1886, 3581, 3269, 1752, 2839, 2447, 1345, 2710, 1507, 1920, 3513, 4581, 2249, 3937, 4107, 3722, 1704, 3151, 1396, 4994, 4250, 1951, 3037, 2438, 1328, 2536, 1701, 1568, 2270, 1654, 4779, 1670, 1627, 2611, 2442, 2272, 3469, 4746, 2311, 2710, 1793, 1404, 3187, 2744, 2077, 3174, 1363, 2322, 2323, 1850, 2624, 2017, 1263, 2667, 3292, 2924, 1406, 3462, 1426, 4228, 2057, 2608, 2577, 2274, 4341, 1901, 2377, 1458, 1552, 1546, 2662, 2524, 3102, 3087, 3130, 2382, 2101, 3197, 1340, 2206, 1399, 2189, 3514, 3282, 2202, 1805, 2123, 2569, 2352, 3912, 2047, 2550, 1844, 2553, 3464, 1379, 1679, 2179, 3295, 2321, 2198, 2280, 2141, 1944, 3291, 2522, 2333, 2049, 3011, 1198, 2334, 3277, 3390, 1733, 2222, 2474, 2752, 2247, 3154, 4142, 2312, 2341, 1405, 2575, 2071, 3675, 1550, 1688, 3408, 4316, 1392, 2468, 1763, 1400, 1516, 2133, 1905, 1984, 2365, 3732, 1473, 3489, 1841, 1822, 4017, 3896, 3543, 3249, 1384, 3185, 4959, 2127, 2866, 1489, 2240, 2039, 4142, 1667, 3187, 3611, 2322, 1957, 3158, 1627, 1613, 2391, 2679, 1521, 2264, 3159, 3693, 1350, 4943, 2592, 4138, 3419, 2290, 4028, 2827, 1383, 2885, 2400, 1442, 3871, 2932, 2307, 2065, 1399, 2499, 3037, 1583, 4977, 2799, 2556, 3358, 4581, 1666, 3681, 1397, 3323, 2983, 2821, 3238, 2063, 2042, 2132, 2037, 2320, 4128, 2403, 4937, 1452, 2287, 1752, 2613, 3727, 2448, 1662, 1945, 2283, 3096, 2704, 2044, 1799, 2016, 1536, 2013, 2914, 3622, 1473, 1620, 1770, 3422, 3298, 4762, 3149, 3407, 2693, 1804, 4624, 3162, 3930, 4954, 3171, 2364, 2351, 3116, 2310, 2751, 2022, 2299, 4595, 1692, 2151, 2379, 1402, 2625, 3767, 4944, 1344, 4800, 1473, 1513, 2525, 2148, 2593, 3277, 3144, 2594, 2812, 2621, 3101, 1829, 2424, 2992, 2302, 1353, 3797, 2264, 3414, 2864, 2974, 1828, 1805, 3893, 3800, 1713, 2200, 3509, 3035, 3533, 3897, 2537, 2230, 1574, 2874, 3054, 1576, 4140, 2250, 3426, 4231, 1973, 2949, 2584, 2179, 2647, 1606, 2246, 2214, 2064, 2597, 2278, 3177, 1467, 2305, 3161, 2120, 2087, 3071, 2469, 1759, 3291, 2302, 2555, 2272, 1608, 2732, 1353, 3536, 2350, 1515, 3979, 1800, 2442, 1338, 3065, 2272, 1838, 1727, 2444, 1272, 2698, 2747, 2231, 2699, 3234, 2561, 1461, 1527, 3635, 3088, 1882, 2897, 4956, 2218, 3547, 4163, 4040, 1339, 4332, 3160, 1923, 3732, 3466, 4778, 4939, 2848, 4479, 1408, 1476, 1464, 1352, 1978, 1463, 1441, 2058, 4262, 2594, 2503, 3245, 2616, 3117, 3398, 1574, 3444, 1525, 2537, 4966, 2354, 3807, 2296, 2151, 2835, 4607, 4172, 1963, 2056, 2433, 1381, 1873, 2086, 2139, 2213, 2620, 2495, 2554, 2809, 2563, 1681, 2400, 1770, 2683, 1800, 2976, 3601, 1475, 2501, 3068, 3526, 1390, 2006, 3136, 2601, 2539, 3609, 4158, 1402, 2982, 2797, 2608, 2977, 1358, 1943, 2725, 2864, 1617, 2502, 3189, 3240, 1371, 3382, 3172, 2710, 2240, 2372, 3221, 1868, 3145, 1559, 3297, 3731, 2617, 2850, 3372, 3268, 2946, 4915, 2366, 3155, 3529, 3035, 3326, 2759, 1920, 1462, 1951, 1617, 2002, 3688, 1842, 2530, 2092, 2607, 1277, 2575, 2352, 2235, 1613, 1714, 1342, 2404, 2463, 1989, 3809, 1259, 1823, 3143, 4885, 1495, 1779, 2084, 3913, 3200, 2333, 2510, 2354, 2627, 1400, 1588, 2585, 1547, 2120, 1967, 2477, 3382, 1853, 2166, 1573, 1340, 2899, 2077]
Sonar = [1432, 2788, 2175, 2323, 1571, 1460, 1844, 2466, 1550, 2261, 1532, 2350, 1344, 2117, 1379, 1960, 1725, 1688, 1656, 1761, 1688, 2386, 1344, 1922, 1840, 2133, 1350, 2627, 2469, 1982, 3416, 2331, 2030, 2442, 3468, 3767, 1817, 2310, 2909, 2303, 1697, 1458, 2694, 1542, 1499, 1219, 3042, 1693, 1930, 2030, 1957, 1757, 2509, 2029, 2538, 1604, 1644, 2010, 2962, 1620, 2308, 1734, 2618, 1435, 2412, 2728, 2453, 1331, 3933, 1876, 1703, 2855, 2132, 1678, 1625, 1639, 2792, 1820, 1333, 2794, 1498, 1939, 2215, 2406, 2509, 1439, 1329, 1764, 2502, 2690, 2512, 1414, 3617, 2115, 1414, 1513, 2353, 1573, 1639, 1667, 2085, 1549, 2406, 2230, 1707, 1333, 1222, 2097, 1352, 1775, 1580, 1518, 2741, 1971, 1616, 2952, 1332, 1983, 1517, 2098, 2012, 1837, 2365, 1656, 2064, 1762, 2016, 1366, 1956, 2228, 1680, 2994, 2022, 1582, 3253, 2677, 1893, 3476, 1552, 2025, 2896, 1877, 1943, 2963, 2317, 1900, 2124, 1417, 2064, 2057, 1613, 2648, 2106, 1485, 1832, 2372, 1358, 2748, 2999, 1383, 1886, 1561, 1493, 2260, 1763, 1784, 1426, 1512, 1814, 2061, 2340, 2632, 3010, 2274, 2985, 1823, 3212, 2250, 1844, 1471, 1760, 2236, 2334, 2858, 2644, 2126, 1969, 1481, 1621, 1567, 1432, 1754, 1528, 1356, 2343, 1904, 1320, 1787, 1953, 1482, 3291, 2169, 1629, 1399, 1962, 2593, 2894, 2685]
Glass = [1424, 3488, 1444, 2621, 1392, 1580, 1581, 2142, 1546, 1769, 2292, 2245, 1379, 2746, 2152, 2531, 2017, 1869, 1453, 2007, 1430, 2059, 1538, 1867, 2119, 1475, 1982, 2525, 1856, 1666, 1356, 1822, 2089, 1435, 1732, 1189, 1395, 1829, 1413, 1317, 1690, 1516, 1388, 1334, 1579, 2223, 1581, 2593, 1435, 1388, 2829, 1178, 3194, 1270, 2949, 2562, 1994, 2573, 1414, 2802, 2885, 1372, 1718, 1542, 2361, 1961, 1887, 2946, 2421, 2916, 2781, 1333, 1438, 2549, 1346, 1820, 1863, 1683, 2862, 2198, 3000, 2197, 2399, 1224, 3153, 2538, 1436, 2813, 2376, 2945, 2183, 1384, 2936, 1441, 1607, 1311, 1476, 3474, 2274, 2731, 3456, 1466, 2108, 1976, 2010, 1899, 3849, 1501, 2518, 3489, 1386, 2397, 2545, 3685, 1450, 1374, 2058, 1178, 2335, 1652, 2026, 2150, 2958, 3218, 1629, 2605, 1886, 2242, 2610, 1676, 1412, 2036, 2285, 2223, 2246, 1776, 2041, 1336, 2653, 1336, 2308, 2336, 1759, 1442, 1834, 1538, 1522, 1976, 2400, 1609, 2264, 2158, 3242, 1920, 2907, 1340, 2357, 2660, 2042, 2591, 1750, 1698, 2110, 2412, 1490, 1415, 2850, 1723, 2912, 1618, 2296, 1426, 1462, 2367, 2757, 1927, 1281, 2236, 1484, 1430, 3337, 1500, 1406, 2442, 2428, 2385, 1597, 1704, 1306, 1254, 1435, 2021, 1833, 1421, 1643, 1386, 3261, 2125, 1370, 2134, 2176, 2420, 2060, 1895, 1474, 1645, 1269, 1267, 1650, 1606, 2142, 1382, 2105, 3382]
Vertebral = [3112, 2465, 3448, 2256, 2316, 3211, 1427, 2340, 1416, 1488, 1392, 1672, 2553, 2935, 3592, 1789, 1703, 1465, 1950, 2369, 1822, 2544, 1285, 1536, 1762, 1485, 2154, 1851, 1742, 1458, 2378, 2966, 2127, 3036, 1922, 3192, 2979, 1883, 1429, 1528, 1436, 1496, 2133, 1463, 1482, 1556, 1534, 2888, 2408, 2280, 2810, 1744, 2418, 2555, 3310, 3455, 2086, 2786, 2538, 2033, 2155, 3397, 2279, 1950, 3264, 1350, 1777, 1868, 1492, 2180, 3306, 2284, 3542, 2086, 2273, 1271, 1609, 1872, 2241, 2850, 2023, 1860, 1731, 2306, 1622, 2735, 2388, 2093, 1556, 2620, 1375, 2409, 1676, 3078, 2343, 3217, 2971, 2768, 2890, 3396, 1471, 1427, 2253, 2203, 2450, 1512, 1980, 3021, 1600, 2049, 1899, 2822, 1627, 1798, 1671, 1349, 1270, 1384, 2333, 2102, 3290, 2011, 1690, 2117, 2325, 1990, 3165, 1794, 2346, 2610, 3072, 1489, 3766, 1378, 3104, 3344, 2621, 1955, 1648, 2552, 3286, 1783, 2295, 3125, 1805, 2658, 3070, 1931, 2689, 2919, 1323, 2797, 2999, 2558, 2758, 2117, 1418, 1890, 1561, 1669, 2224, 2208, 4576, 1927, 4480, 1649, 2775, 2504, 1391, 1384, 1949, 1373, 1543, 2675, 1596, 2695, 4207, 2584, 2210, 2137, 1409, 3059, 2052, 1426, 3593, 1992, 1644, 3348, 1999, 1307, 2684, 1407, 2515, 2737, 2036, 2531, 2544, 2122, 1619, 1483, 1435, 1500, 2080, 1384, 2310, 1635, 2720, 1546, 1780, 1761, 1860, 1454, 2711, 2145, 2151, 1941, 1520, 2427, 3734, 2421, 1529, 1474, 1689, 2018, 1314, 2283, 2164, 1393, 3088, 2730, 2073, 1967, 3070, 1576, 2251, 2657, 2180, 1365, 3077, 1568, 4724, 4187, 1398, 2595, 2282, 1566, 2252, 2348, 1414, 2291, 3254, 1372, 2430, 3082, 2403, 1454, 3093, 3292, 2795, 3502, 1432, 2174, 4051, 3321, 3448, 2313, 2169, 1462, 2426, 1434, 3205, 1530, 1331, 1742, 2155, 1492, 1477, 3441, 2043, 2051, 1461, 3456, 1771, 2442, 2647, 1621, 2522, 1881, 1410, 2186, 2305, 2526, 3011, 1318, 1611, 1899, 2290, 1812, 2053, 2759, 3124, 1611, 2360, 2321, 1452, 2078, 2691, 2658, 2193, 2265]
Parkinson = [1558, 3714, 1340, 1899, 1349, 1896, 2676, 1944, 1441, 2839, 3013, 1883, 1324, 2232, 1414, 1656, 1382, 1545, 2209, 1401, 1686, 2902, 2240, 1510, 2460, 1441, 2505, 2419, 1934, 3365, 2139, 1848, 1576, 2413, 2937, 2363, 1518, 1868, 1314, 2251, 1698, 1806, 1375, 2474, 1419, 3285, 1485, 2120, 2373, 1449, 2230, 3066, 1572, 2214, 2200, 1834, 1968, 3468, 1574, 1275, 1290, 1689, 1424, 1991, 2186, 2257, 1790, 2452, 1710, 2757, 2011, 1891, 1938, 1504, 2066, 2299, 1576, 2504, 1218, 2491, 3018, 2207, 2630, 3133, 2738, 1812, 1579, 1942, 1471, 1414, 1417, 2676, 2613, 2238, 1488, 2053, 3257, 2457, 2328, 1951, 1786, 1458, 2262, 1979, 1393, 1344, 2804, 1961, 1968, 1500, 2058, 2626, 3206, 2140, 1426, 4008, 3585, 1398, 1686, 2943, 1707, 2107, 1341, 1792, 2563, 1444, 2088, 2653, 2038, 3052, 1790, 1844, 2114, 1376, 2114, 2401, 1774, 1420, 1888, 1657, 2180, 1402, 1506, 1602, 1529, 3238, 2364, 2513, 1345, 1444, 1410, 1308, 1905, 1379, 2475, 1468, 1863, 1495, 1633, 1796, 2866, 1279, 1533, 1543, 2320, 1564, 1962, 3480, 1626, 1277, 1301, 2566, 1570, 2102, 1476, 2150, 1503, 3545, 2972, 1606, 1427, 1934, 1856, 1371, 1274, 1948, 1395, 2300, 2027, 2202, 3512, 2355, 1559, 2303, 1602]
Banknote = [2058, 2984, 4169, 2205, 1854, 1735, 4297, 4944, 1523, 1325, 1477, 2331, 1847, 1934, 2685, 1394, 2575, 2887, 2288, 4167, 1631, 2986, 1453, 1370, 2785, 1633, 3090, 2331, 3455, 1707, 2100, 2394, 3464, 3995, 1619, 3067, 2038, 2419, 1952, 2231, 1364, 3042, 2978, 2037, 3677, 2785, 2601, 2948, 2341, 1765, 3953, 1551, 1731, 4180, 3290, 1349, 3455, 1612, 1674, 1959, 2923, 2363, 2104, 1993, 1762, 2656, 3502, 1725, 2481, 1905, 1602, 2550, 2097, 1474, 2655, 3418, 3825, 2319, 2067, 1760, 1855, 1386, 2019, 4785, 2962, 1532, 3121, 3370, 3214, 1525, 1912, 1658, 1404, 3279, 2542, 3999, 1774, 2343, 2776, 2239, 2754, 2841, 1835, 2772, 3586, 2546, 1389, 2001, 2169, 2045, 1396, 2005, 3401, 3293, 2123, 4085, 1733, 4930, 2328, 2266, 1559, 4936, 3049, 1888, 3561, 2276, 2713, 2603, 1298, 1504, 2912, 3476, 1312, 3837, 3337, 2043, 1481, 3825, 1985, 2167, 2016, 2589, 3596, 2626, 3239, 2470, 2156, 1880, 2051, 1769, 2086, 1378, 1564, 1675, 1614, 1693, 2721, 2864, 1464, 2450, 2084, 3017, 1410, 1983, 2386, 1249, 2908, 3132, 3330, 2294, 2737, 2619, 1620, 3035, 3617, 2290, 3155, 1440, 3427, 1458, 2244, 1381, 2139, 2351, 1223, 2660, 3889, 3017, 2511, 4754, 3379, 2037, 2022, 3220, 3414, 1681, 3168, 2819, 1930, 2274, 2637, 1290, 2960, 2166, 1818, 1387, 2555, 2222, 3370, 3671, 2956, 1335, 1907, 3395, 1405, 1315, 1421, 3301, 1766, 2505, 4238, 1765, 1515, 1734, 3628, 1895, 2048, 1577, 1432, 2688, 2514, 2323, 2273, 3020, 1930, 1344, 2055, 2276, 2014, 1619, 2567, 3100, 1486, 2178, 2534, 2881, 3988, 2201, 4270, 2038, 1968, 1518, 4910, 2470, 2294, 2294, 1469, 2320, 3564, 4185, 2410, 3757, 2478, 2084, 2802, 2578, 2688, 1751, 1829, 2820, 1829, 1525, 3471, 4207, 5001, 1709, 1481, 2404, 2631, 1411, 2567, 1516, 2256, 2578, 1767, 2738, 2617, 4650, 2089, 2810, 3183, 4271, 3971, 1960, 2764, 1893, 3283, 1492, 4779, 3365, 4046, 1939, 1676, 2328, 2438, 2622, 2444, 2916, 3431, 2613, 2403, 1896, 1494, 1830, 2256, 3447, 2458, 2081, 1835, 3194, 1995, 2364, 3058, 3026, 2409, 2362, 2825, 1760, 3059, 2952, 3451, 3256, 2272, 3636, 2105, 1290, 1640, 2812, 2655, 4393, 2650, 2398, 3259, 1773, 1583, 2705, 2675, 4028, 2571, 2337, 4006, 2350, 1995, 2945, 4319, 2936, 3900, 3164, 3360, 2337, 1433, 2147, 2387, 2003, 1364, 3102, 1972, 1605, 3185, 3491, 2633, 1398, 3099, 1459, 3318, 1466, 2355, 1846, 3978, 2956, 3350, 3372, 2752, 4655, 2311, 1757, 2555, 2345, 1872, 1375, 1584, 2636, 1891, 2111, 1467, 3012, 1565, 3062, 3478, 2622, 4397, 2662, 1961, 1523, 2056, 1537, 3225, 2347, 1604, 3467, 1976, 2863, 2438, 2373, 2492, 4611, 3534, 1426, 2163, 1793, 2041, 2205, 1991, 2226, 2965, 2915, 4204, 2811, 4344, 1720, 1412, 1563, 3013, 2361, 1632, 3447, 2680, 1699, 4136, 4019, 2556, 3637, 1440, 4628, 1806, 1826, 3937, 1290, 2320, 2611, 2270, 1422, 2405, 3249, 1639, 3266, 2591, 3281, 1528, 3224, 1413, 1928, 3484, 3459, 1835, 1679, 2533, 2830, 2392, 3815, 2664, 3376, 1627, 2748, 1352, 2121, 2826, 1800, 3193, 3632, 2485, 2547, 2359, 1303, 3381, 1696, 1477, 1772, 1414, 1775, 2867, 1593, 3093, 3938, 1822, 2146, 2302, 1923, 3215, 1897, 2773, 2655, 1445, 4647, 1687, 2236, 1905, 2169, 2692, 2590, 2022, 1924, 1454, 1614, 1691, 2511, 2097, 2294, 2299, 1858, 2087, 1455, 1441, 2492, 1770, 2660, 4167, 2765, 1815, 2534, 1585, 2107, 1887, 4920, 2653, 3435, 2209, 2358, 2238, 2066, 3863, 1887, 2962, 1404, 3730, 2274, 2535, 2197, 3752, 1808, 3110, 2873, 2341, 4691, 1499, 2072, 1397, 1325, 2640, 2084, 4019, 1840, 2130, 2246, 3029, 2990, 2876, 2825, 1350, 1431, 1936, 1895, 1448, 2524, 1672, 3388, 2797, 2541, 2117, 3625, 3153, 2337, 2531, 3271, 2615, 1892, 2438, 4983, 2970, 3830, 2048, 1888, 2828, 2232, 2635, 1438, 4732, 1440, 3935, 1611, 1812, 4084, 3032, 4977, 2687, 2258, 2249, 2224, 2110, 2714, 2932, 3777, 1558, 2731, 2409, 3042, 3166, 2548, 1749, 4128, 3355, 3596, 3174, 1547, 2212, 2773, 1448, 4089, 2163, 2311, 1758, 1950, 1987, 2166, 2421, 3218, 1705, 2705, 3132, 2231, 3541, 2912, 2233, 2161, 2778, 3361, 2049, 2010, 1951, 2451, 1880, 2787, 3640, 3205, 4910, 3034, 2335, 1645, 2630, 2150, 1528, 2435, 2270, 1472, 1478, 2255, 1453, 4864, 3656, 2026, 1503, 3426, 1604, 1686, 1525, 2138, 2319, 2712, 1820, 2633, 3280, 1360, 1449, 2472, 2903, 2377, 2953, 3596, 2154, 3631, 2923, 1896, 1415, 2959, 1475, 2658, 1776, 3781, 2651, 2524, 1500, 3259, 2493, 1413, 2094, 1182, 3006, 2447, 1302, 3718, 2595, 1631, 2550, 2184, 2896, 1695, 2459, 2026, 1285, 3543, 3275, 2392, 3142, 1986, 2683, 1363, 2064, 2543, 2577, 2078, 2298, 3647, 2043, 3129, 2162, 2712, 1712, 1746, 1711, 4087, 1632, 1918, 3490, 2159, 2119, 2301, 3911, 4582, 2360, 1565, 1831, 1302, 2536, 1449, 3821, 3053, 1791, 3708, 1673, 1542, 2450, 1806, 1391, 2339, 1898, 2331, 2142, 3158, 2500, 2451, 1907, 1837, 1962, 3772, 2940, 5005, 2875, 2870, 1722, 1726, 2754, 2041, 4215, 2833, 2298, 3541, 1490, 4333, 3817, 2907, 3474, 2608, 2064, 1538, 3496, 2039, 2087, 4614, 2795, 3432, 4186, 2613, 2234, 1843, 1837, 3213, 4556, 1499, 2715, 3460, 4207, 2766, 2599, 1859, 2252, 1667, 4735, 1789, 3323, 3476, 1530, 2545, 3731, 2852, 1535, 2843, 2543, 2158, 2771, 1780, 1515, 2911, 3982, 2425, 1545, 1433, 2601, 1499, 3232, 2627, 3046, 2700, 2896, 1377, 1745, 3470, 1967, 1408, 2814, 2299, 1361, 2681, 2148, 2270, 1985, 2126, 2283, 3323, 3272, 1498, 2061, 3149, 2839, 2455, 1992, 2546, 2404, 4969, 1556, 2472, 2754, 1399, 2879, 1370, 2828, 3890, 1447, 2101, 2585, 2076, 3360, 1840, 2882, 1625, 4437, 2157, 1814, 4467, 3475, 1968, 2653, 1629, 4875, 1483, 4037, 1967, 3243, 2119, 3816, 1328, 2208, 1901, 4044, 2216, 3241, 2310, 3232, 3089, 3687, 1688, 1694, 3393, 1863, 2673, 3529, 4925, 2796, 1514, 1714, 2426, 1525, 3311, 1533, 3038, 4527, 2648, 2364, 4527, 2055, 2614, 1481, 2305, 2280, 1350, 3143, 2729, 3982, 1510, 4126, 3037, 3848, 3672, 2033, 2392, 3454, 2766, 1843, 3407, 3262, 1731, 3676, 2420, 1882, 1491, 2833, 2187, 3122, 1481, 2759, 2249, 2665, 2940, 1856, 1958, 3053, 2392, 2475, 1951, 3564, 2430, 1645, 1489, 2333, 1784, 2086, 2013, 1434, 3442, 2634, 4858, 2065, 4384, 2204, 2680, 1612, 1881, 1560, 1279, 1368, 1453, 1971, 2869, 2868, 2133, 3731, 3079, 2787, 3685, 1740, 2389, 3115, 2523, 3720, 1908, 3486, 3648, 2820, 3578, 3102, 1279, 2242, 3170, 1333, 2129, 2557, 3542, 2468, 2409, 1359, 3445, 1891, 3864, 1411, 2887, 2699, 2302, 1518, 1982, 2388, 2326, 1852, 2800, 2014, 2086, 1913, 4232, 2082, 3631, 2096, 2102, 1399, 2654, 1669, 1730, 1953, 1311, 2663, 2368, 2176, 4052, 4532, 1810, 1426, 1845, 1322, 2090, 1476, 4234, 4966, 4782, 1512, 1631, 2488, 1909, 3114, 4915, 2305, 2969, 1536, 2940, 2379, 2556, 2282, 2946, 2002, 2433, 3568, 2993, 2793, 4247, 2010, 1886, 1873, 2347, 2920, 2970, 2699, 3725, 4150, 2201, 4905, 3390, 1775, 3591, 2446, 4120, 1591, 1670, 2056, 1480, 1458, 1847, 2168, 1940, 1811, 1948, 4458, 1812, 1934, 2512, 3093, 2442, 1611, 2576, 1765, 2893, 2723, 2311, 3319, 3178, 2271, 4344, 3441, 2216, 1502, 4527, 3639, 1683, 1384, 2612, 4090, 3637, 1336, 2628, 2064, 3348, 3341, 3057, 1345, 3511, 1292, 1822, 2978, 1890, 2034, 2758, 1407, 1633, 3585, 2878, 3687, 1591, 2364, 2898, 1604, 3224, 3775, 2576, 2319, 4120, 2224, 1385, 1740, 2096, 1708, 1684, 1547, 4231, 2853, 2539, 2168, 1377, 2215, 1519, 4029, 1889, 3981, 3680, 3678, 4073, 3167, 2242, 2415, 1698, 2069, 2497, 1911, 2086, 2071, 2937, 1487, 2297, 1780, 2368, 2427, 3175, 1745, 2027, 2964, 1751, 2058, 1780, 2744, 2325, 2466, 2718, 1525, 1780, 1499, 2562, 1491, 4115, 1789, 1627, 1877, 1330, 3071, 1316, 2070, 1984, 4964, 3446, 1753, 2991, 4339, 2632, 2028, 3393, 1579, 4083, 3946, 3956, 2159, 1398, 2462, 3744, 1361, 1303, 2053, 2266, 1902, 1409, 1480, 1816, 2648, 2120, 1482, 1492, 2375, 2300, 1986, 2427, 1403, 2566, 2730, 2079, 1851, 3566, 2811, 1926, 2591, 2019, 2672, 2040, 1483, 1854, 1363, 2734, 3190, 2492, 1446, 2093, 4169, 2995, 1305, 3960, 3569, 4949, 3274, 1545, 4061, 3808, 1876, 4971, 1971, 2567, 2549, 1482, 1944, 4829, 1786, 2116, 1760, 3366, 3411, 3483, 3417, 1643, 2292, 3060, 2491, 1330, 1409, 1390, 2198, 2916, 1574, 1418, 2329, 2513, 2970, 1544, 2386, 1356, 2353, 2389, 2947, 3585, 1378, 1393, 1899, 4698, 3375, 3279, 1483, 1772, 1886, 2342, 2850, 1803, 1842, 2198, 3839, 2791, 1546, 1813, 1747, 4892, 1715, 2206, 1969, 1498, 2090, 1856, 2781, 2612, 2494, 1503, 2919, 1387, 2287, 2382, 1869, 2688, 4339, 1618, 1383, 1527, 2144, 2134, 1684, 2062, 1663, 2493, 2205, 4796, 2609, 2115, 3203, 3002, 1938, 1380]
Flame = [2741, 1383, 3136, 2446, 2790, 2673, 1368, 2026, 1494, 1359, 2489, 2580, 2134, 2095, 2627, 2589, 1520, 2293, 1831, 1924, 1403, 1813, 1870, 3031, 1573, 3244, 1556, 1485, 2546, 2451, 1410, 2369, 1402, 2557, 2069, 2835, 2868, 1224, 1755, 2394, 1321, 2793, 1876, 1402, 2435, 1353, 1799, 2604, 2187, 1377, 2917, 2253, 3510, 2337, 1337, 2333, 1365, 1413, 1615, 2802, 1524, 1443, 2126, 1374, 2154, 2317, 2057, 1754, 2798, 1681, 2010, 1305, 2790, 2758, 1918, 1427, 1886, 1782, 3440, 2459, 1500, 2268, 1758, 1391, 2036, 1239, 1422, 2147, 2942, 1526, 1557, 1555, 2323, 2557, 1767, 1929, 1469, 1425, 2873, 2142, 1975, 1628, 2013, 1876, 1318, 1835, 2904, 1634, 1643, 1937, 3487, 3116, 1354, 2242, 1766, 1487, 2151, 1948, 1418, 2277, 1335, 1385, 1461, 1308, 1648, 1425, 3507, 2072, 1505, 1271, 2191, 2021, 2397, 2534, 1808, 2203, 2371, 3841, 4229, 2235, 1904, 1355, 1450, 2086, 1948, 2375, 1886, 1512, 1451, 1260, 2158, 2168, 2215, 1979, 1435, 2204, 1928, 1259, 2519, 2204, 1301, 1615, 1991, 1922, 1407, 1678, 1420, 1482, 1399, 1920, 3117, 3190, 1482, 2329, 1594, 1423, 1541, 1703, 1346, 1297, 1988, 1585, 2117, 1864, 2618, 1396, 2251, 1330, 1343, 1985, 1612, 2365, 2418, 2073, 1306, 2221, 1861, 1546, 2996, 2053, 1568, 2824, 2114, 1506, 1764, 1685, 1944, 2790, 1388, 3718, 1345, 1343, 3240, 1405, 2350, 1721, 1426, 2097, 2849, 2074, 1899, 2957, 1800, 2190, 1715, 1813, 1871, 3722, 1579, 1336, 2711, 2264, 1944, 1852, 1749, 2103, 1896, 2131, 2192, 2755]
Two_Moons = [1878, 1429, 1575, 1544, 2427, 1424, 1549, 1382, 1914, 1421, 1823, 1507, 1742, 1449, 1425, 1528, 2214, 1653, 2304, 1334, 1533, 1565, 1364, 1373, 1337, 1725, 2098, 1717, 2311, 1707, 2242, 1362, 1523, 1531, 1999, 2111, 1336, 1415, 1381, 2006, 1481, 2028, 1813, 1273, 1361, 1254, 1875, 1806, 3764, 1953, 1227, 1469, 1290, 1492, 1396, 1819, 2510, 1184, 2440, 1270, 1339, 2179, 1493, 1329, 2700, 1773, 2178, 1362, 2330, 1831, 2298, 1322, 1330, 1357, 1399, 1329, 2607, 3010, 1332, 1433, 1275, 2044, 1517, 1492, 1440, 1220, 1251, 1628, 1386, 1649, 1875, 2130, 1467, 1441, 1916, 1256, 1584, 2491, 1716, 1368, 2082, 1376, 2354, 1755, 1582, 1393, 1467, 2505, 2251, 2185, 1341, 1860, 2621, 1730, 3071, 1196, 1383, 1526, 1686, 1961, 1569, 2976, 1668, 1820, 1480, 1768, 1219, 1486, 1275, 1520, 1303, 1683, 1291, 2711, 1966, 2118, 2422, 1976, 1280, 1319, 1638, 1886, 2557, 1602, 2028, 2179, 1267, 1519, 1979, 1842]
Two_Circles = [2249, 1291, 2283, 1507, 2760, 1495, 1801, 1164, 2009, 1367, 1374, 1376, 2930, 3068, 1448, 2912, 1460, 2090, 1719, 2327, 2370, 1424, 1654, 1374, 1733, 1684, 1905, 2153, 1809, 2305, 1292, 1766, 1257, 1246, 1558, 2663, 1489, 2826, 2814, 2304, 1218, 2477, 2259, 1451, 1752, 1443, 1387, 1380, 2738, 1251, 1282, 2846, 1297, 1373, 2138, 1331, 2034, 2583, 1405, 1637, 1630, 1467, 2193, 1402, 2017, 2346, 2251, 1862, 1250, 2350, 1938, 1538, 1343, 2324, 1460, 2332, 1277, 2323, 2378, 1315, 1512, 1263, 1976, 3022, 1239, 2796, 1790, 1405, 1911, 1221, 1311, 1584, 1863, 1300, 2581, 1292, 2321, 2154, 2723, 2152, 1376, 1664, 2023, 2704, 2302, 2435, 1766, 2186, 2125, 2167, 1478, 1476, 1152, 1743, 1663, 1387, 2173, 1346, 1532, 1351, 1300, 1712, 1946, 1424, 1222, 1407, 2084, 1299, 1632, 1891, 1342, 1622, 1668, 1461, 1384, 2516, 2351, 1782, 2571, 1494, 1742, 1820, 1350, 1423, 1366, 2445, 1385, 1329, 2043, 1314]
Pathbased = [1927, 2554, 1548, 2734, 2541, 2085, 1618, 2303, 1976, 1725, 2508, 2503, 1476, 1646, 3815, 1404, 2361, 2544, 2612, 1867, 2123, 2326, 3805, 2276, 1443, 1402, 1752, 2484, 4383, 1506, 2051, 1862, 3059, 1598, 2913, 2997, 1809, 2076, 1864, 1395, 1300, 1466, 1903, 2903, 1481, 1572, 2065, 2382, 2103, 3212, 1966, 2891, 2212, 2015, 1673, 1372, 1453, 2691, 1349, 3235, 2473, 1290, 2227, 1282, 1695, 1576, 3230, 1705, 2001, 2468, 2361, 2287, 2121, 1619, 2313, 2633, 1388, 2373, 1493, 1851, 2661, 2222, 1384, 2682, 1285, 2064, 2333, 3103, 2017, 2601, 2436, 2214, 3314, 1936, 1292, 1417, 1284, 1378, 2547, 2980, 2354, 1506, 1754, 1494, 1580, 1959, 1261, 2656, 3844, 1271, 2408, 2935, 1336, 1954, 1425, 1279, 2070, 1443, 2305, 1495, 1495, 1332, 1916, 2253, 3142, 1552, 2577, 1415, 1278, 1434, 2791, 1623, 1940, 2731, 2309, 1375, 2491, 1451, 1976, 2099, 2002, 1937, 2952, 3309, 3253, 1681, 1902, 1532, 1761, 1353, 2473, 1602, 3365, 2563, 1485, 2709, 1679, 1355, 1782, 2278, 1476, 1921, 2629, 2242, 1414, 1791, 2734, 1902, 1299, 1481, 2582, 1536, 2556, 2875, 1439, 2157, 1739, 1822, 2823, 1961, 1398, 1790, 4231, 1491, 1361, 3073, 3701, 1839, 1710, 2915, 1771, 1442, 1484, 3108, 1465, 2231, 1811, 1613, 1630, 1663, 1582, 1806, 1383, 1856, 1400, 2065, 2142, 2910, 2524, 1482, 1964, 2094, 1475, 1383, 1392, 2688, 1777, 1529, 1399, 1357, 1951, 2271, 2499, 1523, 2066, 2426, 2694, 2054, 1609, 1340, 1318, 3097, 1727, 2093, 2818, 1453, 2974, 2407, 2552, 1548, 2073, 1420, 1323, 1386, 3334, 3015, 2310, 1344, 1568, 1842, 1864, 2047, 1327, 3940, 2036, 1793, 2728, 1413, 1688, 2327, 1367, 3155, 1318, 1465, 2990, 1462, 2042, 3919, 2183, 1819, 2339, 1613, 1673, 1443, 2270, 1407, 1393, 2010, 1589, 2621, 2457, 1502, 2315, 1902, 1376, 1346, 2051, 2141, 2809, 2398]
Balanced_Spheres = [1327, 3488, 1456, 1485, 2469, 2020, 1307, 2335, 1224, 1547, 1397, 1795, 1347, 2299, 1761, 1387, 2281, 1360, 2244, 1601, 1570, 1490, 2374, 1380, 1556, 1251, 1960, 2423, 2293, 1446, 1329, 1689, 1619, 1356, 2200, 1882, 1297, 1503, 1705, 2248, 1367, 1800, 1833, 2539, 2208, 1651, 1513, 1322, 1412, 1922, 2569, 3268, 1359, 1345, 1272, 2783, 1546, 1633, 1475, 1430, 1447, 2392, 1304, 1747, 1268, 1484, 1727, 1423, 1756, 1710, 1806, 1201, 1384, 1552, 1412, 2034, 1548, 2334, 1768, 1981, 3424, 1407, 1323, 1473, 2122, 1380, 1523, 1504, 2189, 2930, 1431, 1905, 1716, 1382, 2882, 1432, 1492, 2068, 2401, 2006, 1400, 2710, 1964, 1212, 1292, 2388, 1376, 2935, 1488, 1380, 2185, 1966, 1874, 1296, 1330, 2782, 2872, 1387, 2121, 2000, 1337, 1867, 2650, 2430, 1630, 1292, 1333, 2215, 1482, 1293, 1970, 1426, 2520, 1479, 2585, 1557, 2302, 2370, 2106, 2040, 2175, 1441, 2370, 1312, 1538, 1532, 1892, 1810, 1482, 2248]
Unbalanced_Spheres = [1277, 1605, 1511, 2266, 2243, 2111, 1333, 1383, 2731, 1611, 2384, 2057, 2611, 1291, 1682, 2016, 1527, 1258, 1528, 1486, 2409, 1313, 1346, 1282, 1872, 1406, 1509, 1571, 1452, 1381, 1328, 2515, 2097, 1276, 1434, 1481, 1747, 1839, 1923, 1344, 1323, 3019, 1948, 2410, 1415, 1697, 1588, 1247, 1392, 2709, 3262, 1730, 1447, 1546, 1725, 2569, 1637, 1452, 2353, 1322, 1347, 2622, 1495, 1335, 2235, 1376, 1451, 1289, 1402, 2904, 1347, 1462, 1684, 1414, 1743, 2276, 3110, 1555, 1292, 2127, 3315, 1390, 1601, 1639, 1357, 1404, 1492, 1553, 1436, 2239, 3619, 1953, 2498, 1294, 1451, 2568, 3372, 2171, 2515, 1599, 2635, 1422, 1550, 2064, 1726, 1436, 1334, 1462, 1401, 3068, 1711, 2078, 1325, 1342, 1377, 2585, 1445, 1525, 1179, 1849, 1355, 1490, 1982, 2285, 1261, 1355, 2552, 2831, 2423, 2714, 1544, 1404, 1423, 1371, 1565, 1990, 1690, 2308, 2372, 2872, 1435, 1407, 1812, 1387, 1380, 2248, 1340, 2012, 2363, 1485]
Pinwheel = [1366, 1477, 1829, 4347, 1321, 1419, 2216, 1438, 2369, 2034, 3056, 2306, 1424, 1301, 2254, 1739, 1413, 1663, 2072, 1441, 1398, 2327, 1210, 1320, 1228, 1423, 2292, 2563, 1411, 1299, 1436, 2330, 1975, 2408, 1202, 1237, 1682, 1890, 1570, 1356, 1417, 2125, 2355, 2069, 1501, 1423, 2548, 1478, 2004, 1596, 1763, 1458, 1270, 1908, 1222, 1357, 1888, 1438, 2223, 1141, 1857, 2498, 1440, 1427, 1280, 1466, 3001, 1648, 1359, 1378, 2367, 1764, 2201, 1953, 1400, 1842, 1579, 2033, 1456, 1574, 1521, 1245, 1397, 1500, 1976, 1730, 1492, 2701, 1385, 2263, 1876, 1629, 1945, 1965, 1513, 2384, 1439, 1202, 1451, 2024, 1227, 1405, 1708, 2469, 2758, 1389, 2301, 1945, 1335, 1911, 1373, 1421, 1850, 2466, 1269, 1766, 2060, 1266, 1519, 1289, 1937, 1703, 1664, 2436, 2111, 1504, 1347, 2598, 1495, 1779, 2146, 2288, 2506, 1692, 2796, 1895, 1382, 2234, 1552, 1460, 1419, 1518, 1783, 1991, 1369, 1461, 1831, 2635, 1732, 1976]

labels = [
    "Two Moons",
    "Two Circles",
    "Flame",
    "Pathbased",
    "Pinwheel",
    "Balanced Spheres",
    "Unbalanced Spheres",
    "Iris",
    "Wisconsin",
    "Wine",
    "Ionosphere",
    "Yeast",
    "Sonar",
    "Glass",
    "Vertebral",
    "Parkinson",
    "Banknote",
]

data = [
    Two_Moons,
    Two_Circles,
    Flame,
    Pathbased,
    Pinwheel,
    Balanced_Spheres,
    Unbalanced_Spheres,
    Iris,
    Wisconsin,
    Wine,
    Ionosphere,
    Yeast,
    Sonar,
    Glass,
    Vertebral,
    Parkinson,
    Banknote,
]

plt.figure(figsize=(15, 5.8))
box = plt.boxplot(
    data,
    tick_labels=labels,  # change to `labels=labels` if using matplotlib < 3.9
    patch_artist=True,
    showfliers=True,
)

for patch in box["boxes"]:
    patch.set_facecolor("#DCEEFB")
    patch.set_edgecolor("#1F5A8A")
    patch.set_linewidth(1.2)

for median in box["medians"]:
    median.set_color("#B22222")
    median.set_linewidth(1.8)

# Divider between the 7 synthetic datasets and 10 real-world datasets
plt.axvline(x=7.5, color="gray", linestyle=":", linewidth=1.2)

plt.title("NFE Distribution Across Datasets", fontsize=34, pad=12)
plt.xlabel("Datasets", fontsize=28)
plt.ylabel("NFE", fontsize=28)
plt.xticks(rotation=35, ha="right", fontsize=20)
plt.yticks(fontsize=20)
plt.grid(axis="y", linestyle="--", alpha=0.6)
plt.tight_layout()

# plt.savefig("nfe_boxplot.png", dpi=300, bbox_inches="tight")
plt.show()


    


##########Neighbor Cardinality Evaluation###################
############################################################
import matplotlib.pyplot as plt
import numpy as np

m_values = ["4", "8", "16", "32"]
nmi_values = [0.77,	0.70,	0.70,	0.01]

max_val = max(nmi_values)
max_mask = [v == max_val for v in nmi_values]
non_max_mask = [not m for m in max_mask]

x_idx = np.arange(len(m_values))

plt.figure(figsize=(7, 4.5))

# Red dashed line across all points
plt.plot(
    x_idx,
    nmi_values,
    linestyle="--",
    color="red",
    linewidth=2,
    zorder=2,
)

# Standard points (skyblue)
plt.scatter(
    x_idx[non_max_mask],
    np.array(nmi_values)[non_max_mask],
    s=25**2,  # matches markersize=25 area
    facecolor="skyblue",
    edgecolor="black",
    linewidth=1.5,
    zorder=3,
    label="Other m",
)

# Greatest value point(s) (gold)
plt.scatter(
    x_idx[max_mask],
    np.array(nmi_values)[max_mask],
    s=25**2,
    facecolor="gold",
    edgecolor="black",
    linewidth=1.5,
    zorder=4,
    label="Best NMI",
)

plt.title("Banknote", fontsize=34, pad=10)
plt.xlabel("Number of Neighbors (m)", fontsize=28)
plt.ylabel("NMI", fontsize=28)
plt.ylim(-0.09, 1.15)
plt.xticks(x_idx, m_values, ha="center", fontsize=24)
plt.yticks(fontsize=20)
plt.grid(True, linestyle="--", alpha=0.6, zorder=0)
plt.tight_layout()

# Optional: save for LaTeX
# plt.savefig("wine_nmi_m.png", dpi=300, bbox_inches="tight")
plt.show()