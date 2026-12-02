import argparse
import json
import os
import sys

import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, ConfusionMatrixDisplay


# 1. Loading Data and Defining Features

parser = argparse.ArgumentParser(description="Train the grouped intrusion detection model.")
parser.add_argument("--input", "-i", default="processed_data.csv",
                    help="Processed CSV from feature_engineering.py (default: processed_data.csv).")
parser.add_argument("--labels", default="label_mapping.json",
                    help="Code -> name mapping written by cyber_cleaner.py, used when labels are numeric.")
parser.add_argument("--no-show", action="store_true",
                    help="Do not open the plot window (the PNG is still saved).")
args = parser.parse_args()

if not os.path.exists(args.input):
    sys.exit(f"Error: '{args.input}' not found. Run feature_engineering.py first.")

# Load the pre-processed CSV file into a pandas DataFrame.
df = pd.read_csv(args.input)

# Define the list of feature columns to use for training.
# These specific features focus on statistical properties of the traffic flow:
selected_features = [
    'Packet Length Std', # Standard deviation of packet lengths
    'Total Length of Bwd Packets', # Total size of packets sent by the server/destination
    'Subflow Bwd Bytes', # Bytes in the backward direction for the subflow
    'Init_Win_bytes_forward', # TCP Window size
    'Total Length of Fwd Packets', # Total size of packets sent by the attacker/source
    'Packet Length Variance', # Variance of packet size
    'Flow Duration', # How long the connection lasted
    'Bwd Packet Length Max', # Largest packet sent backward
    'Bwd Packet Length Mean' # Average packet size sent backward
]


# Label codes from LabelEncoder depend on WHICH raw files were loaded
# (e.g. the Wednesday-only sample has 5 classes, the full dataset has 15),
# so attacks are grouped by their NAME, never by a hard-coded number.

# Alphabetical LabelEncoder order of all 15 classes in the full CIC-IDS2017 dataset.
# Only used as a fallback when labels are numeric and no label_mapping.json exists.
FULL_DATASET_LABELS = [
    'BENIGN', 'Bot', 'DDoS', 'DoS GoldenEye', 'DoS Hulk', 'DoS Slowhttptest',
    'DoS slowloris', 'FTP-Patator', 'Heartbleed', 'Infiltration', 'PortScan',
    'SSH-Patator', 'Web Attack Brute Force', 'Web Attack Sql Injection', 'Web Attack XSS',
]


def to_label_names(labels):
    """Return the labels as text names (accepts text or numeric labels)."""
    if not pd.api.types.is_numeric_dtype(labels):
        return labels.astype(str).str.strip()
    if os.path.exists(args.labels):
        with open(args.labels, encoding='utf-8') as f:
            mapping = {int(k): v for k, v in json.load(f).items()}
        print(f"Using label names from '{args.labels}'.")
    else:
        mapping = dict(enumerate(FULL_DATASET_LABELS))
        print(f"'{args.labels}' not found; assuming the full 15-class CIC-IDS2017 encoding.")
    return labels.map(mapping).fillna('UNKNOWN')


# Define a helper function to reduce the number of target classes.
# Some classes are very similar (e.g., DoS Hulk vs DoS GoldenEye), so we group them
# to make the model more robust and easier to interpret.
def group_labels(name):
    if name == 'BENIGN':
        return 0  # Benign
    if name == 'DDoS' or name.startswith('DoS'):
        return 1  # DoS (Grouped)
    if name == 'PortScan':
        return 2  # PortScan
    if name in ('FTP-Patator', 'SSH-Patator'):
        return 3  # Brute Force (FTP/SSH)
    if name.startswith('Web Attack'):
        return 4  # Web Attack (Grouped)
    if name == 'Bot':
        return 5  # Bot
    return -1     # Drop (Heartbleed/Infiltration)


print("Grouping labels...")
# Apply the grouping logic to the original 'Label' column to create 'New_Label'
df['New_Label'] = to_label_names(df['Label']).apply(group_labels)

# Filter the DataFrame:
# We remove rows where New_Label is -1. This cleans the dataset of
# rare attack types that we chose not to classify.
df = df[df['New_Label'] != -1]

# Stratified splitting needs at least 2 rows per class.
counts = df['New_Label'].value_counts()
too_small = counts[counts < 2].index
if len(too_small):
    df = df[~df['New_Label'].isin(too_small)]

if df['New_Label'].nunique() < 2:
    sys.exit("Error: need at least two classes to train. Check the input data.")

# Define X and y using the NEW label
X = df[selected_features]
y = df['New_Label']

# Human-readable names for groups 0-5. Only the groups present in the data
# are reported (the sample data, for example, contains only Benign and DoS).
ALL_CLASS_NAMES = ['Benign', 'DoS', 'PortScan', 'Brute Force', 'Web Attack', 'Bot']
present_labels = sorted(y.unique())
class_names = [ALL_CLASS_NAMES[i] for i in present_labels]
print(f"Classes in this dataset: {', '.join(class_names)} ({len(df)} rows)")


# Split data into Training and Testing sets.
# test_size=0.2: 80% of data for training, 20% for testing.
# random_state=42: Ensures the split is reproducible (same rows every time you run it).
# stratify=y: important for Intrusion Detection.
# It ensures that the proportion of attacks (e.g., 1% Botnets) is preserved
# in both the training set and the test set. Without this, the test set might
# miss a rare attack entirely.
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print("Training Random Forest on Grouped Data...")

# Initialize the Random Forest Classifier
rf_model = RandomForestClassifier(  
    n_estimators=100, # Create 100 decision trees (standard starting point)
    class_weight='balanced', # Adjusts weights inversely proportional to class frequencies.
                             # This helps the model pay more attention to rare attacks (like Web Attacks)
                             # and not just bias towards 'Benign' traffic which is usually the majority.
    random_state=42,         # Ensures reproducible results
    n_jobs=-1                # Uses all available CPU cores for faster training
)
rf_model.fit(X_train, y_train)


# Use the trained model to predict labels for the unseen test set
y_pred = rf_model.predict(X_test)

print("\n--- Evaluation Results (Grouped) ---")

# Classification Report:
# Shows Precision (accuracy of positive predictions), Recall (sensitivity), and F1-Score.
# We use target_names so the report shows 'DoS', 'Benign' etc., instead of 0, 1.
print(classification_report(y_test, y_pred, labels=present_labels, target_names=class_names, zero_division=0))

# Plotting the confusion matrix
cm = confusion_matrix(y_test, y_pred, labels=present_labels)
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=class_names)

fig, ax = plt.subplots(figsize=(10, 8))
disp.plot(cmap='Blues', ax=ax)
plt.title(f'Confusion Matrix ({len(class_names)} Grouped Classes)')

# Save the figure, then display the plot window (unless --no-show).
plt.savefig('confusion_matrix.png', dpi=150, bbox_inches='tight')
print("Confusion matrix saved as 'confusion_matrix.png'.")
if not args.no_show:
    plt.show()
