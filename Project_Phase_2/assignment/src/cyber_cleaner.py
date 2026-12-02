
import pandas as pd
import numpy as np
import glob
import json
from sklearn.preprocessing import LabelEncoder

# Files this pipeline writes itself; they must never be re-read as raw input.
OUTPUT_FILES = {"clean_cyber_data.csv", "processed_data.csv"}

# --- STEP 1: DATA INGESTION AND MERGING ---
# Searching for all CSV files (Monday to Friday) in the folder and merging them into one table.
print("Merging datasets, please wait...")
all_files = [f for f in glob.glob("*.csv") if f not in OUTPUT_FILES]
if not all_files:
    raise SystemExit("No raw CIC-IDS2017 CSV files found in the current folder.")
li = []

for filename in all_files:
    # Using 'cp1252' encoding to prevent character errors during data ingestion.
    df_temp = pd.read_csv(filename, index_col=None, header=0, encoding='cp1252')
    li.append(df_temp)

# Combining all separate files into a single master dataframe.
df = pd.concat(li, axis=0, ignore_index=True)
print(f"Total {len(df)} rows of raw data loaded successfully.")

# --- STEP 2: DATA CLEANING AND STANDARDIZATION ---
# Stripping hidden white spaces from column names to prevent KeyError.
df.columns = df.columns.str.strip()

# Dropping missing (NaN) values to maintain data integrity.
df.dropna(inplace=True)

# Replacing 'Infinite' (inf) values often found in cybersecurity logs with NaN and removing them.
# This step is critical to prevent the machine learning model from crashing.
df.replace([np.inf, -np.inf], np.nan, inplace=True)
df.dropna(inplace=True)

print("Data cleaning completed: Missing and infinite values have been removed.")

# --- STEP 3: CATEGORICAL TO NUMERICAL TRANSFORMATION ---
# Transforming text labels (e.g., 'DDoS', 'Benign') into numerical values using LabelEncoder.
le = LabelEncoder()
df['Label'] = le.fit_transform(df['Label'])

print("Feature encoding completed successfully!")
print("Encoded Label Mapping:")
label_mapping = {int(code): str(name) for code, name in enumerate(le.classes_)}
print(label_mapping)

# Save the code -> name mapping so training can group attacks by NAME.
# Codes depend on which raw files were loaded, so they must not be hard-coded.
with open('label_mapping.json', 'w', encoding='utf-8') as f:
    json.dump(label_mapping, f, ensure_ascii=False, indent=2)
print("Label mapping saved as 'label_mapping.json'.")

# --- STEP 4: FINAL DATA EXPORT ---
# Saving the cleaned and processed dataset as 'clean_cyber_data.csv' for the next phase.
print("Preparing the finalized file...")
df.to_csv('clean_cyber_data.csv', index=False)

print("SUCCESS: File saved as 'clean_cyber_data.csv'.")
print("You can now find the processed dataset in your project folder.")

