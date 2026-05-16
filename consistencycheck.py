import os
import pandas as pd
import numpy as np

""" Create an updated TSV that only has info. about subjects present in our CAPS dataset """

# Read the original CSV file 
df = pd.read_csv("merged.tsv", delimiter='\t')

# list of subjects present in the tsv
original_subjects = df['participant_id'].tolist()

# List of the subject IDs that are present in the CAPS directory:
caps_directory = 'CAPS/subjects'
caps_subjects = []
for subject_dir in os.listdir(caps_directory):
    if os.path.isdir(os.path.join(caps_directory, subject_dir)):
        caps_subjects.append(subject_dir)
print("number of subjects in my caps directory",caps_subjects, len(caps_subjects))
print("number of subjects in original tsv",len(original_subjects))


# Save common subjects between merge tsv and our downloaded dataset
common_subjects = list(set(original_subjects) & set(caps_subjects))
new_df = df[df['participant_id'].isin(common_subjects)]

print(new_df)
print("Number of common subjects", len(common_subjects))

""" Drop subjects that don't have consistent diagnosis over all their sessions """
new_df = new_df.sort_values(['participant_id', 'session_id'])

diagnosis_dict = {}
for index, row in new_df.iterrows():
    subject = row['participant_id']
    diagnosis = row['diagnosis_sc']
    
    if subject not in diagnosis_dict:
        diagnosis_dict[subject] = []
    
    diagnosis_dict[subject].append(diagnosis)

consistent_subjects = []
for subject in diagnosis_dict:
    diagnoses = diagnosis_dict[subject]
    
    if all(d == diagnoses[0] for d in diagnoses):
        consistent_subjects.append(subject)

consistent_df = new_df[new_df['participant_id'].isin(consistent_subjects)]
print(consistent_df)
original_subjects = consistent_df['participant_id'].tolist()
print("number of subjects that have consistent diagnosis", len(set(original_subjects)))

consistent_df.to_csv('consistency.tsv', sep='\t', index=False)
