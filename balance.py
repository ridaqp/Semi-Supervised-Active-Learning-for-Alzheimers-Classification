
import pandas as pd
import numpy as np
from sklearn.utils import shuffle
import random
import torch

# Fix random seed
np.random.seed(1)
torch.manual_seed(1)
torch.backends.cudnn.enabled = False

# Load the TSV file into a pandas dataframe
df = pd.read_csv('consistency_path.tsv', delimiter='\t')

# Remove all participants that aren't AD and NC
df = df[(df['diagnosis_sc'] == 'AD') | (df['diagnosis_sc'] == 'CN')]

columns_to_keep = ["participant_id", "session_id", "age_bl", "sex", "diagnosis_sc", "image_path"]

unique_participants_df = pd.read_csv('unique_participants_quality.tsv', delimiter='\t')

# Shuffle participants
unique_participants_df = shuffle(unique_participants_df)

# Total number of participants
num_participants = len(unique_participants_df)

# Number of participants to assign to train set
num_train = int(0.5 * num_participants) # 10% for initial train
print("number of participants to add to the train df", num_train)
num_per_class = int(num_train/2)
print(num_per_class)

unique_participants_df = unique_participants_df.loc[:, columns_to_keep]
print("total number of participants",len(unique_participants_df)) 

train_df_ad = unique_participants_df[unique_participants_df['diagnosis_sc'] == 'AD'].sample(n=num_per_class)
train_df_cn = unique_participants_df[unique_participants_df['diagnosis_sc'] == 'CN'].sample(n=num_per_class)

print("number of ad and cn participants in the train set respectively", len(train_df_ad['participant_id'].unique()), len(train_df_cn['participant_id'].unique()))
train_df = pd.concat([train_df_ad, train_df_cn])

# Get list of participant in train_df
selected_participants = train_df['participant_id'].unique()
print("the number of participants in train df", len(selected_participants))

# Filter rows in df that belong to selected participants i.e., add back all the sessions belonging to the participant
filtered_df = df[df['participant_id'].isin(selected_participants)]

# Remove participants just added to the train set
mask = unique_participants_df['participant_id'].isin(selected_participants)
unique_participants_df = unique_participants_df[~mask]

# Number of participants to add to next train set
num_trainn = int(0.75 * num_participants)   # 70% (+10%) for train 

# Create dataframe for next train set
trainn_participants = unique_participants_df[:num_trainn]

# Add back all the sessions belonging to the next train participants
selected_participants = trainn_participants['participant_id'].unique()
trainn_df = df[df['participant_id'].isin(selected_participants)]
print("the number of participants in trainn df", len(selected_participants))

# Number of participants to assign to validate set
num_val = int(0.1 * num_participants)   # 10% for validation

# Create dataframe for validation set
val_participants = unique_participants_df[num_trainn:num_val+num_trainn]

# Add back all the sessions belonging to the validation participants
selected_participants = val_participants['participant_id'].unique()
val_df = df[df['participant_id'].isin(selected_participants)]
print("the number of participants in validate df", len(selected_participants))

# Create dataframe for test set
test_participants = unique_participants_df[num_val+num_trainn:]

# Add back all the sessions belonging to the test participants
selected_participants = test_participants['participant_id'].unique()
test_df = df[df['participant_id'].isin(selected_participants)]
print("the number of participants in test df", len(selected_participants))


columns_to_keep = ["participant_id", "session_id", "age_bl", "diagnosis_sc", "image_path"]

# Save DFs to their corresponding DFs
filtered_df = filtered_df.loc[:, columns_to_keep]
filtered_df.to_csv('final_init_5.tsv', sep='\t', index=False)
trainn_df = trainn_df.loc[:, columns_to_keep]
trainn_df.to_csv('final_train_5.tsv', sep='\t', index=False)
val_df = val_df.loc[:, columns_to_keep]
val_df.to_csv('final_val.tsv', sep='\t', index=False)
test_df = test_df.loc[:, columns_to_keep]
test_df.to_csv('final_test.tsv', sep='\t', index=False)









