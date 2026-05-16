
import os
import pandas as pd
"""Generate a TSV File of subjects/images in the dataset along with its path in the system"""


# Example image name: sub-ADNI041S1002_ses-M36_T1w_space-MNI152NLin2009cSym_desc-Crop_res-1x1x1_T1w.nii
caps_dir = "CAPS"   # caps_dir = "/path/to/CAPSTest"

# Read the TSV file with the labels - downloaded from the ADNI LONI Database (Corresponding to your dataset)
df = pd.read_csv("consistency.tsv", delimiter='\t')

# Add a new column to the DataFrame for the image path
df["image_path"] = ""

# Define the columns to keep
#columns_to_keep = ["participant_id", "session_id", "age_bl", "sex", "diagnosis_sc",  "image_path"]
columns_to_keep = ["participant_id", "session_id", "age_bl", "diagnosis_sc",  "image_path"]


# Create a new DataFrame with only the columns you need
new_df = pd.DataFrame(columns=columns_to_keep, dtype=object)

# Loop over the rows in the DataFrame and populate the image_path column
for i, row in df.iterrows():
    participant_id = row["participant_id"]
    session_id = row["session_id"]
    age_bl = row["age_bl"]
    #sex = row["sex"]
    diagnosis_sc = row["diagnosis_sc"]

    # Example linux absolute path: /mnt/c/Users/ridap/Downloads/deep-active-learning-main/deep-active-learning-main/CAPSTest/CAPSTest/subjects/sub-ADNI041S1002/ses-M36/t1_linear/sub-ADNI041S1002_ses-M36_T1w_space-MNI152NLin2009cSym_desc-Crop_res-1x1x1_T1w.nii.gz
    image_path = os.path.join("D:\\ADNIData\\DissertationImplementationCode\\DissertationImplementationCode\\deep-active-learning-main", caps_dir, "subjects", participant_id, session_id, "t1_linear", participant_id + "_" + session_id + "_T1w_space-MNI152NLin2009cSym_desc-Crop_res-1x1x1_T1w.nii.gz")
    if os.path.exists(image_path):
        # Handle ADNI1's different diagnostic criteria
        if row["diagnosis_sc"] == "LMCI" or row["diagnosis_sc"] == "MCI":
            continue
        else:
            # Add the relevant columns to the new DataFrame
            #new_row = {"participant_id": participant_id, "session_id": session_id, "age_bl": age_bl, "sex":sex, "diagnosis_sc": diagnosis_sc,  "image_path": image_path}
            new_row = {"participant_id": participant_id, "session_id": session_id, "age_bl": age_bl, "sex":sex, "diagnosis_sc": diagnosis_sc,  "image_path": image_path}
            # Append the modified row to the new_df DataFrame
            new_df = new_df.append(new_row, ignore_index=True)


# Save the updated TSV file
new_df.to_csv("D:\\ADNIData\\DissertationImplementationCode\\DissertationImplementationCode\\consistency_path.tsv", sep='\t', index=False)

