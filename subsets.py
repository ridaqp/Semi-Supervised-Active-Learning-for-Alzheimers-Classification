
import os
import shutil

"""Split BIDS set into subsets"""

src_dir = 'D:\BIDS'
dest_dir = "D:\\"

# create the destination directory if it doesn't exist
if not os.path.exists(dest_dir):
    os.makedirs(dest_dir)

batch_size = 100 #each subset = 100 subjs

# loop over the subject directories in the source directory
for i, subj_dir in enumerate(sorted(os.listdir(src_dir))):
    # check if the subject directory is valid
    if subj_dir.startswith("sub-") and os.path.isdir(os.path.join(src_dir, subj_dir)):
        # compute subset number
        batch_num = i // batch_size + 1
       
        # set the destination batch directory path
        batch_dir = os.path.join(dest_dir, "bids{}".format(batch_num))     
        if not os.path.exists(batch_dir):
            os.makedirs(batch_dir)
       
        # set the source and dest subject directory path
        subj_path = os.path.join(src_dir, subj_dir)       
        dest_path = os.path.join(batch_dir, subj_dir)
       
        # finally, move the subject directory to the destination directory
        shutil.move(subj_path, dest_path)
