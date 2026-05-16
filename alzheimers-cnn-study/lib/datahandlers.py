import numpy as np
import copy

class DataHandler:
    def __init__(self, train_set):

        self.X_train = train_set        

        # the size of the pool - the unlabaled data from which the model will query 
        self.n_pool = train_set.__len__()

        # list of indices all set to false - holds the state of the datapoint The state is set to True if the data point is to be treated as a labeled point. Initially, all data points in the pool are unlabeled.
        self.labeled_idxs = np.zeros(self.n_pool, dtype=bool)
        
    def initialize_labels(self, num):
        """This function sets the points in the train set that are to be trained with labels first"""
        # generate a random initial labeled pool
        tmp_idxs = np.arange(self.n_pool)
        np.random.shuffle(tmp_idxs)
        # set the correspnding indices to true for labelling
        self.labeled_idxs[tmp_idxs[:num]] = True
        indices = [i for i, val in enumerate(self.labeled_idxs) if val]
        print("the labels that were just initialized are", indices)
        
    
    def set_labeled(self, n):
        """only used with ssl techniques instead of initialise labels"""
        # generate a random initial labeled pool
        tmp_idxs = np.arange(self.n_pool)
        np.random.shuffle(tmp_idxs)
        # set the correspnding indices to true for labelling
        self.labeled_idxs[tmp_idxs[:n]] = True
        indices = [i for i, val in enumerate(self.labeled_idxs) if val]
        print("the labels that were just initialized are", indices)
        return indices

    def get_labeled_data(self):
        # current labeled samples in the pool
        labeled_idxs = np.arange(self.n_pool)[self.labeled_idxs]
        # get the entire mapping of the train set - the rows of samples
        MAPPING = self.X_train.MAPPING
        # create a dataframe using initialised list of labels
        label_MAPPING = MAPPING.iloc[labeled_idxs]
        # create a deep copy of the current train
        dataset_copy = copy.deepcopy(self.X_train)
        # set the mapping of the copy to the new labeled set
        dataset_copy.MAPPING = label_MAPPING
        # update the length of the deep copy
        return labeled_idxs, dataset_copy
    
    def get_unlabeled_data(self):
        """Create a new dataset of the current unlabeled dataset"""        
        # get the unlabeled indices 
        unlabeled_idxs = np.arange(self.n_pool)[~self.labeled_idxs]
        # get mapping of the train set
        MAPPING = self.X_train.MAPPING
        # create unlabeled dataset
        unlabel_MAPPING = MAPPING.iloc[unlabeled_idxs]
        # create a deep copy of the current train 
        dataset_copy = copy.deepcopy(self.X_train)
        # set the mapping to the new unlabeled dataset
        dataset_copy.MAPPING = unlabel_MAPPING
        return unlabeled_idxs, dataset_copy
    
    def get_budget(self, percent):
        """ Computes the budget for active learning given the percentage of the train set to assign. """
        budget = (percent/100) * self.n_pool
        return budget
    
    def update(self, pos_idxs):
        """Update the `labeled_idxs` attribute of the `dataset` object by setting the indices in `pos_idxs` to True."""
        self.labeled_idxs[pos_idxs] = True
        
