import torch
import numpy as np
import argparse
from lib.engine import get_model_optim, train, eval, eval_prob_features, save_model, test_eval
from lib.datasets import ADNI_dataset
import lib.datahandlers as DH
from scipy.spatial.distance import pdist, squareform
import torch.utils.data as data_utils
import time
import pickle


parser = argparse.ArgumentParser()
method = parser.add_argument("--method", type=str, default="")
epochs = parser.add_argument("--epochs", type=int, default=10)
batch_size = parser.add_argument("--batch-size", type=int, default=4)
data_path = parser.add_argument("--data-path", type=str, default="")
train_path = parser.add_argument("--train-path", type=str, default="")
val_path = parser.add_argument("--val-path", type=str, default="")
test_path = parser.add_argument("--test-path", type=str, default="")

arg = parser.parse_args()


# Fix random seed
np.random.seed(1)
torch.manual_seed(1)
torch.backends.cudnn.enabled = False

# Set Device
use_cuda = torch.cuda.is_available()
device = torch.device("cuda" if use_cuda else "cpu")

if __name__ == '__main__':


    def save_performance(epoch):
        # Save the round_time list to a file
        with open('representative_round_times'+ str(epoch) +'.pkl', 'wb') as f:
            pickle.dump(round_times, f)

        # Save the uncertainty_val_accs list to a file
        with open('representative_val_accs'+ str(epoch) +'.pkl', 'wb') as f:
            pickle.dump(val_accs, f)

        # Save the round_time list to a file
        with open('representative_best_rounds'+ str(epoch) +'.pkl', 'wb') as f:
            pickle.dump(best_rounds, f)

        # Save the random_val_accs list to a file
        with open('representative_bal_accs'+ str(epoch) +'.pkl', 'wb') as f:
            pickle.dump(bal_accs, f)

        if epoch % 2== 0:
            # Get the distribution of the classes sampled:
            labeled_idxs, labeled_data = dataset.get_labeled_data()
            class_distr = [0] * 2
            for idx in labeled_idxs:
                target = train_set[idx][1]
                class_distr[target] += 1

            # Save the distribution list to a file
            with open('representative_dist'+ str(epoch) +'.pkl', 'wb') as f:
                pickle.dump(class_distr, f)


    def find_dissimilar_features(features, unlabeled_idxs, uncertain_list, n):
        """ Find the 'n' most dissimilar samples among the '3n' most uncertain data points based on Euclidean distance """

        if not isinstance(uncertain_list, list):
            uncertain_list = [uncertain_list]

        # Filter the features tensor to only include features corresponding to the data point indices in the uncertain_list
        filtered_indices = [unlabeled_idxs.tolist().index(x) for x in uncertain_list]
        filtered_features = [features[idx] for idx in filtered_indices]

        # Calculate the pairwise Euclidean distances between the filtered features
        distances = torch.cdist(torch.stack(filtered_features), torch.stack(filtered_features))

        # Set the diagonal elements to infinity - don't compare the same data points' features to themselves
        distances.fill_diagonal_(np.inf)

        # Sort distances in descending order and get the corresponding indices
        dissimilar_indices = torch.argsort(distances.view(-1), descending=True)

        # Convert the flattened indices to 2D indices
        row_indices = dissimilar_indices // distances.size(1)
        col_indices = dissimilar_indices % distances.size(1)

        # Get the 'n' most dissimilar points
        dissimilar_indices = []
        for i in range(int(3*n), int((3*n) + n)):
            if row_indices[i] not in dissimilar_indices:
                dissimilar_indices.append(row_indices[i])
            else:
                dissimilar_indices.append(col_indices[i])
       
        # Get indices of the dissimilar features corresponding to the origincal pool
        keys = [uncertain_list[i] for i in dissimilar_indices]

        return keys


    def start_train(combined_dataset, epoch):

        # Load data
        train_loader = torch.utils.data.DataLoader(combined_dataset, batch_size=arg.batch_size, \
                shuffle=True, num_workers=5, pin_memory=True, drop_last=False)

        # Start training
        train_loss, train_acc = train(model, train_loader, optim)
        print("epoch, train loss and accuracy: ", epoch, train_loss, train_acc)


    # Query 10 labels at a time
    def query(n, unlabeled_idxs, unlabeled_data):
        """Query the most uncertain samples then return the most dissimilar ones based on euclidean distance"""
       
        # Load current unlabeled data
        data_loader = torch.utils.data.DataLoader(unlabeled_data, batch_size=arg.batch_size, \
            shuffle=True, num_workers=5, pin_memory=True, drop_last=False)
       
        # Make prediction probability on the entire unlabeled dataset
        probs, features = eval_prob_features(model, data_loader)

        # Calculate uncertainties
        uncertainties = probs.max(1)[0]

        # Get the most uncertain indices    
        uncertain_list = unlabeled_idxs[uncertainties.sort()[1][:(n*3)]]
       
        # Find the n most dissimilar/representative data points
        most_dissimilar_idxs = find_dissimilar_features(features, unlabeled_idxs, uncertain_list.tolist(), n)

        return most_dissimilar_idxs


    train_set = ADNI_dataset(arg.method, arg.train_path, mode='Train')
    validate_set = ADNI_dataset(arg.method, arg.val_path, mode='Validate')
    test_set = ADNI_dataset(arg.method, arg.test_path, mode='Test')
    initial_set = ADNI_dataset(arg.method, arg.data_path, mode='Initial')

    dataset = DH.DataHandler(train_set)
    model, optim = get_model_optim(arg.method, device)

   
    print("Round 0")
 
    # Load validation set
    validate_loader = torch.utils.data.DataLoader(validate_set, batch_size=arg.batch_size, \
            shuffle=True, num_workers=5, pin_memory=True, drop_last=False)
   

    # Load the initial model
    checkpoint = torch.load("saved_model/"+"InitialModel"+'.pth.tar')
    model.load_state_dict(checkpoint['state_dict'])
    model = model.to(device)

    # Get Budget
    percent = 30 # Note: this is the budget AFTER accounting for the initial set (possibly 10% or 5%)
    unlabeled_idxs, unlabeled_data = dataset.get_unlabeled_data() 
    budget = dataset.get_budget(percent)
    print("The budget allocated is", budget)

    round_times = []
    best_rounds = []
    val_accs = []
    bal_accs = []
    best_acc, best_loss = 0.0, 9.9

    n = 22
   
    start_time = time.time()
    for rd in range(1, arg.epochs+1):
        print(f"Round {rd}")
        round_time = time.time()

       
        # Run till you exhaust the unlabeled set
        if len(unlabeled_idxs) > int(n/3):

            if budget <= 0:
                print("Exhausted the budget")
                break

            query_idxs = query(n, unlabeled_idxs, unlabeled_data)

            # update labels
            dataset.update(query_idxs)

            # update budget
            budget -= len(query_idxs)

             # get labels set for training
            labeled_idxs, labeled_data = dataset.get_labeled_data()

            # combine initial and labeled sets
            combined_dataset = data_utils.ConcatDataset([initial_set, labeled_data])

            # train model on newly queried labels
            start_train(combined_dataset, rd)
           
            # calculate accuracy -> move to end of loop later
            val_loss, val_acc, val_bacc = eval(model, validate_loader)
            val_accs.append(val_acc)
            bal_accs.append(val_acc)

            print("validation loss, accuracy, balanced: ", val_loss, val_acc, val_bacc)
            # save the model with the least validation loss
            if val_loss < best_loss:
                save_model(model, best_loss=True, checkpt_fname="rep")
                best_loss = val_loss
                best_rounds.append(rd)

            save_model(model, best_loss=True, checkpt_fname="rep"+str(rd))
            save_performance(rd)


            unlabeled_idxs, unlabeled_data = dataset.get_unlabeled_data()
            print("current unlabeled data indices and handler", unlabeled_idxs, unlabeled_data)
       

        else:
            print("exhausted all the unlabeled data")
            break

       
        end_round_time = time.time()
        round_total_time = end_round_time - round_time
        round_times.append(round_total_time)
        print("Total time taken this round:", round_total_time)

    end_time = time.time()
    total_time = end_time - start_time
    print("Total time taken for uncertainty active training:", total_time)    

    # save the round_time list to a file
    with open('representative_round_times.pkl', 'wb') as f:
        pickle.dump(round_times, f)

    # save the uncertainty_val_accs list to a file
    with open('representative_val_accs.pkl', 'wb') as f:
        pickle.dump(val_accs, f)

    # save the round_time list to a file
    with open('representative_best_rounds.pkl', 'wb') as f:
        pickle.dump(best_rounds, f)

    # save the random_val_accs list to a file
    with open('representative_bal_accs.pkl', 'wb') as f:
        pickle.dump(bal_accs, f)


    # get the distribution of the classes sampled:
    labeled_idxs, labeled_data = dataset.get_labeled_data()
    class_distr = [0] * 2
    print("class distr currently", class_distr)
    for idx in labeled_idxs:
        print("iterating the samples selected")
        target = train_set[idx][1]
        print("this is how the target looks like", target)
        class_distr[target] += 1
        print("this is how the class distribution list currently looks like", class_distr)


    # save the distribution list to a file
    with open('representative_dist.pkl', 'wb') as f:
        pickle.dump(class_distr, f)

