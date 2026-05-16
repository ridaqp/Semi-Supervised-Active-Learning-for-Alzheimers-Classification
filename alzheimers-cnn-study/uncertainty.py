import torch
import numpy as np
import argparse
from lib.engine import get_model_optim, train, eval, eval_prob, save_model
from lib.datasets import ADNI_dataset
import lib.datahandlers as DH
import time
import pickle
import torch.utils.data as data_utils

parser = argparse.ArgumentParser()
method = parser.add_argument("--method", type=str, default="")
epochs = parser.add_argument("--epochs", type=int, default=10)
batch_size = parser.add_argument("--batch-size", type=int, default=4)
data_path = parser.add_argument("--data-path", type=str, default="")
train_path = parser.add_argument("--train-path", type=str, default="")
val_path = parser.add_argument("--val-path", type=str, default="")
test_path = parser.add_argument("--test-path", type=str, default="")


arg = parser.parse_args()

checkpt_fname = "uncertainty"

# Fix random seed
np.random.seed(1)
torch.manual_seed(1)
torch.backends.cudnn.enabled = False

# Set device
use_cuda = torch.cuda.is_available()
device = torch.device("cuda" if use_cuda else "cpu")


if __name__ == '__main__':

    def save_performance(epoch):

        # save the uncertainty_val_accs list to a file
        with open('uncertainty_val_accs' + str(epoch) +'.pkl', 'wb') as f:
            pickle.dump(uncertainty_val_accs, f)

        # save the uncertainty_val_accs list to a file
        with open('uncertainty_bal_accs' + str(epoch) + '.pkl', 'wb') as f:
            pickle.dump(uncertainty_bal_accs, f)

        # save the round_time list to a file
        with open('uncertainty_round_times' + str(epoch) + '.pkl', 'wb') as f:
            pickle.dump(round_times, f)

        # save the round_time list to a file
        with open('uncertainty_best_rounds' + str(epoch) + '.pkl', 'wb') as f:
            pickle.dump(best_rounds, f)

        if epoch%2 == 0:
                # get the distribution of the classes sampled: 
            labeled_idxs, labeled_data = dataset.get_labeled_data()
            class_distr = [0] * 2
            for idx in labeled_idxs:
                target = train_set[idx][1]
                class_distr[target] += 1

            # save the distribution list to a file
            with open('uncertainty_dist' + str(epoch) +'.pkl', 'wb') as f:
                pickle.dump(class_distr, f)

    def start_train(labeled_data, epoch):

        # load train data 
        train_loader = torch.utils.data.DataLoader(labeled_data, batch_size=arg.batch_size, \
                shuffle=True, num_workers=5, pin_memory=True, drop_last=False)

        # start training 
        train_loss, train_acc = train(model, train_loader, optim)
        print("epoch, train loss and accuracy: ", epoch, train_loss, train_acc)


    def query(model, n, unlabeled_data):
            
        # load current unlabeled data
        data_loader = torch.utils.data.DataLoader(unlabeled_data, batch_size=arg.batch_size, \
            shuffle=True, num_workers=5, pin_memory=True, drop_last=False)
        
        # make prediction probability on the entire unlabeled dataset
        probs = eval_prob(model, data_loader)

        print("probs", probs)
        # calculate uncertainties
        uncertainties = probs.max(1)[0]
        print("uncertainties", uncertainties)
        # return the most uncertain indices
        return unlabeled_idxs[uncertainties.sort()[1][:n]]
    
    print("Round 0")
    train_set = ADNI_dataset(arg.method, arg.train_path, mode='Train')
    validate_set = ADNI_dataset(arg.method, arg.val_path, mode='Validate')
    test_set = ADNI_dataset(arg.method, arg.test_path, mode='Test')
    initial_set = ADNI_dataset(arg.method, arg.data_path, mode='Initial')

    # get the data handlers
    dataset = DH.DataHandler(train_set)
    # get model and optimizer
    model, optim = get_model_optim(arg.method, device)
    model = model.to(device)

    # load initial data 
    initial_loader = torch.utils.data.DataLoader(initial_set, batch_size=arg.batch_size, shuffle=True, num_workers=5, pin_memory=True, drop_last=False)

    # load validation set 
    validate_loader = torch.utils.data.DataLoader(validate_set, batch_size=arg.batch_size, \
            shuffle=True, num_workers=5, pin_memory=True, drop_last=False)


    # load the initial model
    # checkpoint = torch.load("saved_model/"+"InitialModel"+'.pth.tar')
    checkpoint = torch.load("saved_model/"+"uncertainty_best_loss"+'.pth.tar')
    model.load_state_dict(checkpoint['state_dict'])
    model = model.to(device)
    
    # initialise validation params
    uncertainty_val_accs = []
    uncertainty_bal_accs = []
    best_acc, best_loss = 0.0, 9.9

    # Get Budget
    percent = 30 # Note: this is the budget AFTER accounting for the initial set (possibly 10% or 5%)
    unlabeled_idxs, unlabeled_data = dataset.get_unlabeled_data() 
    budget = dataset.get_budget(percent)
    print("The budget allocated is", budget)

    round_times = []
    best_rounds = []

    # Perform active learning for 10 rounds:
    start_time = time.time()
    for rd in range(1, arg.epochs+1):
        print(f"Round {rd}")
        round_time = time.time()

        # the number of unlabeled data should at least be greater or equal to the number of labels that you've chosen to add to the  
        if len(unlabeled_idxs) > 0:

            if budget <= 0:
                print("Exhausted the budget")
                break

            # query -> find uncertainties on the entire unlabeled set
            query_idxs = query(model, 22, unlabeled_data)

            # update labels
            dataset.update(query_idxs)

            # update budget
            budget -= len(query_idxs)
            # get labels set for training
            labeled_idxs, labeled_data = dataset.get_labeled_data()

            # combine initial and labeled sets
            combined_dataset = data_utils.ConcatDataset([initial_set, labeled_data])

            if len(labeled_data) > 0:

                # train model on newly queried labels + the previous labeled data
                start_train(combined_dataset, rd)

                # calculate validation accuracy
                val_loss, val_acc, val_bacc = eval(model, validate_loader)
                uncertainty_val_accs.append(val_acc)
                uncertainty_bal_accs.append(val_bacc)
                print("validation loss, accuracy, balanced: ", val_loss, val_acc, val_bacc)

                # save the model with the least validation loss 
                if val_loss < best_loss:
                    save_model(model, best_loss=True, checkpt_fname="uncertainty")
                    best_loss = val_loss
                    best_rounds.append(rd)

                save_model(model, best_loss=False, checkpt_fname="uncertainty"+str(rd))    
                save_performance(rd)
            
            # get unlabeled data for next round
            unlabeled_idxs, unlabeled_data = dataset.get_unlabeled_data()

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

    # save the uncertainty_val_accs list to a file
    with open('uncertainty_val_accs.pkl', 'wb') as f:
        pickle.dump(uncertainty_val_accs, f)

     # save the uncertainty_val_accs list to a file
    with open('uncertainty_bal_accs.pkl', 'wb') as f:
        pickle.dump(uncertainty_bal_accs, f)

    # save the round_time list to a file
    with open('uncertainty_round_times.pkl', 'wb') as f:
        pickle.dump(round_times, f)

    # save the round_time list to a file
    with open('uncertainty_best_rounds.pkl', 'wb') as f:
        pickle.dump(best_rounds, f)

    # get the distribution of the classes sampled: 
    labeled_idxs, labeled_data = dataset.get_labeled_data()
    class_distr = [0] * 2
    for idx in labeled_idxs:
        target = train_set[idx][1]
        class_distr[target] += 1

    # save the distribution list to a file
    with open('uncertainty_dist.pkl', 'wb') as f:
        pickle.dump(class_distr, f)

