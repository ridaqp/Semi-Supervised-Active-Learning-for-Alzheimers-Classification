

import time
import torch
import numpy as np
import argparse
from lib.engine import get_model_optim, train, eval, eval_prob, save_model, test_eval
from lib.datasets import ADNI_dataset
import lib.datahandlers as DH
import torch.nn.functional as F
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


# device
use_cuda = torch.cuda.is_available()
device = torch.device("cuda" if use_cuda else "cpu")
print(device)
if __name__ == '__main__':

    # Define the confidence threshold
    p_cutoff = 0.95

    # define data sets
    train_set = ADNI_dataset(arg.method, arg.train_path, mode='Train')
    validate_set = ADNI_dataset(arg.method, arg.val_path, mode='Validate')
    test_set = ADNI_dataset(arg.method, arg.test_path, mode='Test')
    initial_set = ADNI_dataset(arg.method, arg.data_path, mode='Initial')

    # load initial  data
    train_loader = torch.utils.data.DataLoader(train_set, batch_size=arg.batch_size, \
            shuffle=True, num_workers=5, pin_memory=True, drop_last=False)

    validate_loader = torch.utils.data.DataLoader(validate_set, batch_size=arg.batch_size, \
        shuffle=True, num_workers=5, pin_memory=True, drop_last=False)


    # get data handler for the train set
    dataset = DH.DataHandler(train_set)
    # get model and optimizer
    model, optim = get_model_optim(arg.method, device)

    # get budget
    percent = 30 # Note: this is the budget AFTER accounting for the initial set (possibly 10% or 5%)
    unlabeled_idxs, unlabeled_data = dataset.get_unlabeled_data() 
    budget = dataset.get_budget(percent)
    # half the budget
    budget /= 2

    # initialize labelled data
    dataset.initialize_labels(num = int(budget))
    _, labeled_data = dataset.get_labeled_data()
    combined_dataset = data_utils.ConcatDataset([initial_set, labeled_data])


    print("Round 0")
    # load current labeled data
    label_loader = torch.utils.data.DataLoader(combined_dataset, batch_size=arg.batch_size, \
        shuffle=True, num_workers=5, pin_memory=True, drop_last=False)

    # initialize best model accuracy and model loss
    best_acc, best_loss = 0.0, 9.9    


    """Load Initial Model"""
    checkpoint = torch.load("saved_model/"+"InitialModel"+'.pth.tar')
    model.load_state_dict(checkpoint['state_dict'])
    model = model.to(device)


    """Start Pseudolabel Training"""
    # get random unlabeled data for next training round
    unlabeled_idxs, unlabeled_data = dataset.get_unlabeled_data()

    # load current unlabeled data
    unlabel_loader = torch.utils.data.DataLoader(unlabeled_data, batch_size=arg.batch_size, \
        shuffle=True, num_workers=5, pin_memory=True, drop_last=False)

    def query(model, n, unlabeled_data):
            
        # load current unlabeled data
        data_loader = torch.utils.data.DataLoader(unlabeled_data, batch_size=arg.batch_size, \
            shuffle=True, num_workers=5, pin_memory=True, drop_last=False)
        
        # make prediction probability on the entire unlabeled dataset
        probs = eval_prob(model, data_loader)
        # calculate uncertainties
        uncertainties = probs.max(1)[0]
        # return the most uncertain indices
        return unlabeled_idxs[uncertainties.sort()[1][:n]]
    

    def start_pseudolabel(model,unloader, lloader, best_loss):
        #train 12 rounds on pseudolabelling
        for rd in range(1, 13): 

            if len(unlabeled_data) < 0: 
                break

            print(f"Round {rd}")
            epoch = rd
            print("epoch", epoch)
            if epoch -1 == 0:
                checkpoint = torch.load("saved_model/"+"InitialModel"+'.pth.tar')
                model.load_state_dict(checkpoint['state_dict'])
                model = model.to(device)
            else:
                # load previously trained model
                checkpoint = torch.load("saved_model/"+"pseudo_model"+ str(epoch - 1) + '.pth.tar')
                model.load_state_dict(checkpoint['state_dict'])
                model = model.to(device)

            # evaluate current model and calculate accuracy
            val_loss, val_acc, bacc = eval(model, validate_loader)
            print("validation loss, accuracy and balanced accuracy: ", val_loss, val_acc, bacc)
            
            # save the model with the least validation loss 
            if val_loss < best_loss:
                save_model(model, best_loss=True, checkpt_fname="pseudo_model_best_loss")
                best_loss = val_loss

            # over every batch in the unlabeled set
            for i,data in enumerate(unloader):
                # find pseudolabels for each batch in the unlabelled data
                x,y = data[:-1], data[-1]
                logit_un = model.compute_logit_unlabel(x)
                # get prob distribution over all outputs
                pseudo = torch.softmax(logit_un, 1)
                # find the maximum probability and corresponding index over the pseudo-label tensor
                max_probs, max_idx = torch.max(pseudo, dim=-1)
                # apply confidence thresholds to only keep the most confident pseudolabels
                mask = max_probs.ge(p_cutoff).float()
                unsup_loss = (F.nll_loss(F.log_softmax(logit_un, dim=-1), max_idx.detach(), reduction='none') * mask).mean()
                # Backpropogate
                optim.zero_grad()
                unsup_loss.backward()
                # update model params
                optim.step()

                if i % 55 == 0:
                    print("trining on labelled data")
                    train(model, lloader, optim)
                
            save_model(model, best_loss=False, checkpt_fname="pseudo_model" + str(epoch))

    def start_train(labeled_data, epoch):

        # load train data 
        train_loader = torch.utils.data.DataLoader(labeled_data, batch_size=arg.batch_size, \
                shuffle=True, num_workers=5, pin_memory=True, drop_last=False)

        train_loss, train_acc = train(model, train_loader, optim)
        print("epoch, train loss and accuracy: ", epoch, train_loss, train_acc)


    # Perform Pseudolabelling:
    print("Start Pseudolabel Training")
    # Train model on newly queried labels          
    start_pseudolabel(model, unlabel_loader, label_loader, best_loss)

    # Load the pseudolabel model 
    checkpoint = torch.load("saved_model/"+"pseudo_model_best_loss.pth.tar")
    model.load_state_dict(checkpoint['state_dict'])
    model = model.to(device)

    # Perform active learning for 13 rounds:
    start_time = time.time()
    for rd in range(13, 26):
        print(f"Round {rd}")
   
        # The number of unlabeled data should at least be greater or equal to the number of labels that you've chosen to add to the  
        if len(unlabeled_idxs) > 0:

            if budget <= 0:
                print("Exhausted the budget")
                break

            # Query -> find uncertainties on the entire unlabeled set
            query_idxs = query(model, arg.batch_size, unlabeled_data)
            print("the retrieved most uncertain points from the unlabeled set", query_idxs)

            # Update labels
            dataset.update(query_idxs)

            # Update budget
            budget -= len(query_idxs)

            # Get labels set for training
            labeled_idxs, labeled_data = dataset.get_labeled_data()
            combined_dataset = data_utils.ConcatDataset([initial_set, labeled_data])
            if len(labeled_data) > 0:

                # Train model on newly queried labels
                start_train(combined_dataset, rd)

                # Calculate validation accuracy
                val_loss, val_acc,bacc = eval(model, validate_loader)
                print("validation loss, accuracy and balanced accuracy: ", val_loss, val_acc, bacc)

                # Save the model with the least validation loss 
                if val_loss < best_loss:
                    save_model(model, best_loss=True, checkpt_fname="pseudo_uncertain")
                    best_loss = val_loss
            
            unlabeled_idxs, unlabeled_data = dataset.get_unlabeled_data()

        else:
            print("exhausted all the unlabeled data")
            break

    end_time = time.time()
    total_time = end_time - start_time
    print("Total time taken for uncertainty active training:", total_time)
