import torch
import numpy as np
import argparse
from lib.engine import get_model_optim, train, eval, save_model
from lib.datasets import ADNI_dataset
import lib.datahandlers as DH
import torch.nn.functional as F
import torch.utils.data as data_utils


if __name__ == '__main__':

    
    parser = argparse.ArgumentParser()
    method = parser.add_argument("--method", type=str, default="")
    epochs = parser.add_argument("--epochs", type=int, default=10)
    batch_size = parser.add_argument("--batch-size", type=int, default=4)
    data_path = parser.add_argument("--data-path", type=str, default="")
    train_path = parser.add_argument("--train-path", type=str, default="")
    val_path = parser.add_argument("--val-path", type=str, default="")
    test_path = parser.add_argument("--test-path", type=str, default="")
    arg = parser.parse_args()


    # Set Device
    use_cuda = torch.cuda.is_available()
    device = torch.device("cuda" if use_cuda else "cpu")
    print(device)

    # Define the confidence threshold
    p_cutoff = 0.95
    T1 = 5 # Number of init epochs on the labeled data -> weight of unlabelled loss is 0
    T2 = arg.epochs # Number of epochs upto which the weight of unlabelled loss keeps increasing -> weight kept constant after T2 epochs
    af = 3 # Max weight to assign to unlabelled loss 

    # Weight on the unsupervised loss
    def alpha_weight(step):
        T1 = 5 # Number of init epochs on the labeled data
        T2 = arg.epochs # Max. number of epochs on unlabeled data
        af = 3

        if step <= T1:
            return 0.0
        elif step > T2:
            return af
        else:
            return ((step-T1) / (T2-T1))*af


    def start_train(model,step,unloader, lloader, best_loss):

        for rd in range(1, T2+1):
            if len(unlabeled_data) < 0: 
                break
            epoch = rd
            print("epoch", epoch)
            if epoch -1 == 0:
                checkpoint = torch.load("saved_model/"+"InitialModel"+'.pth.tar')
                model.load_state_dict(checkpoint['state_dict'])
                model = model.to(device)
            else:
                # Load previously trained model
                checkpoint = torch.load("saved_model/"+"pseudo_model"+ str(epoch - 1) + '.pth.tar')
                model.load_state_dict(checkpoint['state_dict'])
                model = model.to(device)

            # Evaluate current model and calculate accuracy
            val_loss, val_acc, bacc = eval(model, validate_loader)
            print("validation loss, accuracy, balanced accuracy: ", val_loss, val_acc, bacc)
            
            # Save the model with the least validation loss 
            if val_loss < best_loss:
                save_model(model, best_loss=True, checkpt_fname="pseudo_model_best_loss")
                best_loss = val_loss

            # Train model with pseudolabels over every batch in the unlabeled set
            for i,data in enumerate(unloader):
                # Find pseudolabels for each batch in the unlabelled data
                x,y = data[:-1], data[-1]
                logit_un = model.compute_logit_unlabel(x)
                # Get prob distribution over all outputs
                pseudo = torch.softmax(logit_un, 1)
                # Find the maximum probability and corresponding index over the pseudo-label tensor
                max_probs, max_idx = torch.max(pseudo, dim=-1)
                # Apply confidence thresholds to only keep the most confident pseudolabels
                mask = max_probs.ge(p_cutoff).float()
                # Find weighted loss
                unsup_loss = alpha_weight(step) * (F.nll_loss(F.log_softmax(logit_un, dim=-1), max_idx.detach(), reduction='none') * mask).mean()
                # Backpropogate
                optim.zero_grad()
                unsup_loss.backward()
                # Update model params
                optim.step()
                
                # Train on labeled dataset every 55 batches
                if i % 55 == 0:
                    print("training on labelled data")
                    train(model, lloader, optim)
                    # Update step every 55 batches -> only increase 'trust' after self-correction
                    step += 1

            # Save new trained model 
            save_model(model, best_loss=False, checkpt_fname="pseudo_model" + str(epoch))
            

    # Define data sets
    train_set = ADNI_dataset(arg.method, arg.train_path, mode='Train')
    validate_set = ADNI_dataset(arg.method, arg.val_path, mode='Validate')
    test_set = ADNI_dataset(arg.method, arg.test_path, mode='Test')
    initial_set = ADNI_dataset(arg.method, arg.data_path, mode='Initial')

    # load initial  data
    train_loader = torch.utils.data.DataLoader(train_set, batch_size=arg.batch_size, \
            shuffle=True, num_workers=5, pin_memory=True, drop_last=False)
    
    validate_loader = torch.utils.data.DataLoader(validate_set, batch_size=arg.batch_size, \
        shuffle=True, num_workers=5, pin_memory=True, drop_last=False)


    # Get data handler for the train set
    dataset = DH.DataHandler(train_set)
    # Get model and optimizer
    model, optim = get_model_optim(arg.method, device)

   
    # Get Budget
    percent = 30 # Note: this is the budget AFTER accounting for the initial set (possibly 10% or 5%)
    unlabeled_idxs, unlabeled_data = dataset.get_unlabeled_data() 
    budget = dataset.get_budget(percent)

    # Initialise labelled data
    dataset.initialize_labels(num = int(budget))

    # Get labels set for training
    labeled_idxs, labeled_data = dataset.get_labeled_data()

    combined_dataset = data_utils.ConcatDataset([initial_set, labeled_data])


    # Load current labeled data
    label_loader = torch.utils.data.DataLoader(combined_dataset, batch_size=arg.batch_size, \
        shuffle=True, num_workers=5, pin_memory=True, drop_last=False)
    

    # Initialize best model accuracy and model loss
    best_acc, best_loss = 0.0, 9.9

    """Start Unlabelled Data Training"""
    # get random unlabeled data for next training round
    unlabeled_idxs, unlabeled_data = dataset.get_unlabeled_data()

    # load current unlabeled data
    unlabel_loader = torch.utils.data.DataLoader(unlabeled_data, batch_size=arg.batch_size, \
        shuffle=True, num_workers=5, pin_memory=True, drop_last=False)


    # Perform Pseudolabelling:
    print("Starting Pseudolabel Training")
    start_train(model, 1, unlabel_loader, label_loader,best_loss)


