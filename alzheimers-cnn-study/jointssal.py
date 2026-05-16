import torch
import numpy as np
import argparse
from lib.engine import get_model_optim, train, eval, save_model, eval_pseudo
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


# Fix random seed
np.random.seed(1)
torch.manual_seed(1)
torch.backends.cudnn.enabled = False

# Set Device
use_cuda = torch.cuda.is_available()
device = torch.device("cuda" if use_cuda else "cpu")

if __name__ == '__main__':

    threshold = 0.95
           
    def start_train(labeled_data, epoch):
        
        # load train data 
        train_loader = torch.utils.data.DataLoader(labeled_data, batch_size=arg.batch_size, \
                shuffle=True, num_workers=5, pin_memory=True, drop_last=False)

        # start training 
        train_loss, train_acc = train(model, train_loader, optim)
        print("epoch, train loss and accuracy: ", epoch, train_loss, train_acc)



    def start_pseudolabel(logit, target, certainties):
        """Train the model on the pseudolabels of the samples the model is most certain of, after applying a confidence threshold"""
        
        # return indices of most certain samples
        certain_idxs = unlabeled_idxs[certainties.sort()[1][-n:]]    
        certain_list = [unlabeled_idxs.tolist().index(x) for x in certain_idxs.tolist()]
        # Get the uncertainties and prob distribution for the n most uncertain samples
        certain_logit = logit[certain_list]

        # Get the real targets corresponding to the selected data points
        target = (torch.tensor(target[certain_list])).long()
        # get pseudolabels
        pseudo = torch.softmax(torch.tensor(certain_logit), 1)

        # find the maximum probability and corresponding index over the pseudo-label tensor
        max_probs, max_idx = torch.max(pseudo, dim=-1)

        # apply confidence thresholds to only keep the most confident pseudolabels
        mask = max_probs.ge(threshold).float()
        mask_lst = mask.tolist()
        confident_pseudo = [certain_list[i] for i in range(len(mask)) if mask_lst[i]]
       
        # max_idx.detach() is used as the target label for the negative log-likelihood loss
        unsup_loss = (F.nll_loss(F.log_softmax(certain_logit, dim=-1), max_idx.detach(), reduction='none') * mask).mean()

        # Backpropogate
        optim.zero_grad()
        unsup_loss.backward()
        # update model params
        optim.step()

        # return the number of confident pseudolabels
        return len(confident_pseudo)

    # query 10 labels at a time
    def query(n, unlabeled_idxs, unlabeled_data ):

        # load current unlabeled data
        data_loader = torch.utils.data.DataLoader(unlabeled_data, batch_size=arg.batch_size, \
            shuffle=True, num_workers=5, pin_memory=True, drop_last=False)
        
        # make prediction probability on the entire unlabeled dataset
        probs, logit, target = eval_pseudo(model, data_loader)

        # calculate most certain/least uncertain samples
        certainties = probs.max(1)[0]

        q = start_pseudolabel(logit, target, certainties)

        # return the n-q most uncertain indices
        return unlabeled_idxs[certainties.sort()[1][:n-q]]
    

    train_set = ADNI_dataset(arg.method, arg.train_path, mode='Train')
    validate_set = ADNI_dataset(arg.method, arg.val_path, mode='Validate')
    test_set = ADNI_dataset(arg.method, arg.test_path, mode='Test')
    initial_set = ADNI_dataset(arg.method, arg.data_path, mode='Initial')

    dataset = DH.DataHandler(train_set)
    model, optim = get_model_optim(arg.method, device)

    # Load validation set 
    validate_loader = torch.utils.data.DataLoader(validate_set, batch_size=arg.batch_size, \
            shuffle=True, num_workers=5, pin_memory=True, drop_last=False)

    # Load the initial model
    checkpoint = torch.load("saved_model/"+"InitialModel"+'.pth.tar')
    model.load_state_dict(checkpoint['state_dict'])
    model = model.to(device)

    # Initialise validation params
    uncertainty_val_accs = []
    uncertainty_bal_accs = []
    best_acc, best_loss = 0.0, 9.9

    # Get unlabeled data for next round
    unlabeled_idxs, unlabeled_data = dataset.get_unlabeled_data()

    # Get Budget
    percent = 30 # Note: this is the budget AFTER accounting for the initial set (possibly 10% or 5%)
    unlabeled_idxs, unlabeled_data = dataset.get_unlabeled_data() 
    budget = dataset.get_budget(percent)
    print("The budget allocated is", budget)
    n = 22

    for rd in range(1, arg.epochs+1):
        print(f"Round {rd}")
        if len(unlabeled_idxs) > 0:

            if budget <= 0:
                print("Exhausted the budget")
                break

            # query -> find uncertainties on the entire labeled set
            query_idxs = query(n, unlabeled_idxs, unlabeled_data)
            print("the retrieved most certain points from the unlabeled set", query_idxs)
 
            # Update labels
            dataset.update(query_idxs)

            print("epoch, train loss and accuracy: ", rd)

            # Update budget
            budget -= len(query_idxs)

            labeled_idxs, labeled_data = dataset.get_labeled_data()

            # Combine initial and labeled sets
            combined_dataset = data_utils.ConcatDataset([initial_set, labeled_data])

            start_train(combined_dataset, rd)

            # Calculate accuracy
            val_loss, val_acc, val_bacc = eval(model, validate_loader)
            uncertainty_val_accs.append(val_acc)
            uncertainty_bal_accs.append(val_bacc)
            print("validation loss, accuracy, balanced: ", val_loss, val_acc, val_bacc)

            # Save the model with the least validation loss 
            if val_loss < best_loss:
                save_model(model, best_loss=True, checkpt_fname="rep")
                best_loss = val_loss
            
            # Get unlabeled data for next round
            unlabeled_idxs, unlabeled_data = dataset.get_unlabeled_data()
        else:
            break

   