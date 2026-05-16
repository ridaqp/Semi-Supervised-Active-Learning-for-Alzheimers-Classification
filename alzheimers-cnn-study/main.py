from lib.engine import get_model_optim, train, eval, save_model, test_eval
from lib.datasets import ADNI_dataset
import torch.utils.data as data_utils
import argparse
import torch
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

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
if __name__ == '__main__':

    def run_epochs():
        # Define the model and optimizer
        model, optim = get_model_optim(arg.method, device)
        # Define the dataset and data loaders
        initial_dataset = ADNI_dataset(arg.method, arg.data_path, mode="Train")
        train_dataset = ADNI_dataset(arg.method, arg.data_path, mode='Train')
        val_dataset = ADNI_dataset(arg.method, arg.data_path, mode='Val')
        combined_dataset = data_utils.ConcatDataset([initial_dataset, train_dataset])

        # Load data - drop last batch if smaller than specified batch size (dataset size must be evenly divisible by the batch size)
        train_loader = torch.utils.data.DataLoader(combined_dataset, batch_size=arg.batch_size, \
            shuffle=True, num_workers=5, pin_memory=True, drop_last=False)
        val_loader = torch.utils.data.DataLoader(val_dataset, batch_size=arg.batch_size, \
            shuffle=True, num_workers=5, pin_memory=True, drop_last=False)

        # Training
        best_acc, best_loss = 0.0, 9.9
        best_rounds = []
        for epoch in range(arg.epochs):
            # train model over all batches
            train_loss, train_acc = train(model, train_loader, optim)
            print("training epoch, training loss, training accuracy", epoch, train_loss, train_acc)
            # evaluate on train set
            val_loss, val_acc, bacc = eval(model, val_loader)
            print("validation loss, accuracy and balanced accuracy",val_loss, val_acc, bacc)
            # save the model with the least validation loss 
            if val_loss < best_loss:
                save_model(model, best_loss=True, checkpt_fname=arg.method)
                best_loss = val_loss
                best_rounds.append(epoch)

        test_dataset = ADNI_dataset(arg.method, arg.data_path, mode='Test')
        test_loader = torch.utils.data.DataLoader(test_dataset, batch_size=arg.batch_size, \
        shuffle=True, num_workers=5, pin_memory=True, drop_last=True)
        # 
        checkpoint = torch.load("saved_model/"+arg.method+'_best_loss.pth.tar')
        model.load_state_dict(checkpoint['state_dict'])
        model = model.to(device)
        loss, acc, bacc, f1, recall, precision, auc, cm= test_eval(model, test_loader)
        # save the confusion matrix to a file
        with open('baseline_cm.pkl', 'wb') as f:
            pickle.dump(cm, f)    
        print("Final testset performance: " + "\n ACCURACY " + str(acc) + "\n BALANCED ACCURACY " + str(bacc) + "\n F1-SCORE " + str(f1) + "\n RECALL " + str(recall) + "\n PRECISION " + str(precision) + "\n AUC " + str(auc))    


    if arg.method == "liu":
        run_epochs()
    # elif arg.method == "soes":
    #     pass

