from lib.models import liunet, jainnet, ridanet
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, recall_score, precision_score, roc_auc_score, confusion_matrix
import numpy as np
import torch
import shutil
import os

def get_model_optim(method, device):
    if method == "liu":
        model = liunet.LiuNet()
        optim = getattr(torch.optim,"SGD")(model.parameters(), lr=0.01)
        return model.to(device), optim

def train(model, data_loader, optim):
    losses = []
    logit_all = []
    target_all = []
    # Data is a batch of input-target pairs
    for i, data in enumerate(data_loader):
        # data[-1] target ; data[:-1] input  
        x, y = data[:-1], data[-1]
        #print("x,y in train()",x,y)
        logit, loss = model.compute_logit_loss(x,y)
        logit_all.append(logit.data.cpu())
        target_all.append(y.data.cpu())
        losses.append(loss.cpu().item())
        # Set optimized tensor/gradients to 0 (reset gradients of last batch)
        #print("resetting gradients")
        optim.zero_grad()
        #print("back prop")
        # Compute gradients
        loss.backward()
        # Update model parameters 
        optim.step()
        #print("updated model params")
    # Concatenate all logits of all the batches into a single tensor
    logit_all = torch.cat(logit_all).numpy()
    #print("logit all in train", logit_all)
    # ground-truth labels of all the batches
    target_all = torch.cat(target_all).numpy()
    # Compute accuracy
    acc = accuracy_score(target_all, np.argmax(logit_all,1))
    return np.mean(losses), acc

def eval(model, data_loader):
    losses = []
    logit_all = []
    target_all = []   
    print("in eval")
    for i, data in enumerate(data_loader):
        x, y = data[:-1], data[-1]
        #print("x,y in eval()",x,y)
        logit, loss = model.compute_logit_loss(x, y)
        logit_all.append(logit.clone().detach().cpu())
        target_all.append(y.clone().detach().cpu())
        _, preds = torch.max(logit.cpu(), 1)
        losses.append(loss.cpu().item())
    logit_all = torch.cat(logit_all).numpy()
    target_all = torch.cat(target_all).numpy()
    acc = accuracy_score(target_all, np.argmax(logit_all,1))
    bacc = balanced_accuracy_score(target_all, np.argmax(logit_all,1))
    return np.mean(losses), acc, bacc

def test_eval(model, data_loader):
    losses = []
    logit_all = []
    target_all = []
    #print("in eval")
    
    for i, data in enumerate(data_loader):
        x, y = data[:-1], data[-1]
        #print("x,y in eval()",x,y)
        logit, loss = model.compute_logit_loss(x, y)
        logit_all.append(logit.clone().detach().cpu())
        target_all.append(y.clone().detach().cpu())
        _, preds = torch.max(logit.cpu(), 1)
        losses.append(loss.cpu().item())
    logit_all = torch.cat(logit_all).numpy()
    target_all = torch.cat(target_all).numpy()
    
    #Compute evaluation metrics
    acc = accuracy_score(target_all, np.argmax(logit_all,1))
    bacc = balanced_accuracy_score(target_all, np.argmax(logit_all,1))
    f1 = f1_score(target_all, np.argmax(logit_all,1), average='weighted')
    recall = recall_score(target_all, np.argmax(logit_all,1), average='weighted')
    precision = precision_score(target_all, np.argmax(logit_all,1), average='weighted')
    auc = roc_auc_score(target_all, logit_all[:, 1])
    cm = confusion_matrix(target_all, np.argmax(logit_all,1))
    return np.mean(losses), acc, bacc, f1, recall, precision, auc, cm

def eval_prob(model, data_loader):
    probs = []
    for i, data in enumerate(data_loader):
        x,y = data[:-1], data[-1]
        prob = model.compute_logit_prob(x,y)
        probs.append(prob.detach().cpu())
    probs = torch.cat(probs)
    return probs


def eval_pseudo(model, data_loader):
    losses = []
    logit_all = []
    target_all = []
    probs = []
    for i, data in enumerate(data_loader):
        x, y = data[:-1], data[-1]
        prob, logit, loss = model.compute_logit_pseudo(x,y)
        #print("logit before", logit)
        logit_all.append(logit)
        #print("logit_all", logit_all)
        target_all.append(y.detach().clone())
        losses.append(loss.cpu().item())
        probs.append(prob.detach().cpu())
    #print("probs, logit_all", probs, logit_all)
    probs = torch.cat(probs)
    logit_all = torch.cat(logit_all)
    target_all = torch.cat(target_all).numpy()
    #print("probs, logit_all", probs, logit_all)
    return probs, logit_all, target_all

def eval_prob_features(model, data_loader):
    """This function returns the features of the samples from the fc layer, along with the their probs"""
    probs = []
    features = []
    for i, data in enumerate(data_loader):
        x,y = data[:-1], data[-1]
        prob, feature = model.compute_logit_prob_features(x,y)
        probs.append(prob.detach().cpu())
        features.append(feature.detach().cpu())
    probs = torch.cat(probs)
    features = torch.cat(features, dim=0)
    return probs, features


def save_model(model, best_loss=False, best_acc=False, checkpt_fname=""):
    
    directory = "saved_model/"
    if not os.path.exists(directory):
        os.makedirs(directory)
    filename = directory + checkpt_fname + ".pth.tar"
    torch.save({'state_dict': model.state_dict()}, filename)
    if best_loss:
        shutil.copyfile(filename, filename.replace('.pth.tar','')+'_best_loss.pth.tar')
    if best_acc:
        shutil.copyfile(filename, filename.replace('.pth.tar','')+'_best_acc.pth.tar')
    else:
        shutil.copyfile(filename, filename.replace('.pth.tar',''))



