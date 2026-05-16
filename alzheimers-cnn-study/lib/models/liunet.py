# -*- coding: utf-8 -*-
"""
@author: Sheng
"""
import torch
import torch.nn as nn
from torch import cat
import torch.nn.init as init
import math
import sys
sys.path.append('Utils')
import torch.nn.functional as F
import torchvision.models as models
from torch import Tensor


class LiuNet(nn.Module):

    def __init__(self, in_channel=1,feat_dim=1024,expansion = 8, type_name='conv3x3x3', norm_type = 'Instance'):
        super(LiuNet, self).__init__()
        
        self.conv = nn.Sequential()

        self.conv.add_module('conv0_s1',nn.Conv3d(in_channel, 4*expansion, kernel_size=1))
        self.conv.add_module('lrn0_s1',nn.InstanceNorm3d(4*expansion))
        self.conv.add_module('relu0_s1',nn.ReLU(inplace=True))
        self.conv.add_module('pool0_s1',nn.MaxPool3d(kernel_size=3, stride=2))

        self.conv.add_module('conv1_s1',nn.Conv3d(4*expansion, 32*expansion, kernel_size=3,padding=0, dilation=2))
        self.conv.add_module('lrn1_s1',nn.InstanceNorm3d(32*expansion))
        self.conv.add_module('relu1_s1',nn.ReLU(inplace=True))
        self.conv.add_module('pool1_s1',nn.MaxPool3d(kernel_size=3, stride=2))

        self.conv.add_module('conv2_s1',nn.Conv3d(32*expansion, 64*expansion, kernel_size=5, padding=2, dilation=2))
        self.conv.add_module('lrn2_s1',nn.InstanceNorm3d(64*expansion))
        self.conv.add_module('relu2_s1',nn.ReLU(inplace=True))
        self.conv.add_module('pool2_s1',nn.MaxPool3d(kernel_size=5, stride=2))

        self.conv.add_module('conv3_s1',nn.Conv3d(64*expansion, 64*expansion, kernel_size=3, padding=1, dilation=2))
        self.conv.add_module('lrn3_s1',nn.InstanceNorm3d(64*expansion))
        self.conv.add_module('relu3_s1',nn.ReLU(inplace=True))
        self.conv.add_module('pool2_s1',nn.MaxPool3d(kernel_size=5, stride=2))
        
        self.fc = nn.Sequential()
        self.fc.add_module('fc',nn.Linear(64*expansion*5*5*5, feat_dim))


        self.classifier = nn.Sequential(
            nn.Dropout(p=0.1),
            nn.Linear(1024,512),
            #nn.Linear(512,3)
            nn.Linear(512,2)
        )

        """Initializes the weights and biases of the fully connected layer (self.fc).
        The for loop iterates over all the modules in the self object, which is the instance of the RidaNet class, 
        and checks if the current module is an instance of the nn.Linear class. If it is, the weights and biases are initialized as described above"""
        for m in self.modules():
            # for the linear layer
            if type(m) == nn.Linear:
                # set weights to be normally distributed, mean of 0, sd of 0.01
                nn.init.normal_(m.weight, mean=0., std=0.01)
                # initialize bias term to 0
                m.bias.data.fill_(0.0)

        # initialize the loss function to be used
        self.criterion = nn.CrossEntropyLoss(ignore_index=-100)
        self.device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")


    def load(self,checkpoint):
        model_dict = self.state_dict()
        pretrained_dict = torch.load(checkpoint)['state_dict']
        pretrained_dict = {k[6:]: v for k, v in list(pretrained_dict.items()) if k[6:] in model_dict and 'conv3_s1' not in k and 'fc6' not in k and 'fc7' not in k and 'fc' not in k}
        model_dict.update(pretrained_dict)
        self.load_state_dict(model_dict)
        print([k for k, v in list(pretrained_dict.items())])
        return pretrained_dict.keys()

    def freeze(self, pretrained_dict_keys):
        for name, param in self.named_parameters():
            if name in pretrained_dict_keys:
                param.requires_grad = False
                
    def save(self,checkpoint):
        torch.save(self.state_dict(), checkpoint)
    
    def forward(self, x): # ADD AGE ID HERE
        z = self.conv(x)
        z = self.fc(z.view(x.shape[0],-1))
        return self.classifier(z)
 

    def get_entropy(probs):
        return -torch.sum(probs * torch.log(probs), dim=1)

    def compute_logit_loss(self, input, targets):
        x, targets = input[0].to(self.device), targets.to(self.device)
        outputs = self.forward(x)
        #print("outputs from model forward in compute logit loss", outputs)
        loss = self.criterion(outputs, targets.long())
        #print("the computed loss from model forward in compute logit loss", loss)
        return outputs, loss

    def compute_logit_prob(self, input, targets):
        #print("how inputs look like in compute logit prob", input, input[0])
        x, targets = input[0].to(self.device), targets.to(self.device)
        outputs = self.forward(x)
        #print("outputs from model forward in compute logit loss", outputs)
        prob = F.softmax(outputs, dim=1)
        #print("the computed prob from model forward in compute logit loss", prob)
        return prob
    
    def compute_logit_prob_features(self, input, targets):
        # initialise empty list to store features

        x, targets = input[0].to(self.device), targets.to(self.device)
        z = self.conv(x)
        z = self.fc(z.view(x.shape[0],-1))
        feature = z
        outputs = self.classifier(z)

        prob = F.softmax(outputs, dim=1)
        return prob, feature
    
    def compute_logit_unlabel(self, input):
        x = input[0].to(self.device)
        outputs = self.forward(x)
        return outputs

    def compute_logit_pseudo(self, input, targets):
        """return prediction probabilities, logits and supervised loss"""
        x, targets = input[0].to(self.device), targets.to(self.device)
        outputs = self.forward(x)
        prob = F.softmax(outputs, dim = 1)
        loss = self.criterion(outputs, targets.long())
        return prob, outputs, loss