from pathlib import Path
import os 
import torch
from torch import nn 

from engine import train_test_model
from data_setup import create_dataloader
from model_builder import FOODVISION_V0
from utils import load_dataset, plot, save_model

# HYPERPARAMETERS 
EPOCHS = 10
BATCH_SIZE = 1
INPUT_UNIT = 3
HIDDEN_UNIT = 10
OUTPUT_FEATURE = 3
LEARNING_RATE = 0.001
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'

DATA_PATH = "Data"

# load the data path 
image_path = load_dataset(DATA_PATH)

# create the train and test dataloader 
train_data_loader, test_data_loader = create_dataloader(str(image_path/"train"),str(image_path/"test")) 

# import the model 
model = FOODVISION_V0(INPUT_UNIT,HIDDEN_UNIT,OUTPUT_FEATURE)

# create optimizer and loss function 
OPTIMIZER = torch.optim.Adam(model.parameters(),lr=LEARNING_RATE)
loss_fn = nn.CrossEntropyLoss()

# train and test the model 

train_loss, test_loss, train_acc, test_acc = train_test_model(model,train_data_loader,test_data_loader,device=DEVICE,epochs=EPOCHS,loss_fn=loss_fn,optimizer=OPTIMIZER)

# plot the curve 
plot(train_acc,test_acc,train_loss,test_loss,EPOCHS)

# save the model 
save_model(model)