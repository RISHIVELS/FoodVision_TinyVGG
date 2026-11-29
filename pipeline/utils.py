"""
This file is used for helper funtions of the program 
"""

from pathlib import Path
import requests
import os 
import zipfile
import matplotlib.pyplot as plt 
import torch
from torch import nn


def load_dataset(dataset_path : str ):
    """Loads the dataset from the github 

    Args:
        dataset_path (Path): Dataset root folder path
    """
    # download the content from the github 
    github_link = "https://github.com/mrdbourke/pytorch-deep-learning/raw/main/data/pizza_steak_sushi.zip"
    reponse = requests.get(github_link)
    # extract the content 
    content = reponse.content
    # image folder
    dataset_path = Path(dataset_path)
    dataset_path.mkdir(parents=True,exist_ok=True)
    
    image_path = dataset_path/"pizza_steak_sushi"
    image_path.mkdir(exist_ok=True,parents=True)
    
    print("image path : ", image_path)
    zip_file_path = dataset_path/"pizza_steak_sushi.zip"
    print("zip file path :",zip_file_path)
    # store the content in the zip file 
    with open(zip_file_path,"wb") as file : 
        file.write(content)
        print(f"Zip file downloaded in path : {zip_file_path} ...")
    
    # extract the content and store the data in the separate folder 
    with zipfile.ZipFile(zip_file_path,"r") as zip : 
        zip.extractall(image_path)
        print(f"Zip file extracted in path : {image_path}")
    
    print(f"Dataset loaded successfully...")
    return image_path
    

def curve(train_acc,test_acc,epochs,title,label,plot_dir):
  plt.title(title)
  plt.plot(range(epochs),train_acc,label=f"Training {label}")
  plt.plot(range(epochs),test_acc,label=f'Testing {label}')
  plt.xlabel("Epochs")
  plt.ylabel("Accuracy")
  plt.legend()
  
  plt.savefig(plot_dir/f"{label}.png",dpi=300,bbox_inches="tight")


def plot(train_acc,test_acc,train_loss,test_loss,epochs) : 
    
    def to_floats(values):
        return [v.detach().cpu().item() if torch.is_tensor(v) else float(v) for v in values]

    train_acc  = to_floats(train_acc)
    test_acc   = to_floats(test_acc)
    train_loss = to_floats(train_loss)
    test_loss  = to_floats(test_loss)
    
    plot_dir = Path("plots")
    plot_dir.mkdir(parents=True, exist_ok=True)
    
    plt.figure(figsize=(10, 8))
    rows, cols = 2, 2

    plt.subplot(rows, cols, 1)
    curve(train_acc, test_acc, epochs, "Accuracy with normal data", "Accuracy",plot_dir)

    plt.subplot(rows, cols, 2)
    curve(train_loss, test_loss, epochs, "Loss with normal data", "Loss",plot_dir)
    

def save_model(model:nn.Module):
    MODEL_DIR = Path("Models")
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    MODEL_PATH = MODEL_DIR / "model_weights.pt"
    
    torch.save(model.state_dict(),f=MODEL_PATH)
    
    print(f"Model saved successfully in path : {MODEL_PATH}")