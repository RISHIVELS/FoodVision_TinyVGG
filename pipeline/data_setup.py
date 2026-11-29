"""
This file is used for downloading the dataset and preparing the data for DataLoaders 
"""
import torch 
from torchvision import transforms
from torchvision.datasets import ImageFolder
from torch.utils.data import DataLoader

def create_dataloader(train_datapath : str, test_datapath : str): 
    """Create a test dataloader and train dataloader from the dataset given.

    Args:
        train_datapath (str): train folder path
        test_datapath (str): test folder path

    Returns:
        tuple: (train_data_loader, test_data_loader)
    """
    
    transform = transforms.Compose([
        transforms.Resize((64,64)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.ToTensor(),
        transforms.Normalize([0.5,0.5,0.5],[0.5,0.5,0.5])
    ])
    
    test_transform = transforms.Compose([
        transforms.Resize((64,64)),
        transforms.ToTensor()
    ])
    
    # load the train dataset 
    train_dataset = ImageFolder(root=train_datapath,transform=transform)
    # load the test dataset 
    test_dataset = ImageFolder(root=test_datapath,transform=test_transform)
    
    # create a dataloader for batching
    train_data_loader = DataLoader(train_dataset,batch_size=1,shuffle=True)
    test_data_loader = DataLoader(test_dataset,batch_size=1,shuffle=False)
    
    print(f"Train dataloader and Test dataloader created successfull...")
    return train_data_loader, test_data_loader
    