import torch 
from torch import nn 


class FOODVISION_V0(nn.Module):
    
    """This class return the FOODVISION_VO model's instance
    
    Args : 
        input_feature (int) : image input type (GREY : 2 OR RGAB : 3)
        hidden_units (int) : hidden layers 
        output_feature (int) : no of classification labels 
    
    Returns : 
        nn.Module : returns the models instance 
    """
    
    def __init__(self,input_feature,hidden_units,output_feature):
        
        super().__init__()
        
        print("Initialising model ...")
        
        self.layer1 = nn.Sequential(
            nn.Conv2d(in_channels=input_feature,
                      out_channels=hidden_units,
                      kernel_size=3,
                      stride=1,
                      padding=1),
            nn.ReLU(),
            nn.Conv2d(in_channels=hidden_units,
                    out_channels=hidden_units,
                    kernel_size=3,
                    stride=1,
                    padding=1), 
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2)
        )
        
        self.layer2 = nn.Sequential(
                    nn.Conv2d(in_channels=hidden_units,
                              out_channels=hidden_units,
                              kernel_size=3,
                              stride=1,
                              padding=1),
                    nn.ReLU(),
                    nn.Conv2d(in_channels=hidden_units,
                            out_channels=hidden_units,
                            kernel_size=3,
                            stride=1,
                            padding=1), 
                    nn.ReLU(),
                    nn.MaxPool2d(kernel_size=2)
                )
        
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(in_features=2560,out_features=3)
        )
    
    def forward(self,x):
        x = self.layer1(x)
        x = self.layer2(x)
        return self.classifier(x)
