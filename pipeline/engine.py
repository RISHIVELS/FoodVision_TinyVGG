import torch 
from torchmetrics import Accuracy
from tqdm import tqdm

def train_test_model(model,train_loader,test_loader,device,epochs,loss_fn,optimizer):
    
    print(f"Initialising the model training and testing ...")

    accuracy = Accuracy(task='multiclass',num_classes=3).to(device)
    model = model.to(device)

    train_loss_epoch = []
    test_loss_epoch = []
    train_acc_epoch = []
    test_acc_epoch = []

    for epoch in range(epochs):

        train_avg_loss = 0
        test_avg_loss = 0
        train_avg_acc = 0
        test_avg_acc = 0

        # set the model to train model
        model.train()
        # split the data into batches
        for image,label in tqdm(train_loader,desc=f"Epoch: {epoch}|Training"):
            image = image.to(device)
            label = label.to(device)

            # do the forward pass
            y_pred_train = model(image)

            # accuracy and loss
            acc_train = accuracy(y_pred_train,label)

            # loss function
            loss_train = loss_fn(y_pred_train,label)

            # optimizer zero grad
            optimizer.zero_grad()

            # loss backward
            loss_train.backward()

            # optimizer step
            optimizer.step()

            train_avg_loss += loss_train.item()
            train_avg_acc += acc_train

            # test the model
        model.eval()
        with torch.inference_mode():
            for image,label in tqdm(test_loader,f"Testing"):
                image = image.to(device)
                label = label.to(device)
                y_pred_test = model(image)

                # caculate the loss and accuracy
                loss_test = loss_fn(y_pred_test,label)
                acc_test = accuracy(y_pred_test,label)

                test_avg_acc += acc_test
                test_avg_loss += loss_test.item()
            # the calculations for testing should take place inside the inference_mode
            test_avg_loss /= len(test_loader)
            test_avg_acc /= len(test_loader)

        train_avg_acc /= len(train_loader)
        train_avg_loss /= len(train_loader)


        train_acc_epoch.append(train_avg_acc)
        test_acc_epoch.append(test_avg_acc)
        train_loss_epoch.append(train_avg_loss)
        test_loss_epoch.append(test_avg_loss)

        print(f"Train Acc:{train_avg_acc}|Test Acc:{test_avg_acc}|Train loss:{train_avg_loss}|Test loss:{test_avg_loss}")
    
    print(f"Training and Testing completed successfully ...")
    return train_loss_epoch,test_loss_epoch,train_acc_epoch,test_acc_epoch
