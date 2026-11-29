# Food Vision

![A collage of different foods](image/food101-2.0.0.png)

Food Vision is a PyTorch image-classification project that trains a convolutional neural network to recognize three food classes: pizza, steak, and sushi. It uses the Pizza, Steak, Sushi dataset and saves trained weights and training plots in the repository.

## Training results

### Accuracy

![Training and test accuracy by epoch](plots/Accuracy.png)

### Loss

![Training and test loss by epoch](plots/Loss.png)

## Project structure

```text
Data/       Dataset archive and extracted images
Models/     Saved model weights
pipeline/   Data loading, model, training, and utility code
plots/      Accuracy and loss plots
```

## Requirements

Python 3 with PyTorch, torchvision, torchmetrics, tqdm, matplotlib, and requests installed. Training uses CUDA when available and otherwise runs on CPU.

## Run

From the project root:

```bash
python pipeline/train.py
```

The training script downloads and extracts the dataset under `Data/`, trains for 10 epochs, and writes model weights to `Models/model_weights.pt`. It also generates accuracy and loss plots in `plots/`.

The dataset is loaded from [Pizza, Steak, Sushi](https://github.com/mrdbourke/pytorch-deep-learning/tree/main/data).
