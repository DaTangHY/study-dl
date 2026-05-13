import torch


class Config:
    d_model = 64
    max_L = 85
    batch_size = 32
    lr = 8e-5
    epochs = 40
    alpha = 0.1
    beta = 0.1
    k_prime = 2
    temperature = 0.07
    device = torch.device("cuda:1" if torch.cuda.is_available() else "cpu")
