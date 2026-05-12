import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms
import numpy as np


class FashionMLP(nn.Module):
    def __init__(self, input_size, h1_size, h2_size, output_size, activation1, activation2, output_activation=None):
        super(FashionMLP, self).__init__()

        self.flatten = nn.Flatten()

        # on construit les couches dans une liste avant de faire le Sequential
        # comme ca c'est plus facile de gerer le cas 1 ou 2 couches cachees
        layers = []

        if h2_size > 0:
            layers.append(nn.Linear(input_size, h1_size))
            layers.append(activation1)
            layers.append(nn.Linear(h1_size, h2_size))
            layers.append(activation2)
            layers.append(nn.Linear(h2_size, output_size))
        else:
            layers.append(nn.Linear(input_size, h1_size))
            layers.append(activation1)
            layers.append(nn.Linear(h1_size, output_size))

        # output_activation est optionnel, genre softmax pour l'inference
        if output_activation is not None:
            layers.append(output_activation)

        self.network = nn.Sequential(*layers)

    def forward(self, x):
        x = self.flatten(x)
        return self.network(x)
