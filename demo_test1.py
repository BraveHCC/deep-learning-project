import torch
from torch import nn
from torchvision import transforms
from torchvision.models import vgg16


# from yolo_dataset import YOLODataset


class test_Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.features_extract = vgg16().features
        self.fc_layers = nn.Sequential(
            nn.Flatten(),
            nn.Linear(512 * 14 * 14, 4096),
            nn.ReLU(),
            nn.Linear(4096, 1024),
            nn.ReLU(),
            nn.Linear(1024, 8),

        )


    def forward(self, x):
        x = self.features_extract(x)
        return self.fc_layers(x)


if __name__ == '__main__':
    model = test_Model()
    # print(model)

    input = torch.randn(1, 3, 448, 448)
    output = model(input)
    print(output)
    print(output.size())

