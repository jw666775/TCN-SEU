import torch
import torch.nn as nn
from torch.nn.utils import weight_norm


class Chomp1d(nn.Module):
    def __init__(self, chomp_size):
        super(Chomp1d, self).__init__()
        self.chomp_size = chomp_size

    def forward(self, x):
        if self.chomp_size == 0:
            return x
        return x[:, :, :-self.chomp_size].contiguous()


class TemporalBlock(nn.Module):
    def __init__(self, n_inputs, n_outputs, kernel_size, dilation, dropout=0.1):
        super(TemporalBlock, self).__init__()
        padding = (kernel_size - 1) * dilation

        self.conv1 = weight_norm(
            nn.Conv1d(
                n_inputs,
                n_outputs,
                kernel_size,
                stride=1,
                padding=padding,
                dilation=dilation,
            )
        )
        self.chomp1 = Chomp1d(padding)
        self.relu1 = nn.ReLU(inplace=True)
        self.dropout1 = nn.Dropout(dropout)

        self.conv2 = weight_norm(
            nn.Conv1d(
                n_outputs,
                n_outputs,
                kernel_size,
                stride=1,
                padding=padding,
                dilation=dilation,
            )
        )
        self.chomp2 = Chomp1d(padding)
        self.relu2 = nn.ReLU(inplace=True)
        self.dropout2 = nn.Dropout(dropout)

        self.net = nn.Sequential(
            self.conv1,
            self.chomp1,
            self.relu1,
            self.dropout1,
            self.conv2,
            self.chomp2,
            self.relu2,
            self.dropout2,
        )
        self.downsample = nn.Conv1d(n_inputs, n_outputs, kernel_size=1) if n_inputs != n_outputs else None
        self.final_relu = nn.ReLU(inplace=True)

    def forward(self, x):
        out = self.net(x)
        residual = x if self.downsample is None else self.downsample(x)
        return self.final_relu(out + residual)


class TemporalConvNet(nn.Module):
    def __init__(self, num_inputs, num_channels, kernel_size=3, dropout=0.1):
        super(TemporalConvNet, self).__init__()
        layers = []
        for i, out_channels in enumerate(num_channels):
            in_channels = num_inputs if i == 0 else num_channels[i - 1]
            dilation = 2 ** i
            layers.append(
                TemporalBlock(
                    in_channels,
                    out_channels,
                    kernel_size=kernel_size,
                    dilation=dilation,
                    dropout=dropout,
                )
            )
        self.network = nn.Sequential(*layers)

    def forward(self, x):
        return self.network(x)


class CNNBranch(nn.Module):
    def __init__(self, input_channels=8, cnn_channels=(32, 64, 128), dropout=0.1):
        super(CNNBranch, self).__init__()
        self.features = nn.Sequential(
            nn.Conv1d(input_channels, cnn_channels[0], kernel_size=7, padding=3),
            nn.BatchNorm1d(cnn_channels[0]),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(kernel_size=2, stride=2),

            nn.Conv1d(cnn_channels[0], cnn_channels[1], kernel_size=5, padding=2),
            nn.BatchNorm1d(cnn_channels[1]),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(kernel_size=2, stride=2),

            nn.Conv1d(cnn_channels[1], cnn_channels[2], kernel_size=3, padding=1),
            nn.BatchNorm1d(cnn_channels[2]),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
        )
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.out_dim = cnn_channels[-1]

    def forward(self, x):
        x = self.features(x)
        x = self.pool(x)
        return x.view(x.size(0), -1)


class PureCNNTCNModel(nn.Module):
    def __init__(
        self,
        time_input,
        tcn_channels,
        input_channels=8,
        num_classes=5,
        cnn_channels=(32, 64, 128),
        cnn_dropout=0.1,
        tcn_kernel_size=3,
        tcn_dropout=0.1,
    ):
        super(PureCNNTCNModel, self).__init__()
        self.time_input = time_input

        self.cnn_branch = CNNBranch(
            input_channels=input_channels,
            cnn_channels=cnn_channels,
            dropout=cnn_dropout,
        )
        self.tcn = TemporalConvNet(
            num_inputs=time_input,
            num_channels=tcn_channels,
            kernel_size=tcn_kernel_size,
            dropout=tcn_dropout,
        )
        self.tcn_pool = nn.AdaptiveAvgPool1d(1)

        fusion_dim = self.cnn_branch.out_dim + tcn_channels[-1]
        self.classifier = nn.Linear(fusion_dim, num_classes)

    def forward(self, input):
        batch_size = input.size(0)

        cnn_input = input.permute(0, 2, 1)
        cnn_feat = self.cnn_branch(cnn_input)

        tcn_input = input.reshape(batch_size, -1, self.time_input).permute(0, 2, 1)
        tcn_feat = self.tcn(tcn_input)
        tcn_feat = self.tcn_pool(tcn_feat).view(batch_size, -1)

        combined_features = torch.cat((cnn_feat, tcn_feat), dim=1)
        return self.classifier(combined_features)
