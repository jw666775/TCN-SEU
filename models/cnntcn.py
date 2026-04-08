import torch
import torch.nn as nn
from torch.nn.utils import weight_norm


class MSB(nn.Module):
    def __init__(self, in_channels, out_channels):
        super(MSB, self).__init__()
        self.conv3 = nn.Conv1d(in_channels, out_channels // 3, kernel_size=3, padding=1)
        self.conv5 = nn.Conv1d(in_channels, out_channels // 3, kernel_size=5, padding=2)
        self.conv7 = nn.Conv1d(
            in_channels,
            out_channels - 2 * (out_channels // 3),
            kernel_size=7,
            padding=3,
        )
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        out3 = self.relu(self.conv3(x))
        out5 = self.relu(self.conv5(x))
        out7 = self.relu(self.conv7(x))
        return torch.cat([out3, out5, out7], dim=1)


class MSB_mini(nn.Module):
    def __init__(self, in_channels, out_channels):
        super(MSB_mini, self).__init__()
        self.conv3_1 = nn.Conv1d(in_channels, out_channels // 3, kernel_size=3, padding=1)
        self.conv3_2 = nn.Conv1d(in_channels, out_channels // 3, kernel_size=3, padding=1)
        self.conv3_3 = nn.Conv1d(
            in_channels,
            out_channels - 2 * (out_channels // 3),
            kernel_size=3,
            padding=1,
        )
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        out1 = self.relu(self.conv3_1(x))
        out2 = self.relu(self.conv3_2(x))
        out3 = self.relu(self.conv3_3(x))
        return torch.cat([out1, out2, out3], dim=1)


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


class CNNTCNModel(nn.Module):
    def __init__(
        self,
        time_input,
        tcn_channels,
        input_channels=8,
        num_classes=5,
        tcn_kernel_size=3,
        tcn_dropout=0.1,
        conv1_out_channels=32,
        msb1_out_channels=32,
        msb2_out_channels=64,
        msb3_out_channels=64,
        msb_mini1_out_channels=128,
        msb_mini2_out_channels=128,
        conv_1x1_relu_out_channels=192,
        pool_kernel_size=2,
        pool_stride=2,
    ):
        super(CNNTCNModel, self).__init__()

        self.time_input = time_input

        # CNN 分支
        self.conv1 = nn.Conv1d(input_channels, conv1_out_channels, kernel_size=9, padding=4)
        self.relu = nn.ReLU(inplace=True)
        self.msb1 = MSB(conv1_out_channels, msb1_out_channels)
        self.pool1 = nn.MaxPool1d(kernel_size=pool_kernel_size, stride=pool_stride)
        self.msb2 = MSB(msb1_out_channels, msb2_out_channels)
        self.msb3 = MSB(msb2_out_channels, msb3_out_channels)
        self.pool2 = nn.MaxPool1d(kernel_size=pool_kernel_size, stride=pool_stride)
        self.msb_mini1 = MSB_mini(msb3_out_channels, msb_mini1_out_channels)
        self.msb_mini2 = MSB_mini(msb_mini1_out_channels, msb_mini2_out_channels)
        self.conv_1x1_relu = nn.Sequential(
            nn.Conv1d(msb_mini2_out_channels, conv_1x1_relu_out_channels, kernel_size=1),
            nn.ReLU(inplace=True),
        )
        self.avgpool = nn.AdaptiveAvgPool1d(1)

        # TCN 分支
        self.tcn = TemporalConvNet(
            num_inputs=time_input,
            num_channels=tcn_channels,
            kernel_size=tcn_kernel_size,
            dropout=tcn_dropout,
        )
        self.tcn_pool = nn.AdaptiveAvgPool1d(1)

        fusion_dim = conv_1x1_relu_out_channels + tcn_channels[-1]
        self.classifier = nn.Linear(fusion_dim, num_classes)

    def forward(self, input):
        batch_size = input.size(0)

        # 分支一: CNN，直接吃原始时间序列并转成 Conv1d 格式
        cnn_input = input.permute(0, 2, 1)
        cnn_feat = self.relu(self.conv1(cnn_input))
        cnn_feat = self.msb1(cnn_feat)
        cnn_feat = self.pool1(cnn_feat)
        cnn_feat = self.msb2(cnn_feat)
        cnn_feat = self.msb3(cnn_feat)
        cnn_feat = self.pool2(cnn_feat)
        cnn_feat = self.msb_mini1(cnn_feat)
        cnn_feat = self.msb_mini2(cnn_feat)
        cnn_feat = self.conv_1x1_relu(cnn_feat)
        cnn_feat = self.avgpool(cnn_feat).view(batch_size, -1)

        # 分支二: TCN，沿用原 BiGRU 的重排逻辑
        # (B, 1024, 8) -> (B, 128, 64) -> (B, 64, 128)
        tcn_input = input.reshape(batch_size, -1, self.time_input).permute(0, 2, 1)
        tcn_feat = self.tcn(tcn_input)
        tcn_feat = self.tcn_pool(tcn_feat).view(batch_size, -1)

        combined_features = torch.cat((cnn_feat, tcn_feat), dim=1)
        return self.classifier(combined_features)
