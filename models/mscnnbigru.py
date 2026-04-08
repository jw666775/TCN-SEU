import torch
import torch.nn as nn

class MSB(nn.Module):
    def __init__(self, in_channels, out_channels):
        super(MSB, self).__init__()
        # 多尺度卷积核：3,5,7
        # 保持in_channels输入，out_channels分给3个分支后合并，保证输出out_channels大小
        self.conv3 = nn.Conv1d(in_channels, out_channels // 3, kernel_size=3, padding=1)
        self.conv5 = nn.Conv1d(in_channels, out_channels // 3, kernel_size=5, padding=2)
        self.conv7 = nn.Conv1d(in_channels, out_channels - 2 * (out_channels // 3), kernel_size=7, padding=3)
        # 这里确保三路输出通道数和out_channels总和一致

        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        out3 = self.relu(self.conv3(x))
        out5 = self.relu(self.conv5(x))
        out7 = self.relu(self.conv7(x))
        out = torch.cat([out3, out5, out7], dim=1)
        return out

class MSB_mini(nn.Module):
    def __init__(self, in_channels, out_channels):
        super(MSB_mini, self).__init__()
        # 以三个3核卷积组成
        self.conv3_1 = nn.Conv1d(in_channels, out_channels // 3, kernel_size=3, padding=1)
        self.conv3_2 = nn.Conv1d(in_channels, out_channels // 3, kernel_size=3, padding=1)
        self.conv3_3 = nn.Conv1d(in_channels, out_channels - 2 * (out_channels // 3), kernel_size=3, padding=1)

        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        out1 = self.relu(self.conv3_1(x))
        out2 = self.relu(self.conv3_2(x))
        out3 = self.relu(self.conv3_3(x))
        out = torch.cat([out1, out2, out3], dim=1)
        return out

# (batch, channels, 224, 224)
# (batch, dim, seq_length)

# 定义 MSCNNBiGRUModel 网络架构
class MSCNNBiGRUModel(nn.Module):
    def __init__(self, time_input, hidden_layer_sizes, input_channels=1, num_classes=10,
                 conv1_out_channels=64,
                 msb1_out_channels=64,
                 msb2_out_channels=128,
                 msb3_out_channels=128,
                 msb_mini1_out_channels=192,
                 msb_mini2_out_channels=192,
                 conv_1x1_relu_out_channels=256,
                 pool_kernel_size=2,
                 pool_stride=2):
        """
                分类任务  params:
                time_input       : bigru 输入数据的维度
                hidden_layer_size: BiGRU 隐藏层的数目和维度
                input_channels   : mscnn 输入维度
                num_classes      : 分类数
                dropout_rate     : 随机丢弃神经元的概率
                """
        super(MSCNNBiGRUModel, self).__init__()

        # BiGRU层数
        self.num_layers = len(hidden_layer_sizes)
        self.bigru_layers = nn.ModuleList()  # 用于保存LSTM层的列表

        # 定义第一层BiGRU
        self.bigru_layers.append(
            nn.GRU(time_input, hidden_layer_sizes[0], batch_first=True, bidirectional=True))
        # 定义后续的BiGRU 层
        for i in range(1, self.num_layers):
            self.bigru_layers.append(
                nn.GRU(hidden_layer_sizes[i - 1] * 2, hidden_layer_sizes[i], batch_first=True, bidirectional=True))

        self.conv1 = nn.Conv1d(input_channels, conv1_out_channels, kernel_size=9, padding=4)
        self.relu = nn.ReLU(inplace=True)

        # MSB层的输入通道需要与上一层输出匹配
        self.msb1 = MSB(conv1_out_channels, msb1_out_channels)  # 保持channel=64
        self.pool1 = nn.MaxPool1d(kernel_size=pool_kernel_size, stride=pool_stride)

        self.msb2 = MSB(msb1_out_channels, msb2_out_channels)  # 64->128
        self.msb3 = MSB(msb2_out_channels, msb3_out_channels)  # 128->128
        self.pool2 = nn.MaxPool1d(kernel_size=pool_kernel_size, stride=pool_stride)

        self.msb_mini1 = MSB_mini(msb3_out_channels, msb_mini1_out_channels)  # 128 -> 192
        self.msb_mini2 = MSB_mini(msb_mini1_out_channels, msb_mini2_out_channels)  # 192 -> 192

        self.conv_1x1_relu = nn.Sequential(
            nn.Conv1d(msb_mini1_out_channels, conv_1x1_relu_out_channels, kernel_size=1),
            nn.ReLU(inplace=True)
        )

        # 平均池化
        self.avgpool = nn.AdaptiveAvgPool1d(1)
        # 线性层
        self.classifier = nn.Linear(conv_1x1_relu_out_channels+ hidden_layer_sizes[-1]*2, num_classes)

    def forward(self, input):
        # print(input.shape)
        # input shape:  torch.Size([batch, 1024, 8])
        batch_size = input.size(0)

        # 分支一：多尺度卷积网络
        # 预处理，改变输入形状， 输入 （batch_size, channels, length）
        # 改变输入形状
        x = input.permute(0, 2, 1)

        x = self.relu(self.conv1(x))  # (B,64,L)
        x = self.msb1(x)  # (B,64,L)
        x = self.pool1(x)  # (B,64,L/2)

        x = self.msb2(x)  # (B,128,L/2)
        x = self.msb3(x)  # (B,128,L/2)
        x = self.pool2(x)  # (B,128,L/4)

        x = self.msb_mini1(x)  # (B,192,L/4)
        x = self.msb_mini2(x)  # (B,192,L/4)

        x = self.conv_1x1_relu(x)  # (B,256,L/4)
        x = self.avgpool(x)  # torch.Size([32, 256, 1])
        x = x.view(x.size(0), -1)  # torch.Size([32, 256])

        # 分支二：时域 BiGRU 网络
        # 时域特征 送入BiGRU
        # 数据预处理
        # 注意：这里是 把数据进行了堆叠 把一个1024*8 的矩阵 进行 划分堆叠成形状为 128 * 64， 就使输入序列的长度降下来了
        time_input = input.view(batch_size, -1, 64)  # torch.Size([batch, 128, 64])
        # 送入BiGRU层
        # 输入形状，适应网络输入[batch, seq_length, dim]
        bigru_out = time_input
        # hidden 获取隐藏层数据
        for bigru in self.bigru_layers:
            bigru_out, hidden = bigru(bigru_out)  ## 进行一次BiGRU层的前向传播   (b, l, w)

        # 并行融合特征
        combined_features = torch.cat((x, bigru_out[:, -1, :]), dim=1)  # torch.Size([batch, 128 + 128])
        outputs = self.classifier(combined_features)  # torch.Size([batch, 10])
        return outputs