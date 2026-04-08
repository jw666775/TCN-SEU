from utils.helpers import load_config
from experiment.exp_cnntcn_pure import Experiment_PureCNNTCN
import torch
import argparse
import numpy as np

SEED = 42
np.random.seed(SEED)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def parse_tcn_channels(value):
    return [int(item.strip()) for item in value.split(",") if item.strip()]


def parse_cnn_channels(value):
    return [int(item.strip()) for item in value.split(",") if item.strip()]


if __name__ == '__main__':
    config = load_config("configs/config.yaml")

    parser = argparse.ArgumentParser(description='PyTorch Pure CNN+TCN Training')
    parser.add_argument('--batch_size', type=int, default=128, help='Input batch size for training')
    parser.add_argument('--epochs', type=int, default=50, help='Number of epochs to train')
    parser.add_argument('--learning_rate', type=float, default=0.0003, help='Learning rate')
    parser.add_argument('--num_classes', type=int, default=5, help='分类数')
    parser.add_argument('--cnn_channels', type=parse_cnn_channels, default=[32, 64, 128], help='CNN 通道，如 32,64,128')
    parser.add_argument('--cnn_dropout', type=float, default=0.1, help='CNN dropout')
    parser.add_argument('--time_input', type=int, default=64, help='TCN 分支每个时间步的特征维数')
    parser.add_argument('--tcn_channels', type=parse_tcn_channels, default=[32, 64], help='TCN 隐藏通道，如 32,64')
    parser.add_argument('--tcn_kernel_size', type=int, default=3, help='TCN 卷积核大小')
    parser.add_argument('--tcn_dropout', type=float, default=0.1, help='TCN dropout')

    args = parser.parse_args()

    config['training']['batch_size'] = args.batch_size
    config['training']['epochs'] = args.epochs
    config['training']['learning_rate'] = args.learning_rate
    config['model']['num_classes'] = args.num_classes
    config['model']['cnn_channels'] = args.cnn_channels
    config['model']['cnn_dropout'] = args.cnn_dropout
    config['model']['time_input'] = args.time_input
    config['model']['tcn_channels'] = args.tcn_channels
    config['model']['tcn_kernel_size'] = args.tcn_kernel_size
    config['model']['tcn_dropout'] = args.tcn_dropout
    config['model']['name'] = "PureCNNTCNModel"

    exp = Experiment_PureCNNTCN(config)

    print('>>>>>>> start training pure CNN+TCN model : >>>>>>>>>>>>>>>>>>>>>>>>>>')
    print(f"device: {device}")
    print(f"CNN channels: {args.cnn_channels}")
    print(f"TCN branch input reshape: (batch, 1024, 8) -> (batch, 128, {args.time_input}) -> (batch, {args.time_input}, 128)")
    print(f"TCN channels: {args.tcn_channels}")
    exp.train(device)
