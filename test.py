from utils.helpers import load_config
from experiment.exp_cnntcn_pure import Experiment_PureCNNTCN
import torch
import argparse

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def parse_tcn_channels(value):
    return [int(item.strip()) for item in value.split(",") if item.strip()]


def parse_cnn_channels(value):
    return [int(item.strip()) for item in value.split(",") if item.strip()]


if __name__ == '__main__':
    config = load_config("configs/config.yaml")

    parser = argparse.ArgumentParser(description='PyTorch Pure CNN+TCN Testing')
    parser.add_argument('--num_classes', type=int, default=5, help='分类数')
    parser.add_argument('--cnn_channels', type=parse_cnn_channels, default=[32, 64, 128], help='CNN 通道，如 32,64,128')
    parser.add_argument('--cnn_dropout', type=float, default=0.1, help='CNN dropout')
    parser.add_argument('--time_input', type=int, default=64, help='TCN 分支每个时间步的特征维数')
    parser.add_argument('--tcn_channels', type=parse_tcn_channels, default=[32, 64], help='TCN 隐藏通道，如 32,64')
    parser.add_argument('--tcn_kernel_size', type=int, default=3, help='TCN 卷积核大小')
    parser.add_argument('--tcn_dropout', type=float, default=0.1, help='TCN dropout')
    args = parser.parse_args()

    config['model']['num_classes'] = args.num_classes
    config['model']['cnn_channels'] = args.cnn_channels
    config['model']['cnn_dropout'] = args.cnn_dropout
    config['model']['time_input'] = args.time_input
    config['model']['tcn_channels'] = args.tcn_channels
    config['model']['tcn_kernel_size'] = args.tcn_kernel_size
    config['model']['tcn_dropout'] = args.tcn_dropout
    config['model']['name'] = "PureCNNTCNModel"

    exp = Experiment_PureCNNTCN(config)

    print('>>>>>>> test pure CNN+TCN model : >>>>>>>>>>>>>>>>>>>>>>>>>>')
    print(f"device: {device}")
    print(f"CNN channels: {args.cnn_channels}")
    print(f"TCN channels: {args.tcn_channels}")
    exp.test(device)
