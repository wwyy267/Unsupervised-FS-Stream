import argparse
import os

def load_args():
    parser = argparse.ArgumentParser(description='DG')
    parser.add_argument('--out_dim', type=int, default=200, help='m-dimension subspace')
    parser.add_argument('--nanpta1', type=float, default=1e-3, help='L21_loss hyperparameter')
    parser.add_argument('--nanpta2', type=float, default=1, help='Prototypical contrastive loss hyperparameter')
    parser.add_argument('--lr', type=float, default=1e-5, help='learning rate')
    parser.add_argument('--num_epochs', type=int, default=20, help='number of epochs')
    parser.add_argument('--k', type=int, default=26, help='number of classes')
    parser.add_argument('--epochs', type=int, default=1, help='the number of training data iterations')
    parser.add_argument('--batch_size', type=int, default=1000, help='dataloader batch size')
    parser.add_argument('--all_k', type=str, default='range(10, 201, 10)', help='feature dimensions list, supports range(start, stop[, step]) or comma separated values')
    parser.add_argument('--dataset_path', type=str, default='data/isolet.mat', help='dataset path')

    args = parser.parse_args([])
    args.all_k = parse_all_k(args.all_k)
    dataset_name = os.path.splitext(os.path.basename(args.dataset_path))[0]
    args.result_path = f'result/{dataset_name}_all_metrics.mat'
    return args

def parse_all_k(value: str):
    text = value.strip()
    if text.startswith('range(') and text.endswith(')'):
        inner = text[len('range('):-1]
        parts = [item.strip() for item in inner.split(',') if item.strip()]
        if len(parts) == 2:
            start, stop = map(int, parts)
            step = 10
        elif len(parts) == 3:
            start, stop, step = map(int, parts)
        else:
            raise ValueError("all_k range format must be range(start, stop[, step])")
        return list(range(start, stop, step))

    return [int(item.strip()) for item in text.split(',') if item.strip()]
