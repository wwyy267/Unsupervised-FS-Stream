import os

import numpy as np
import torch
from scipy.io import loadmat, savemat
from scipy.optimize import linear_sum_assignment
from sklearn.cluster import KMeans
from sklearn.metrics import accuracy_score, normalized_mutual_info_score
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from torch.utils.data import DataLoader, TensorDataset

from OnlineGMM import OnlineGMM
from config import load_args

seed = 42
np.random.seed(seed)
torch.manual_seed(seed)
torch.cuda.manual_seed_all(seed)
g = torch.Generator()
g.manual_seed(seed)
DEVICE = "cuda:0" if torch.cuda.is_available() else "cpu"


def clustering_acc(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=np.int64)
    y_pred = np.asarray(y_pred, dtype=np.int64)
    assert y_pred.size == y_true.size
    D = max(y_pred.max(), y_true.max()) + 1
    w = np.zeros((D, D), dtype=np.int64)
    for i in range(y_pred.size):
        w[y_pred[i], y_true[i]] += 1
    row_ind, col_ind = linear_sum_assignment(w.max() - w)
    return sum([w[i, j] for i, j in zip(row_ind, col_ind)]) / y_pred.size


def average_accuracy(y_true, y_pred):
    classes = np.unique(y_true)
    acc_list = []
    for cls in classes:
        idx = y_true == cls
        acc_cls = np.mean(y_pred[idx] == y_true[idx])
        acc_list.append(acc_cls)
    return np.mean(acc_list)


def run_experiment():
    args = load_args()
    mat = loadmat(args.dataset_path)
    raw_features = mat['data']
    scaler = StandardScaler()
    scaled_features = scaler.fit_transform(raw_features)
    features = torch.tensor(scaled_features, dtype=torch.float32)
    labels = torch.tensor(mat['label'].squeeze(), dtype=torch.long)
    dataset = TensorDataset(features, labels)

    all_k = args.all_k
    final_metrics = {
        'k_list': all_k,
        'svm_acc_mean': [], 'svm_acc_std': [],
        'knn_acc_mean': [], 'knn_acc_std': [],
        'clustering_acc_mean': [], 'clustering_acc_std': [],
        'nmi_mean': [], 'nmi_std': []
    }

    temp_results = {k: {'svm': [], 'knn': [], 'acc': [], 'nmi': []} for k in all_k}

    n_repeats = 5
    for repeat in range(n_repeats):
        print(f"\n=== Experiment {repeat + 1}/{n_repeats} ===")

        data_loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True, generator=g)

        dim = features.shape[1]
        model = OnlineGMM(k=args.k, dim=dim, device=DEVICE)

        model.fit(
            data_loader=data_loader,
            epochs=args.epochs,
            out_dim=args.out_dim,
            lr=args.lr,
            num_epochs=args.num_epochs,
            nanpta1=args.nanpta1,
            nanpta2=args.nanpta2
        )

        W_t = model.W_t.detach().cpu()
        norms = torch.norm(W_t, dim=1)
        sorted_indices = torch.argsort(norms, descending=True)
        true_labels = labels.numpy()

        for K in all_k:
            top_k_idx = sorted_indices[:K]
            selected_features = features[:, top_k_idx].cpu().numpy()

            X_train, X_test, y_train, y_test = train_test_split(
                selected_features, true_labels, test_size=0.3, stratify=true_labels, random_state=None)
            svm = SVC(kernel='linear', C=1.0, random_state=None)
            svm.fit(X_train, y_train)
            y_pred_svm = svm.predict(X_test)
            svm_acc = average_accuracy(y_test, y_pred_svm)

            knn = KNeighborsClassifier(n_neighbors=5, metric='euclidean')
            knn.fit(X_train, y_train)
            y_pred_knn = knn.predict(X_test)
            knn_acc = accuracy_score(y_test, y_pred_knn)

            kmeans = KMeans(n_clusters=len(np.unique(true_labels)), random_state=0, n_init=5).fit(selected_features)
            y_pred_cluster = kmeans.labels_
            cluster_acc = clustering_acc(true_labels, y_pred_cluster)
            nmi_score = normalized_mutual_info_score(true_labels, y_pred_cluster)

            temp_results[K]['svm'].append(svm_acc)
            temp_results[K]['knn'].append(knn_acc)
            temp_results[K]['acc'].append(cluster_acc)
            temp_results[K]['nmi'].append(nmi_score)

    print("\n=== Final Results ===")
    for K in all_k:
        final_metrics['svm_acc_mean'].append(np.mean(temp_results[K]['svm']))
        final_metrics['svm_acc_std'].append(np.std(temp_results[K]['svm']))

        final_metrics['knn_acc_mean'].append(np.mean(temp_results[K]['knn']))
        final_metrics['knn_acc_std'].append(np.std(temp_results[K]['knn']))

        final_metrics['clustering_acc_mean'].append(np.mean(temp_results[K]['acc']))
        final_metrics['clustering_acc_std'].append(np.std(temp_results[K]['acc']))

        final_metrics['nmi_mean'].append(np.mean(temp_results[K]['nmi']))
        final_metrics['nmi_std'].append(np.std(temp_results[K]['nmi']))

        print(f"K={K}: "
              f"SVM={final_metrics['svm_acc_mean'][-1]:.4f}±{final_metrics['svm_acc_std'][-1]:.4f}, "
              f"KNN={final_metrics['knn_acc_mean'][-1]:.4f}±{final_metrics['knn_acc_std'][-1]:.4f}, "
              f"ACC={final_metrics['clustering_acc_mean'][-1]:.4f}±{final_metrics['clustering_acc_std'][-1]:.4f}, "
              f"NMI={final_metrics['nmi_mean'][-1]:.4f}±{final_metrics['nmi_std'][-1]:.4f}")

    result_dir = os.path.dirname(args.result_path)
    if result_dir:
        os.makedirs(result_dir, exist_ok=True)
    savemat(args.result_path, final_metrics)
    print(f"Results saved to: {args.result_path}")
