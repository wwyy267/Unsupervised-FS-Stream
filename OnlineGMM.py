import torch
import torch.nn as nn
from sklearn.cluster import KMeans
import torch.nn.functional as F


class OnlineGMM:

    def __init__(self, k: int, dim: int, device: str ):

        self.k = k
        self.dim = dim
        self.device = device
        self.tao = 100
        self.zeta = 10

        self.W_t = None
        self.weights = torch.ones(k, device=device) / k  
        self.means = torch.randn(k, dim, device=device)  
        self.covariances = torch.stack([
            torch.eye(dim, device=device) * 0.1 + torch.eye(dim, device=device) * 1e-3 for _ in range(k)
        ])

        self.prototypes = torch.randn(k, dim, device=device)  

        self.N_t = 0  


    def initial_parameters(self, x: torch.Tensor) -> torch.Tensor:
        n_samples = x.shape[0]
        self.N_t = self.N_t+n_samples
        kmeans = KMeans(n_clusters=self.k, n_init=1)
        kmeans.fit(x.cpu().detach().numpy())
        self.prototypes = torch.tensor(kmeans.cluster_centers_, device=self.device)


        cosine_similarities = self.ComputeCosinSim(x,self.prototypes)
        tau = 0.3
        gamma = torch.nn.functional.softmax(cosine_similarities/tau, dim=1)

        self.means = self.prototypes
        for j in range(self.k):
            gamma_j = gamma[:, j]
            sum_gamma_j = torch.sum(gamma_j)

            self.weights[j] = sum_gamma_j / self.N_t

            mu_j = self.means[j] 
            diff = x - mu_j
            cov_j = torch.zeros(diff.shape[1], diff.shape[1], device=self.device)
            for i in range(diff.shape[0]):
                cov_j += gamma_j[i] * torch.ger(diff[i], diff[i])
            cov_j /= gamma_j.sum()

            self.covariances[j] = cov_j


    def ComputeCosinSim(self, X, Y):
        norm_X = torch.norm(X, dim=1, keepdim=True)
        norm_Y = torch.norm(Y, dim=1, keepdim=True)

        cosine_similarity = torch.mm(X, Y.t()) / (norm_X * norm_Y.t() + 0.0001)
        return cosine_similarity

    def update_parameters(self, x: torch.Tensor):
        n_samples = x.shape[0]

        tau = 0.3
        prev_prototypes=self.prototypes
        cosine_similarities = self.ComputeCosinSim(x, prev_prototypes)
        gamma = torch.nn.functional.softmax(cosine_similarities/tau, dim=1)

        weighted_sum = torch.matmul(gamma.T, x)  
        numerator = (self.N_t * prev_prototypes +  weighted_sum)
        self.prototypes = numerator / (self.N_t + n_samples)

        self.means = self.prototypes
        for j in range(self.k):
            gamma_j = gamma[:, j]  
            sum_gamma_j = torch.sum(gamma_j)

            self.weights[j] = (self.N_t * self.weights[j] + sum_gamma_j) / (self.N_t + n_samples)

            mu_j = self.means[j] 
            diff = x - mu_j 

            weighted_diff = diff * gamma_j.unsqueeze(1)
            weighted_outer = weighted_diff.T @ diff  

            cov_j = (self.N_t * self.covariances[j] + weighted_outer) / (self.N_t + n_samples)  # (d, d)
            cov_j = torch.clamp(cov_j, min=1e-6, max=1e6)
            self.covariances[j] = cov_j
        self.N_t = self.N_t + n_samples


    def GMM_loss(self, W_t, tao):

        mu_t = torch.mean(self.means, dim=0)
        loss1 = torch.einsum('dr,kde,er->', W_t, self.covariances, W_t) / (self.k * tao)
        means_centered = self.means - mu_t 
        outer_products = means_centered.unsqueeze(2) @ means_centered.unsqueeze(1)
        loss2 = torch.einsum('dr,kde,er->', W_t, outer_products, W_t) / (self.k * tao)

        loss = torch.log(loss1 + 1e-8) - torch.log(loss2 + 1e-8)
        return loss

    def L21_loss(self, W_t):
        return torch.sum(torch.norm(W_t, p=2, dim=1))


    def assign_labels(self, x):
        dists = torch.norm(x.unsqueeze(1) - self.means.unsqueeze(0), dim=2)
        labels = torch.argmin(dists, dim=1) 
        return labels

    def compute_fai(self, x, W, labels, ζ=None):
        k = self.prototypes.shape[0] 
        d_proj = W.shape[1]
        x_proj = x @ W 
        C_proj = self.prototypes @ W 
        fai = torch.zeros(k, device=self.device)
        zeta = self.zeta if ζ is None else ζ

        for j in range(k):
            mask = (labels == j)
            Z_j = mask.sum().item()
            if Z_j == 0:
                fai[j] = 0.0
            else:
                x_j = x_proj[mask]
                diff = x_j - C_proj[j]
                wj = max(self.weights[j].item(), 1e-6)
                fai[j] = torch.norm(diff, p=2, dim=1).sum() / (Z_j * torch.log(torch.tensor(wj * self.N_t + zeta, dtype=torch.float32)))

        fai = torch.clamp(fai, min=1e-2)
        return fai

    def proco_loss(self, x, W_t, fai, labels):

        batch_size = x.shape[0]

        x_w = torch.matmul(x, W_t) 
        c_w = torch.matmul(self.prototypes, W_t) 

        c_w_labels = c_w[labels] 
        fai_labels = fai[labels]  

        x_w_norm = F.normalize(x_w, p=2, dim=1)  
        c_w_labels_norm = F.normalize(c_w_labels, p=2, dim=1)

        numerator_logits = torch.sum(x_w_norm * c_w_labels_norm, dim=1) / (fai_labels + 1e-8)


        x_w_exp = x_w.unsqueeze(1)  
        c_w_exp = c_w.unsqueeze(0)  
        fai_exp = fai.unsqueeze(0) 

        x_w_exp_norm = F.normalize(x_w_exp, p=2, dim=-1)
        c_w_exp_norm = F.normalize(c_w_exp, p=2, dim=-1)
        logits_all = torch.sum(x_w_exp_norm * c_w_exp_norm, dim=2) / (fai_exp + 1e-8)

        max_logits_all, _ = logits_all.max(dim=1, keepdim=True)

        logits_all_stable = torch.clamp(logits_all - max_logits_all, min=-30, max=30)
        numerator_logits_stable = torch.clamp(numerator_logits - max_logits_all.squeeze(), min=-30, max=30)

        numerator = torch.exp(numerator_logits_stable) 
        denominator = torch.sum(torch.exp(logits_all_stable), dim=1)

        loss = - torch.log((numerator + 1e-8) / (denominator + 1e-8)).mean()
        return loss

    def fit(self, data_loader, epochs, out_dim, lr, num_epochs, nanpta1, nanpta2):
        W_t = nn.Parameter(torch.empty(self.dim, out_dim, device=self.device, requires_grad=True))
        nn.init.xavier_uniform_(W_t)
        optimizer = torch.optim.Adam([W_t], lr=lr)

        for epoch in range(epochs):
            for i, x in enumerate(data_loader):
                x = x[0] if isinstance(x, (tuple, list)) else x
                x = x.to(self.device)

                if self.N_t == 0:
                    self.initial_parameters(x)
                    labels = self.assign_labels(x)
                else:
                    self.update_parameters(x)
                    labels = self.assign_labels(x)

                for inner in range(num_epochs):
                    loss1 = self.GMM_loss(W_t, self.tao)
                    loss2 = self.L21_loss(W_t)
                    loss3 = self.GMM_loss(W_t, tao=0.5)
                    loss = loss1 + nanpta1 * loss2 + nanpta2 * loss3
                    optimizer.zero_grad()
                    loss.backward()
                    optimizer.step()

        self.W_t = W_t.detach()


