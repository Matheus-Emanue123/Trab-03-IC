import numpy as np
from scipy.optimize import linear_sum_assignment


def optimal_map(cluster_labels, true_labels, n_clusters, classes):
    cost = np.zeros((n_clusters, len(classes)), dtype=int)
    for ci in range(n_clusters):
        mask = cluster_labels == ci
        for cj, cls in enumerate(classes):
            cost[ci, cj] = (true_labels[mask] == cls).sum()

    row_ind, col_ind = linear_sum_assignment(-cost)
    return {row_ind[i]: classes[col_ind[i]] for i in range(len(row_ind))}


def labels_from_map(labels, mapping):
    return np.array([mapping[label] for label in labels])


def cluster_purity(labels, y_true, k):
    total = len(y_true)
    score = 0
    for cluster_id in range(k):
        mask = labels == cluster_id
        if mask.sum() > 0:
            score += np.bincount(y_true[mask]).max()
    return score / total
