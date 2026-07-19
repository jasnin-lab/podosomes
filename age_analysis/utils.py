import os
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

def get_all_files(directory,file_types=['.mrc','.rec']):
    file_paths = []
    for dirpath, _, filenames in os.walk(directory):
        for filename in filenames:
            file_paths.append(os.path.join(dirpath, filename))
    fp = []
    for file_type in file_types:
        fp.append([_ for _ in file_paths if file_type in _])
    file_paths = np.concatenate(fp)
    file_paths = [_ for _ in file_paths if os.path.exists(_)]
    return file_paths


def max_angular_separation_clustering(X, n_clusters=3, max_iter=100):
    """
    Clusters points on a unit sphere into n_clusters such that the
    angular distance between different cluster centers is maximized.

    :param X: (N, D) array of points on the unit sphere (must be L2 normalized)
    :param n_clusters: Number of target clusters (set to 3 for your case)
    :param max_iter: Maximum number of iterations
    """
    # Ensure data is normalized on the unit sphere
    X = X / np.linalg.norm(X, axis=1, keepdims=True)
    n_samples = X.shape[0]

    # Start with a random point as the first center
    centers = [X[np.random.randint(0, n_samples)]]

    # Select the n_custers centers spanning the data
    while len(centers) < n_clusters:
        # Calculate cosine similarity of all points to the already selected centers
        sim_matrix = cosine_similarity(X, np.array(centers))
        max_sim_to_any_center = np.max(sim_matrix, axis=1)

        # Select the point that is furthest to its closest center
        next_center_idx = np.argmin(max_sim_to_any_center)
        centers.append(X[next_center_idx])

    centers = np.array(centers)

    # Optimization loop
    old_labels = np.zeros(n_samples)
    for iteration in range(max_iter):
        # Assign points to the closest center based on highest Cosine Similarity
        sim_to_centers = cosine_similarity(X, centers)
        labels = np.argmax(sim_to_centers, axis=1)

        # If assignments didn't change, we have converged
        if np.array_equal(labels, old_labels):
            break
        old_labels = labels.copy()

        # Update centers: compute mean of the cluster and re-project to the unit sphere
        for c in range(n_clusters):
            cluster_points = X[labels == c]
            if len(cluster_points) > 0:
                mean_vector = np.mean(cluster_points, axis=0)
                # Re-normalize to bring it back to the sphere surface
                centers[c] = mean_vector / np.linalg.norm(mean_vector)

    return labels, centers