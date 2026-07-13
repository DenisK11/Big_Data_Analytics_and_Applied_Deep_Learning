from PIL import Image
from sklearn.cluster import AgglomerativeClustering

import numpy as np
import random

# ------------------------------------
# Image Reading & Output Generation
# ------------------------------------

# Reads an image from the disk and encodes it as a features vector
def readImage(imgPath: str):
    result = []
    im = Image.open(imgPath)
    # Convert to RGB to standardize pixel checking
    im = im.convert('RGB')
    pixels = im.load()
    
    w = im.size[0]
    h = im.size[1]
    
    for x in range(w):
        for y in range(h):
            # A black pixel is considered a sample point
            if pixels[x, y] == (0, 0, 0):
                # Scale features in the [0, 1] interval
                result.append(np.array([x / w, y / h]))
                
    return np.array(result)

# Generates an output image where each cluster is colored with a different color.
def save_clustered_image(original_img_path: str, labels: np.ndarray, output_path: str):
    im = Image.open(original_img_path).convert('RGB')
    w, h = im.size

    # Create a blank white canvas for the output
    out_im = Image.new('RGB', (w, h), (255, 255, 255))
    out_pixels = out_im.load()
    original_pixels = im.load()

    # Generate random colors for each cluster
    unique_labels = np.unique(labels)
    colors = {}
    for label in unique_labels:
        if label == -1:
            # Noise points (used by DBSCAN) colored black
            colors[label] = (0, 0, 0)
        else:
            colors[label] = (random.randint(0, 255), random.randint(0, 255), random.randint(0, 255))

    # Assign colors to the original black pixels based on their cluster label
    point_idx = 0
    for x in range(w):
        for y in range(h):
            if original_pixels[x, y] == (0, 0, 0):
                out_pixels[x, y] = colors[labels[point_idx]]
                point_idx += 1

    out_im.save(output_path)
    print(f"Saved clustered image to {output_path}")

# ----------------------------
# Algorithm Implementations
# ----------------------------

# K-means clustering implementation
class KMeans:
    def __init__(self, k: int, max_iters: int = 100, random_state: int = 42):
        self.k = k
        self.max_iters = max_iters
        np.random.seed(random_state)
        
    def fit_predict(self, X: np.ndarray):
        # Initialize centroids randomly by picking k points from the dataset
        random_indices = np.random.choice(X.shape[0], self.k, replace=False)
        centroids = X[random_indices]
        
        labels = np.zeros(X.shape[0])
        
        for _ in range(self.max_iters):
            # Compute Euclidean distances from all points to all centroids
            distances = np.linalg.norm(X[:, np.newaxis] - centroids, axis=2)
            
            # Assign points to the closest centroid
            labels = np.argmin(distances, axis=1)
            
            # Update centroids to be the mean of the assigned points
            new_centroids = np.array([
                X[labels == i].mean(axis=0) if np.any(labels == i) else centroids[i] 
                for i in range(self.k)
            ])
            
            # Check for convergence
            if np.all(centroids == new_centroids):
                break

            centroids = new_centroids
            
        return labels

# DBSCAN clustering implementation
class DBSCAN:
    def __init__(self, eps: float, min_samples: int):
        self.eps = eps
        self.min_samples = min_samples
        
    def fit_predict(self, X: np.ndarray):
        n_samples = X.shape[0]
        # -2 means unvisited, -1 means noise, >= 0 denotes cluster IDs
        labels = np.full(n_samples, -2) 
        cluster_id = 0
        
        for i in range(n_samples):
            if labels[i] != -2: # Skip if already visited
                continue
                
            neighbors = self.get_neighbors(X, i)
            
            if len(neighbors) < self.min_samples:
                labels[i] = -1 # Mark as noise
            else:
                self.expand_cluster(X, labels, i, neighbors, cluster_id)
                cluster_id += 1
                
        return labels
        
    def get_neighbors(self, X: np.ndarray, point_idx: int):
        # Compute Euclidean distance
        distances = np.linalg.norm(X - X[point_idx], axis=1)
        return np.where(distances <= self.eps)[0].tolist()
        
    def expand_cluster(self, X: np.ndarray, labels: np.ndarray, point_idx: int, neighbors: list, cluster_id: int):
        labels[point_idx] = cluster_id
        
        # We use a while loop because 'neighbors' can grow dynamically
        i = 0
        while i < len(neighbors):
            neighbor_idx = neighbors[i]
            
            if labels[neighbor_idx] == -1:
                # Change noise to border point
                labels[neighbor_idx] = cluster_id
                
            elif labels[neighbor_idx] == -2: # If unvisited
                labels[neighbor_idx] = cluster_id
                new_neighbors = self.get_neighbors(X, neighbor_idx)
                
                if len(new_neighbors) >= self.min_samples:
                    neighbors.extend(new_neighbors)
            i += 1

# Single linkage (hierarchical clustering) using scikit-learn
def run_single_linkage(X: np.ndarray, distance_threshold: float):
    # When distance_threshold is provided, n_clusters must be None
    model = AgglomerativeClustering(n_clusters=None, distance_threshold=distance_threshold, linkage='single')
    return model.fit_predict(X)


# The defacto main function

input_image_path = "full.png" 

# Extract and scale features
X = readImage(input_image_path)
print(f"Extracted {len(X)} sample points from {input_image_path}.")

# 1. K-Means
kmeans = KMeans(k=6, random_state=67)
kmeans_labels = kmeans.fit_predict(X)
save_clustered_image(input_image_path, kmeans_labels, "kmeans_output.png")

# 2. DBSCAN
# The threshold is small because our coordinates are scaled to [0, 1]
dbscan = DBSCAN(eps=0.02, min_samples=1) 
dbscan_labels = dbscan.fit_predict(X)
save_clustered_image(input_image_path, dbscan_labels, "dbscan_output.png")

# 3. Single Linkage
single_linkage_labels = run_single_linkage(X, distance_threshold=0.01)
save_clustered_image(input_image_path, single_linkage_labels, "single_linkage_output.png")