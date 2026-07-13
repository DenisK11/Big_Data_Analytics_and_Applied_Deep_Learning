import time
import math
import random
from PIL import Image

# ==========================================
# Distance Tracking
# ==========================================
distance_computations = 0

def compute_distance(p1, p2):
    global distance_computations
    distance_computations += 1
    # Standard Euclidean distance: sqrt((x1-x2)^2 + (y1-y2)^2)
    return math.sqrt((p1[0] - p2[0])**2 + (p1[1] - p2[1])**2)

# ==========================================
# Disjoint-Set Forest (DSF)
# ==========================================
class DSF:
    def __init__(self):
        self.parent = {}
        self.rank = {}

    def addSet(self, x):
        self.parent[x] = x
        self.rank[x] = 0

    def getSet(self, x):
        if x != self.parent[x]:
            self.parent[x] = self.getSet(self.parent[x])
        return self.parent[x]

    def union(self, x, y):
        rootX = self.getSet(x)
        rootY = self.getSet(y)
        
        if rootX != rootY:
            if self.rank[rootX] < self.rank[rootY]:
                self.parent[rootX] = rootY
            elif self.rank[rootX] > self.rank[rootY]:
                self.parent[rootY] = rootX
            else:
                self.parent[rootY] = rootX
                self.rank[rootX] += 1

# ==========================================
# Data Loading & Image Output
# ==========================================
def readImage(imgPath: str):
    points = []
    im = Image.open(imgPath).convert('RGB')

    pixels = im.load()
    w, h = im.size
    
    for x in range(w):
        for y in range(h):
            if pixels[x, y] == (0, 0, 0): 
                # Scale features in [0, 1] interval
                points.append((x / w, y / h))

    return points, w, h

def save_clustered_image(w, h, points, dsf, output_path: str):
    out_im = Image.new('RGB', (w, h), (255, 255, 255))
    out_pixels = out_im.load()
    
    # Get cluster roots
    roots = [dsf.getSet(i) for i in range(len(points))]
    unique_roots = list(set(roots))
    
    # Assign random colors
    colors = {root: (random.randint(0, 200), random.randint(0, 200), random.randint(0, 200)) 
              for root in unique_roots}
    
    for idx, (x_scaled, y_scaled) in enumerate(points):
        # Use round() to avoid the white aliasing lines
        x = int(round(x_scaled * w))
        y = int(round(y_scaled * h))
        
        # Clamp to image boundaries
        x = min(max(x, 0), w - 1)
        y = min(max(y, 0), h - 1)
        
        out_pixels[x, y] = colors[roots[idx]]
        
    out_im.save(output_path)
    print(f"[*] Saved: {output_path} ({len(unique_roots)} clusters found)")

# ==========================================
# Clustering Approaches
# ==========================================

def run_brute_force(points, d):
    print("\n--- Running Brute-Force Single Linkage ---")
    dsf = DSF()

    for i in range(len(points)): 
        dsf.addSet(i)

    start = time.time()

    for i in range(len(points)):
        for j in range(i + 1, len(points)):
            if compute_distance(points[i], points[j]) < d:
                dsf.union(i, j)

    return dsf, time.time() - start

def run_grid_technique(points, d):
    print("\n--- Running Grid Technique Single Linkage ---")
    dsf = DSF()
    for i in range(len(points)): 
        dsf.addSet(i)

    start = time.time()
    
    # Build grid
    grid = {}
    for idx, (x, y) in enumerate(points):
        cell = (int(x / d), int(y / d))
        if cell not in grid: 
            grid[cell] = []

        grid[cell].append(idx)
        
    # Check 9 cells (current + 8 neighbors)
    for (cx, cy), cell_points in grid.items():
        for dx in [-1, 0, 1]:
            for dy in [-1, 0, 1]:
                neighbor = (cx + dx, cy + dy)
                if neighbor in grid:
                    for p1 in cell_points:
                        for p2 in grid[neighbor]:
                            if p1 < p2 and compute_distance(points[p1], points[p2]) < d:
                                dsf.union(p1, p2)
    return dsf, time.time() - start

def run_lsh_technique(points, d, B=20, R=3):
    print("\n--- Running LSH Technique ---")
    dsf = DSF()
    for i in range(len(points)): 
        dsf.addSet(i)
    start = time.time()
    
    # Random projections for Euclidean LSH
    random.seed(67)
    vecs = [(math.cos(a), math.sin(a)) for a in [random.uniform(0, 2*math.pi) for _ in range(B*R)]]
    offsets = [random.uniform(0, d) for _ in range(B*R)]
    
    buckets = [{} for _ in range(B)]
    for idx, p in enumerate(points):
        hashes = [int(((p[0]*v[0] + p[1]*v[1]) + o) / d) for v, o in zip(vecs, offsets)]
        for b in range(B):
            band_sig = hash(tuple(hashes[b*R : (b+1)*R]))
            if band_sig not in buckets[b]: 
                buckets[b][band_sig] = []
            buckets[b][band_sig].append(idx)
            
    checked = set()
    for b in range(B):
        for sig in buckets[b]:
            candidates = buckets[b][sig]
            for i in range(len(candidates)):
                for j in range(i + 1, len(candidates)):
                    pair = tuple(sorted((candidates[i], candidates[j])))
                    if pair not in checked:
                        checked.add(pair)
                        if compute_distance(points[pair[0]], points[pair[1]]) < d:
                            dsf.union(pair[0], pair[1])
    return dsf, time.time() - start

# ==========================================
# Main Function
# ==========================================
test_image_path = "image.png" 
distance_threshold = 0.05
    
points, img_w, img_h = readImage(test_image_path)
print(f"Extracted {len(points)} sample points from {img_w}x{img_h} image called {test_image_path}.")
            
n_points = len(points)

# 1. Brute Force
distance_computations = 0
dsf_bf, time_bf = run_brute_force(points, distance_threshold)
save_clustered_image(img_w, img_h, points, dsf_bf, "output_brute.png")
comps_bf = distance_computations
        
# 2. Grid Technique
distance_computations = 0
dsf_grid, time_grid = run_grid_technique(points, distance_threshold)
save_clustered_image(img_w, img_h, points, dsf_grid, "output_grid.png")
comps_grid = distance_computations
        
# 3. LSH 
distance_computations = 0
dsf_lsh, time_lsh = run_lsh_technique(points, distance_threshold, B=25, R=2)
save_clustered_image(img_w, img_h, points, dsf_lsh, "output_lsh.png")
comps_lsh = distance_computations
        
# Print comparisons
print("\n==========================================")
print("          PERFORMANCE COMPARISON          ")
print("==========================================")
print(f"{'Method':<15} | {'Time (s)':<10} | {'Dist Computations':<20}")
print("-" * 50)
print(f"{'Brute Force':<15} | {time_bf:<10.4f} | {comps_bf:<20}")
print(f"{'Grid':<15} | {time_grid:<10.4f} | {comps_grid:<20}")
print(f"{'LSH':<15} | {time_lsh:<10.4f} | {comps_lsh:<20}")