import networkx as nx
import numpy as np
import matplotlib.pyplot as plt
import math

# ==========================================
# 1. PageRank Algorithms
# ==========================================

# Visualizes the structure of the graph G (nodes and directed edges)
def draw_graph_topology(G, title, filename=None):
    # Generate the layout (position of nodes)
    pos = nx.kamada_kawai_layout(G) 
    
    plt.figure(figsize=(8, 6))
    
    # Draw the nodes
    nx.draw_networkx_nodes(G, pos, node_color="white", edgecolors="black", node_size=800)
    
    # Draw the labels
    nx.draw_networkx_labels(G, pos, font_size=12, font_family="serif")
    
    # Draw the edges
    # The connectionstyle adds curvature to avoid overlapping straight edges 
    nx.draw_networkx_edges(
        G, pos, 
        connectionstyle="arc3, rad=0.1", 
        arrowstyle='->', 
        arrowsize=20, 
        edge_color="black"
    )
    
    plt.title(title)
    plt.axis('off') # Hide the X and Y axes for a cleaner look
    
    # Save the file if a filename is provided
    if filename:
        plt.savefig(filename, dpi=300, bbox_inches='tight')
        print(f"Graph topology saved as {filename}")
        
    plt.show()

# Builds the transition matrix M from a NetworkX directed graph.
def build_transition_matrix(G):
    nodes = list(G.nodes())
    n = len(nodes)
    M = np.zeros((n, n))
    
    for j, node_j in enumerate(nodes):
        out_edges = list(G.out_edges(node_j))
        k = len(out_edges)
        if k > 0:
            for _, node_i in out_edges:
                i = nodes.index(node_i)
                M[i, j] = 1 / k # mij will be 1/k if an edge exists
    return M

# Implements the basic PageRank algorithm.
def pagerank_basic(G, epsilon=1e-6, max_iter=100):
    nodes = list(G.nodes())
    n = len(nodes)
    M = build_transition_matrix(G)
    
    # Initialize vector v with 1/n
    v = np.full((n,), 1/n)
    history = [v.copy()]
    
    for _ in range(max_iter):
        v_next = np.dot(M, v) # v <- Mv
        history.append(v_next.copy())
        
        # Stop when changes are negligible
        if np.linalg.norm(v_next - v) < epsilon:
            break
        v = v_next
        
    return v, history

# Implements PageRank with taxation to handle dead-ends and spider traps.
def pagerank_taxation(G, beta=0.8, epsilon=1e-6, max_iter=100):
    nodes = list(G.nodes())
    n = len(nodes)
    M = build_transition_matrix(G)
    
    v = np.full((n,), 1/n)
    e = np.ones((n,)) # Vector with all values 1
    history = [v.copy()]
    
    for _ in range(max_iter):
        # Taxation update formula
        v_next = beta * np.dot(M, v) + ((1 - beta) / n) * e
        history.append(v_next.copy())
        
        if np.linalg.norm(v_next - v) < epsilon:
            break
        v = v_next
        
    return v, history

# ==========================================
# 2. Visualization Function
# ==========================================

# Plots the evolution of PageRank values in a single figure grid.
def plot_evolution(history, G, title):
    steps = len(history)
    nodes = [str(node) for node in G.nodes()]
    
    # Calculate grid size
    cols = 5
    rows = math.ceil(steps / cols)
    
    fig, axes = plt.subplots(rows, cols, figsize=(15, 3 * rows))
    fig.suptitle(title, fontsize=16)
    
    # Flatten axes for easy iteration (handle case where rows=1)
    if rows == 1:
        axes = np.array([axes]).flatten() if steps == 1 else axes.flatten()
    else:
        axes = axes.flatten()
        
    for i in range(steps):
        axes[i].bar(nodes, history[i], color='skyblue', edgecolor='black')
        axes[i].set_title(f"Step {i}")
        axes[i].set_ylim(0, 1)
        axes[i].set_ylabel("PR Value")
        
    # Hide any unused subplots in the grid
    for i in range(steps, len(axes)):
        axes[i].axis('off')
        
    plt.tight_layout()
    plt.show()

# ==========================================
# 3. Main Execution & Graph Setup
# ==========================================
    
# Graph 1: Standard
G1 = nx.DiGraph()
G1.add_nodes_from(["A", "B", "C", "D"])

G1.add_edges_from([
    ("B", "A"), ("B", "D"), ("C", "A"), 
    ("A", "B"), ("A", "C"), ("A", "D"), 
    ("D", "B"), ("D", "C")
    ])

# Graph 2: Dead-end
G2 = nx.DiGraph()
G2.add_nodes_from(["A", "B", "C", "D", "E"])

G2.add_edges_from([
    ("A", "B"), ("A", "C"), ("A", "D"), 
    ("B", "A"), ("B", "D"), 
    ("C", "E"), # Node E is a dead-end
    ("D", "B"), ("D", "C")
    ])

# Graph 3: Spider Trap
G3 = nx.DiGraph()
G3.add_nodes_from(["A", "B", "C", "D"])

G3.add_edges_from([
    ("A", "B"), ("A", "C"), ("A", "D"), 
    ("B", "A"), ("B", "D"), 
    ("C", "C"), # Node C is a spider trap
    ("D", "B"), ("D", "C")
    ])

# Basic PageRank on all graphs
print("Running Basic PageRank...")
v1_basic, hist1_basic = pagerank_basic(G1)
draw_graph_topology(G1, "Graph Structure: Figure 1", "figure1_topology.png")
plot_evolution(hist1_basic, G1, "Basic PageRank - Graph 1 (Standard)")
    
v2_basic, hist2_basic = pagerank_basic(G2)
draw_graph_topology(G2, "Graph Structure: Figure 2", "figure2_topology.png")
plot_evolution(hist2_basic, G2, "Basic PageRank - Graph 2 (Dead-end - Converges to 0)")
    
v3_basic, hist3_basic = pagerank_basic(G3)
draw_graph_topology(G3, "Graph Structure: Figure 3", "figure3_topology.png")
plot_evolution(hist3_basic, G3, "Basic PageRank - Graph 3 (Spider Trap - Absorbs PR)")

# Taxation PageRank on all graphs
print("Running Taxation PageRank...")
v1_tax, hist1_tax = pagerank_taxation(G1)
plot_evolution(hist1_tax, G1, "Taxation PageRank - Graph 1 (Standard)")
    
v2_tax, hist2_tax = pagerank_taxation(G2)
plot_evolution(hist2_tax, G2, "Taxation PageRank - Graph 2 (Dead-end Resolved)")
    
v3_tax, hist3_tax = pagerank_taxation(G3)
plot_evolution(hist3_tax, G3, "Taxation PageRank - Graph 3 (Spider Trap Resolved)")

# Complex Graph
print("Generating and evaluating a complex graph (25 nodes)...")
# Generate a random directed graph with 25 nodes and 15% probability for edge creation
G_complex = nx.fast_gnp_random_graph(25, 0.15, directed=True)
    
# Ensure there are no isolated nodes to prevent division by zero in basic logic
G_complex.remove_nodes_from(list(nx.isolates(G_complex)))
    
# Apply Taxation PageRank to the complex graph
v_complex, hist_complex = pagerank_taxation(G_complex)
draw_graph_topology(G_complex, "Graph Structure: Complex Graph Network", "figure_complex_topology.png")
plot_evolution(hist_complex, G_complex, "Taxation PageRank - Complex Graph (25 Nodes)")
    
print("\nFinal PageRank values for Complex Graph:")
for node, rank in zip(G_complex.nodes(), v_complex):
    print(f"Node {node:2}: {rank:.4f}")