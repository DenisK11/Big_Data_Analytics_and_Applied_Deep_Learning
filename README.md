# Big Data Analytics & Applied Deep Learning Portfolio

A comprehensive progression of data engineering, unsupervised machine learning, and deep learning implementations. This repository tracks the evolution from raw data processing and scalable indexing (MapReduce, LSH) to building custom clustering engines from scratch, culminating in the deployment of Deep Learning models (PyTorch & Keras) for large-scale cybersecurity telemetry (Malware Classification).

## Architectural Highlights & Core Modules

### 1. Scalable Similarity Search & Indexing (`01_pe_similarity_lsh.py`)
A robust engine designed to detect software plagiarism and malware permutations by analyzing Portable Executable (PE) structures.
* **Feature Engineering:** Disassembles binaries using `Capstone`, normalizes opcodes, and generates CRC32-hashed N-grams.
* **Big Data Indexing:** Implements an **Inverted Index** using both a simulated MapReduce framework and MongoDB Aggregation Pipelines to map N-grams to file hashes.
* **Locality-Sensitive Hashing (LSH):** Bypasses $O(N^2)$ brute-force comparisons by engineering a MinHash/LSH signature matrix, clustering similar binaries into bands and buckets to achieve sub-linear search times for Jaccard Similarity evaluations.

### 2. Unsupervised Learning Engines (`02_clustering_engines_scratch.py` & `03_clustering_optimizations.py`)
Implementation and optimization of core clustering algorithms applied to spatial image data.
* **Built From Scratch:** Manual, class-based implementations of **K-Means** (centroid tracking) and **DBSCAN** (density-based spatial expansion), proving a deep mathematical understanding of the algorithms outside of standard `scikit-learn` wrappers.
* **Algorithmic Optimization:** Optimized standard Single-Linkage clustering utilizing a **Disjoint-Set Forest (DSF)**. Benchmarked Brute-Force $O(N^2)$ approaches against spatially-aware **Grid Techniques** and Euclidean **LSH Random Projections**, drastically reducing the required distance computations.

### 3. Graph Theory & Network Centrality (`04_pagerank_network_analytics.py`)
Structural analysis of directed graphs simulating web topologies using `NetworkX`.
* **Centrality Algorithms:** Engineered mathematical models for Basic PageRank and **Taxation PageRank** (damping factors).
* **Edge-Case Resolution:** Successfully handled topological anomalies, including Dead-Ends (convergence to 0) and Spider Traps (PR absorption), validating the mathematics across simulated 25-node complex networks.

### 4. Deep Learning for Malware Classification (`05_malware_classifier_pytorch.py` & `06_dl_framework_comparison.py`)
Applied Deep Learning targeting the large-scale **EMBER** dataset to classify benign vs. malicious software telemetry.
* **PyTorch Pipeline:** Built a custom Multi-Layer Perceptron (MLP) using `nn.Sequential` and `nn.BCEWithLogitsLoss`. Handled manual batching via `DataLoader`, gradient descent tracking, and GPU-accelerated tensor operations.
* **Framework Benchmarking:** Engineered an architectural comparison between **PyTorch** and **Keras/TensorFlow**. Standardized the data pipeline (handling missing labels, scaling with `StandardScaler`), normalized hyper-parameters (Adam optimizer, learning rates, dropouts), and mapped learning curves (Loss/Accuracy) to evaluate framework efficiency.

## Technology Stack
* **Languages & Frameworks:** Python, PyTorch, Keras/TensorFlow, scikit-learn.
* **Data & Big Data Tooling:** MongoDB (Aggregation Pipelines/MapReduce), Pandas, NumPy.
* **Analysis & Reversing:** Capstone (Disassembly), PEfile, NetworkX (Graph Analytics).

## Execution
Scripts are designed to be run standalone. For deep learning modules (`05` and `06`), ensure you have a CUDA-capable GPU configured and paths mapped to the `.parquet` datasets.
