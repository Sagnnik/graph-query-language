# Graph LLM Engine - CPG Dataset Generator

A Python pipeline for generating Code Property Graph (CPG) datasets from GitHub repositories, designed for training Graph Neural Networks (GNNs) using PyTorch Geometric.

## Overview

This pipeline:

1. **Discovers** high-quality Python repositories via GitHub API
2. **Generates** Code Property Graphs using Joern static analysis
3. **Converts** CPGs to PyTorch Geometric format for GNN training
4. **Cleans up** cloned repositories to minimize disk usage

## Prerequisites

### Joern Installation

Joern must be installed for CPG generation:

```bash
# Download and install Joern
wget https://github.com/joernio/joern/releases/latest/download/joern-install.sh
chmod +x joern-install.sh
./joern-install.sh --interactive
```

**Note:** Joern requires Java. If not installed:

```bash
sudo apt install default-jdk  # Ubuntu/Debian
```

### Python Dependencies

Install with uv (recommended):

```bash
uv sync
```

Or with pip:

```bash
pip install gitpython pygithub pyyaml tqdm torch torch-geometric requests
```

## Configuration

Edit `config.yml` to customize the pipeline:

```yaml
github:
  api_token: null # Optional: GitHub token for higher rate limits
  search_query: "language:python stars:>100"
  max_repos: 1000

joern:
  install_path: "/home/sagnnik/bin/joern/joern-cli"
  timeout_seconds: 300

output:
  cpg_json_dir: "./dataset/cpg_json"
  pyg_dataset_dir: "./dataset/pyg_dataset"
  repos_metadata_dir: "./dataset/repos_metadata"
  temp_clone_dir: "/tmp/cpg_repos"

processing:
  parallel_workers: 4
  cleanup_repos: true
  skip_on_error: true
```

## Usage

### Run Full Pipeline

```bash
python run_pipeline.py --config config.yml
```

### Run Individual Stages

```bash
# Stage 1: Scrape GitHub for repositories
python run_pipeline.py --stage scrape --max-repos 100

# Stage 2: Generate CPGs with Joern
python run_pipeline.py --stage generate

# Stage 3: Convert CPGs to PyG format
python run_pipeline.py --stage convert

# Verify the dataset
python run_pipeline.py --stage verify
```

### Run Modules Directly

```bash
# Scrape repositories
python github_scraper.py

# Generate CPGs
python cpg_generator.py

# Convert to PyG
python cpg_to_pyg.py

# Test dataset loading
python pyg_dataset.py
```

## Output Structure

```
dataset/
├── repos_metadata/
│   └── repos_metadata.json    # Repository information from GitHub
├── cpg_json/
│   └── <repo_name>_cpg.json   # Joern CPG exports
└── pyg_dataset/
    └── <repo_name>_cpg.pt     # PyTorch Geometric Data objects
```

## Using the Dataset for Training

```python
from pyg_dataset import CPGDataset
from torch_geometric.loader import DataLoader

# Load dataset
dataset = CPGDataset(root="./dataset/pyg_dataset")

# Split into train/val/test
train_ds, val_ds, test_ds = dataset.split(train_ratio=0.8, val_ratio=0.1)

# Create DataLoader
train_loader = DataLoader(train_ds, batch_size=32, shuffle=True)

# Training loop
for batch in train_loader:
    # batch.x: Node features [total_nodes, node_feature_dim]
    # batch.edge_index: Edge connectivity [2, total_edges]
    # batch.edge_attr: Edge features [total_edges, edge_feature_dim]
    # batch.batch: Graph membership for each node

    out = model(batch.x, batch.edge_index, batch.edge_attr, batch.batch)
```

## Node and Edge Features

### Node Features (dimension: 25)

- **Node Type** (one-hot, 23 dims): METHOD, CALL, IDENTIFIER, LITERAL, etc.
- **Line Number** (normalized, 1 dim)
- **Column Number** (normalized, 1 dim)

### Edge Features (dimension: 16)

- **Edge Type** (one-hot, 16 dims): AST, CFG, CDG, DDG, CALL, REF, etc.

## Troubleshooting

### Joern Not Found

Ensure Joern is installed and the path is correct in `config.yml`:

```yaml
joern:
  install_path: "/path/to/joern"
```

### GitHub Rate Limiting

For scraping many repositories, add a GitHub personal access token:

```yaml
github:
  api_token: "your_github_token"
```

### Memory Issues

For large datasets, use the lazy-loading `CPGDataset` instead of `CPGInMemoryDataset`:

```python
from pyg_dataset import CPGDataset  # Lazy loading
# vs
from pyg_dataset import CPGInMemoryDataset  # Loads all into RAM
```

## License

MIT
