"""
PyTorch Geometric Dataset for Code Property Graphs

This module provides a custom PyG Dataset class for loading and using
CPG data in GNN training.
"""

import json
import logging
from pathlib import Path
from typing import Callable, Optional

import torch
from torch_geometric.data import Data, Dataset
from tqdm import tqdm

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class CPGDataset(Dataset):
    """
    PyTorch Geometric Dataset for Code Property Graphs.
    
    This dataset loads pre-converted .pt files containing PyG Data objects
    for efficient training of Graph Neural Networks.
    """
    
    def __init__(
        self,
        root: str = "./dataset/pyg_dataset",
        transform: Optional[Callable] = None,
        pre_transform: Optional[Callable] = None,
        pre_filter: Optional[Callable] = None
    ):
        """
        Initialize the CPG dataset.
        
        Args:
            root: Root directory where the dataset is stored
            transform: Dynamic transform applied during data access
            pre_transform: Transform applied during preprocessing
            pre_filter: Filter applied during preprocessing
        """
        self.root_path = Path(root)
        self._pt_files: list[Path] = []
        self._metadata: dict = {}
        
        super().__init__(root, transform, pre_transform, pre_filter)
        
        # Scan for .pt files
        self._scan_files()
    
    def _scan_files(self):
        """Scan the root directory for .pt files."""
        self._pt_files = sorted(self.root_path.glob("*.pt"))
        logger.info(f"Found {len(self._pt_files)} CPG graphs in {self.root_path}")
    
    @property
    def raw_file_names(self) -> list[str]:
        """Return list of raw file names (not used, data is pre-processed)."""
        return []
    
    @property
    def processed_file_names(self) -> list[str]:
        """Return list of processed file names."""
        return [f.name for f in self._pt_files]
    
    def download(self):
        """Download raw data (not implemented - use pipeline to generate data)."""
        pass
    
    def process(self):
        """Process raw data (not implemented - data is pre-processed)."""
        pass
    
    def len(self) -> int:
        """Return the number of graphs in the dataset."""
        return len(self._pt_files)
    
    def get(self, idx: int) -> Data:
        """
        Get a single graph by index.
        
        Args:
            idx: Index of the graph to retrieve
            
        Returns:
            PyG Data object
        """
        pt_path = self._pt_files[idx]
        data = torch.load(pt_path, weights_only=False)
        return data
    
    def get_repo_name(self, idx: int) -> str:
        """Get the repository name for a graph by index."""
        pt_path = self._pt_files[idx]
        # Remove _cpg.pt suffix
        return pt_path.stem.replace("_cpg", "")
    
    def get_stats(self) -> dict:
        """
        Compute statistics over the entire dataset.
        
        Returns:
            Dictionary with dataset statistics
        """
        total_nodes = 0
        total_edges = 0
        node_counts = []
        edge_counts = []
        
        for idx in tqdm(range(len(self)), desc="Computing stats"):
            data = self.get(idx)
            total_nodes += data.num_nodes
            total_edges += data.num_edges
            node_counts.append(data.num_nodes)
            edge_counts.append(data.num_edges)
        
        return {
            "num_graphs": len(self),
            "total_nodes": total_nodes,
            "total_edges": total_edges,
            "avg_nodes": total_nodes / len(self) if self else 0,
            "avg_edges": total_edges / len(self) if self else 0,
            "min_nodes": min(node_counts) if node_counts else 0,
            "max_nodes": max(node_counts) if node_counts else 0,
            "min_edges": min(edge_counts) if edge_counts else 0,
            "max_edges": max(edge_counts) if edge_counts else 0,
        }
    
    def split(
        self,
        train_ratio: float = 0.8,
        val_ratio: float = 0.1,
        seed: int = 42
    ) -> tuple["CPGDataset", "CPGDataset", "CPGDataset"]:
        """
        Split the dataset into train/val/test sets.
        
        Note: This returns subset references, not copies.
        
        Args:
            train_ratio: Fraction of data for training
            val_ratio: Fraction of data for validation
            seed: Random seed for reproducibility
            
        Returns:
            Tuple of (train_dataset, val_dataset, test_dataset)
        """
        import random
        random.seed(seed)
        
        indices = list(range(len(self)))
        random.shuffle(indices)
        
        n_train = int(len(indices) * train_ratio)
        n_val = int(len(indices) * val_ratio)
        
        train_indices = indices[:n_train]
        val_indices = indices[n_train:n_train + n_val]
        test_indices = indices[n_train + n_val:]
        
        # Create subset datasets
        train_dataset = CPGSubset(self, train_indices)
        val_dataset = CPGSubset(self, val_indices)
        test_dataset = CPGSubset(self, test_indices)
        
        return train_dataset, val_dataset, test_dataset


class CPGSubset(Dataset):
    """A subset of a CPGDataset."""
    
    def __init__(self, dataset: CPGDataset, indices: list[int]):
        """
        Initialize a subset.
        
        Args:
            dataset: The parent CPGDataset
            indices: List of indices to include in this subset
        """
        self.dataset = dataset
        self.indices = indices
        super().__init__(dataset.root)
    
    @property
    def raw_file_names(self):
        return []
    
    @property
    def processed_file_names(self):
        return []
    
    def download(self):
        pass
    
    def process(self):
        pass
    
    def len(self) -> int:
        return len(self.indices)
    
    def get(self, idx: int) -> Data:
        return self.dataset.get(self.indices[idx])


class CPGInMemoryDataset(Dataset):
    """
    In-memory version of CPGDataset for smaller datasets.
    
    Loads all graphs into RAM for faster access during training.
    """
    
    def __init__(
        self,
        root: str = "./dataset/pyg_dataset",
        transform: Optional[Callable] = None
    ):
        """
        Initialize the in-memory dataset.
        
        Args:
            root: Root directory where the dataset is stored
            transform: Dynamic transform applied during data access
        """
        self.root_path = Path(root)
        self._data_list: list[Data] = []
        self._transform = transform
        
        super().__init__(root, transform)
        
        # Load all data into memory
        self._load_all()
    
    def _load_all(self):
        """Load all .pt files into memory."""
        pt_files = sorted(self.root_path.glob("*.pt"))
        logger.info(f"Loading {len(pt_files)} graphs into memory...")
        
        for pt_path in tqdm(pt_files, desc="Loading graphs"):
            data = torch.load(pt_path, weights_only=False)
            self._data_list.append(data)
        
        logger.info(f"Loaded {len(self._data_list)} graphs into memory")
    
    @property
    def raw_file_names(self):
        return []
    
    @property
    def processed_file_names(self):
        return []
    
    def download(self):
        pass
    
    def process(self):
        pass
    
    def len(self) -> int:
        return len(self._data_list)
    
    def get(self, idx: int) -> Data:
        data = self._data_list[idx]
        if self._transform is not None:
            data = self._transform(data)
        return data


def main():
    """Test the CPG dataset."""
    import yaml
    from torch_geometric.loader import DataLoader
    
    # Load config
    config_path = Path("config.yml")
    if config_path.exists():
        with open(config_path) as f:
            config = yaml.safe_load(f)
    else:
        config = {}
    
    output_config = config.get("output", {})
    
    # Create dataset
    dataset = CPGDataset(
        root=output_config.get("pyg_dataset_dir", "./dataset/pyg_dataset")
    )
    
    if len(dataset) == 0:
        print("No data found. Run the pipeline first:")
        print("  1. python github_scraper.py")
        print("  2. python cpg_generator.py")
        print("  3. python cpg_to_pyg.py")
        return
    
    print(f"\n{'='*60}")
    print(f"CPG Dataset - Summary")
    print(f"{'='*60}")
    print(f"Number of graphs: {len(dataset)}")
    
    # Get a sample
    sample = dataset[0]
    print(f"\nSample graph:")
    print(f"  Nodes: {sample.num_nodes}")
    print(f"  Edges: {sample.num_edges}")
    print(f"  Node features shape: {sample.x.shape}")
    print(f"  Edge features shape: {sample.edge_attr.shape}")
    
    # Test DataLoader
    loader = DataLoader(dataset, batch_size=4, shuffle=True)
    batch = next(iter(loader))
    print(f"\nBatch (batch_size=4):")
    print(f"  Total nodes: {batch.num_nodes}")
    print(f"  Total edges: {batch.num_edges}")
    print(f"  Number of graphs: {batch.num_graphs}")
    
    # Split dataset
    train_ds, val_ds, test_ds = dataset.split()
    print(f"\nDataset splits:")
    print(f"  Train: {len(train_ds)} graphs")
    print(f"  Val: {len(val_ds)} graphs")
    print(f"  Test: {len(test_ds)} graphs")
    
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
