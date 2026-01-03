"""
CPG to PyTorch Geometric Converter

This module converts Code Property Graphs (CPGs) from JSON format to 
PyTorch Geometric Data objects suitable for GNN training.
"""

import json
import logging
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import torch
from torch_geometric.data import Data
from tqdm import tqdm

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


# Common CPG node types
NODE_TYPES = [
    "METHOD", "METHOD_RETURN", "METHOD_PARAMETER_IN", "METHOD_PARAMETER_OUT",
    "BLOCK", "LOCAL", "IDENTIFIER", "LITERAL", "CALL", "RETURN",
    "CONTROL_STRUCTURE", "JUMP_TARGET", "FIELD_IDENTIFIER", "TYPE_REF",
    "UNKNOWN", "FILE", "NAMESPACE_BLOCK", "TYPE_DECL", "MEMBER",
    "MODIFIER", "ANNOTATION", "META_DATA", "COMMENT"
]

# Common CPG edge types
EDGE_TYPES = [
    "AST", "CFG", "CDG", "DDG", "REACHING_DEF", "CALL", "REF",
    "EVAL_TYPE", "INHERITS_FROM", "ALIAS_OF", "BINDS_TO", "CONTAINS",
    "ARGUMENT", "SOURCE_FILE", "CONDITION", "PARAMETER_LINK"
]


@dataclass
class NodeFeatureConfig:
    """Configuration for node feature extraction."""
    use_node_type: bool = True
    use_line_number: bool = True
    use_column_number: bool = True
    use_code_embedding: bool = False  # Requires additional code embeddings
    max_line_number: int = 10000
    max_column_number: int = 1000


@dataclass
class EdgeFeatureConfig:
    """Configuration for edge feature extraction."""
    use_edge_type: bool = True


class CPGToPyGConverter:
    """Converts CPG JSON files to PyTorch Geometric Data objects."""
    
    def __init__(
        self,
        input_dir: str = "./dataset/cpg_json",
        output_dir: str = "./dataset/pyg_dataset",
        node_config: Optional[NodeFeatureConfig] = None,
        edge_config: Optional[EdgeFeatureConfig] = None
    ):
        """
        Initialize the converter.
        
        Args:
            input_dir: Directory containing CPG JSON files
            output_dir: Directory to save PyG .pt files
            node_config: Configuration for node feature extraction
            edge_config: Configuration for edge feature extraction
        """
        self.input_dir = Path(input_dir)
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        self.node_config = node_config or NodeFeatureConfig()
        self.edge_config = edge_config or EdgeFeatureConfig()
        
        # Create type mappings
        self.node_type_to_idx = {t: i for i, t in enumerate(NODE_TYPES)}
        self.edge_type_to_idx = {t: i for i, t in enumerate(EDGE_TYPES)}
        
        self.num_node_types = len(NODE_TYPES)
        self.num_edge_types = len(EDGE_TYPES)
        
        logger.info(f"Initialized converter with {self.num_node_types} node types and {self.num_edge_types} edge types")
    
    def _parse_cpg_json(self, json_path: Path) -> tuple[list, list]:
        """
        Parse a CPG JSON file and extract nodes and edges.
        
        Returns:
            Tuple of (nodes_list, edges_list)
        """
        with open(json_path) as f:
            data = json.load(f)
        
        nodes = []
        edges = []
        
        # Handle different JSON formats
        if isinstance(data, dict):
            # Standard format with vertices and edges
            nodes = data.get("vertices", data.get("nodes", []))
            edges = data.get("edges", [])
        elif isinstance(data, list):
            # GraphSON format - mixed list of vertices and edges
            for item in data:
                if item.get("type") == "vertex" or "label" in item and "inE" not in item:
                    nodes.append(item)
                elif item.get("type") == "edge" or "inV" in item:
                    edges.append(item)
        
        return nodes, edges
    
    def _extract_node_features(self, node: dict) -> torch.Tensor:
        """Extract feature vector for a single node."""
        features = []
        
        # Get node properties (handle different formats)
        props = node.get("properties", node)
        label = node.get("label", props.get("label", "UNKNOWN"))
        
        # Node type one-hot encoding
        if self.node_config.use_node_type:
            node_type_idx = self.node_type_to_idx.get(label.upper(), self.node_type_to_idx["UNKNOWN"])
            type_onehot = torch.zeros(self.num_node_types)
            type_onehot[node_type_idx] = 1.0
            features.append(type_onehot)
        
        # Line number (normalized)
        if self.node_config.use_line_number:
            line_num = props.get("lineNumber", props.get("LINE_NUMBER", [0]))
            if isinstance(line_num, list):
                line_num = line_num[0] if line_num else 0
            line_num = min(line_num, self.node_config.max_line_number) / self.node_config.max_line_number
            features.append(torch.tensor([line_num]))
        
        # Column number (normalized)
        if self.node_config.use_column_number:
            col_num = props.get("columnNumber", props.get("COLUMN_NUMBER", [0]))
            if isinstance(col_num, list):
                col_num = col_num[0] if col_num else 0
            col_num = min(col_num, self.node_config.max_column_number) / self.node_config.max_column_number
            features.append(torch.tensor([col_num]))
        
        return torch.cat(features)
    
    def _extract_edge_features(self, edge: dict) -> torch.Tensor:
        """Extract feature vector for a single edge."""
        features = []
        
        # Edge type one-hot encoding
        if self.edge_config.use_edge_type:
            edge_label = edge.get("label", edge.get("type", "UNKNOWN"))
            edge_type_idx = self.edge_type_to_idx.get(edge_label.upper(), len(EDGE_TYPES) - 1)
            if edge_type_idx >= self.num_edge_types:
                edge_type_idx = self.num_edge_types - 1
            type_onehot = torch.zeros(self.num_edge_types)
            type_onehot[edge_type_idx] = 1.0
            features.append(type_onehot)
        
        if not features:
            return torch.ones(1)
        
        return torch.cat(features)
    
    def convert_cpg(self, json_path: Path) -> Optional[Data]:
        """
        Convert a single CPG JSON file to a PyG Data object.
        
        Args:
            json_path: Path to the CPG JSON file
            
        Returns:
            PyG Data object, or None if conversion fails
        """
        try:
            nodes, edges = self._parse_cpg_json(json_path)
            
            if not nodes:
                logger.warning(f"No nodes found in {json_path}")
                return None
            
            # Create node ID to index mapping
            node_id_to_idx = {}
            for idx, node in enumerate(nodes):
                node_id = node.get("id", node.get("_id", idx))
                node_id_to_idx[node_id] = idx
            
            # Extract node features
            node_features = []
            for node in nodes:
                feat = self._extract_node_features(node)
                node_features.append(feat)
            
            x = torch.stack(node_features) if node_features else torch.empty(0, self.num_node_types + 2)
            
            # Extract edge index and features
            edge_index_list = []
            edge_features = []
            
            for edge in edges:
                # Handle different edge formats
                src_id = edge.get("outV", edge.get("source", edge.get("from")))
                dst_id = edge.get("inV", edge.get("target", edge.get("to")))
                
                if src_id in node_id_to_idx and dst_id in node_id_to_idx:
                    src_idx = node_id_to_idx[src_id]
                    dst_idx = node_id_to_idx[dst_id]
                    edge_index_list.append([src_idx, dst_idx])
                    edge_features.append(self._extract_edge_features(edge))
            
            if edge_index_list:
                edge_index = torch.tensor(edge_index_list, dtype=torch.long).t().contiguous()
                edge_attr = torch.stack(edge_features)
            else:
                edge_index = torch.empty((2, 0), dtype=torch.long)
                edge_attr = torch.empty((0, self.num_edge_types))
            
            # Create PyG Data object
            data = Data(
                x=x,
                edge_index=edge_index,
                edge_attr=edge_attr,
                num_nodes=len(nodes)
            )
            
            # Validate
            data.validate(raise_on_error=True)
            
            return data
            
        except Exception as e:
            logger.error(f"Error converting {json_path}: {e}")
            return None
    
    def convert_all(self, skip_existing: bool = True) -> dict:
        """
        Convert all CPG JSON files to PyG format.
        
        Args:
            skip_existing: Skip files that have already been converted
            
        Returns:
            Dictionary with conversion statistics
        """
        json_files = list(self.input_dir.glob("*_cpg.json"))
        
        if not json_files:
            logger.warning(f"No CPG JSON files found in {self.input_dir}")
            return {"total": 0, "success": 0, "failed": 0}
        
        stats = {"total": len(json_files), "success": 0, "failed": 0, "skipped": 0}
        
        for json_path in tqdm(json_files, desc="Converting CPGs to PyG"):
            output_path = self.output_dir / f"{json_path.stem}.pt"
            
            if skip_existing and output_path.exists():
                stats["skipped"] += 1
                continue
            
            data = self.convert_cpg(json_path)
            
            if data is not None:
                torch.save(data, output_path)
                stats["success"] += 1
                logger.info(f"✓ {json_path.stem}: {data.num_nodes} nodes, {data.num_edges} edges")
            else:
                stats["failed"] += 1
        
        return stats
    
    def get_feature_dims(self) -> tuple[int, int]:
        """Get the dimensions of node and edge features."""
        node_dim = 0
        if self.node_config.use_node_type:
            node_dim += self.num_node_types
        if self.node_config.use_line_number:
            node_dim += 1
        if self.node_config.use_column_number:
            node_dim += 1
        
        edge_dim = 0
        if self.edge_config.use_edge_type:
            edge_dim += self.num_edge_types
        
        return node_dim, edge_dim


def main():
    """Main entry point for CPG to PyG conversion."""
    import yaml
    
    # Load config
    config_path = Path("config.yml")
    if config_path.exists():
        with open(config_path) as f:
            config = yaml.safe_load(f)
    else:
        config = {}
    
    output_config = config.get("output", {})
    
    converter = CPGToPyGConverter(
        input_dir=output_config.get("cpg_json_dir", "./dataset/cpg_json"),
        output_dir=output_config.get("pyg_dataset_dir", "./dataset/pyg_dataset")
    )
    
    print(f"Node feature dimension: {converter.get_feature_dims()[0]}")
    print(f"Edge feature dimension: {converter.get_feature_dims()[1]}")
    print()
    
    stats = converter.convert_all()
    
    print(f"\n{'='*60}")
    print(f"CPG to PyG Conversion - Summary")
    print(f"{'='*60}")
    print(f"Total files: {stats['total']}")
    print(f"Converted: {stats['success']}")
    print(f"Skipped (existing): {stats['skipped']}")
    print(f"Failed: {stats['failed']}")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
