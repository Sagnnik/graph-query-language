"""
CPG Dataset Generation Pipeline - Main Entry Point

This script orchestrates the entire pipeline:
1. Scrape GitHub for Python repositories
2. Generate CPGs using Joern
3. Convert CPGs to PyTorch Geometric format
"""

import argparse
import logging
import sys
from pathlib import Path

import yaml

from github_scraper import GitHubScraper
from cpg_generator import CPGGenerator
from cpg_to_pyg import CPGToPyGConverter
from pyg_dataset import CPGDataset

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)


def load_config(config_path: str = "config.yml") -> dict:
    """Load configuration from YAML file."""
    config_file = Path(config_path)
    if config_file.exists():
        with open(config_file) as f:
            return yaml.safe_load(f)
    return {}


def run_scraper(config: dict, max_repos: int = None) -> bool:
    """Stage 1: Scrape GitHub for Python repositories."""
    logger.info("="*60)
    logger.info("Stage 1: GitHub Repository Scraping")
    logger.info("="*60)
    
    github_config = config.get("github", {})
    output_config = config.get("output", {})
    
    scraper = GitHubScraper(
        api_token=github_config.get("api_token"),
        search_query=github_config.get("search_query", "language:python stars:>100"),
        max_repos=max_repos or github_config.get("max_repos", 1000),
        output_dir=output_config.get("repos_metadata_dir", "./dataset/repos_metadata")
    )
    
    repos = scraper.search_repositories()
    
    if not repos:
        logger.error("No repositories found")
        return False
    
    scraper.save_metadata(repos)
    logger.info(f"Collected {len(repos)} repositories")
    return True


def run_cpg_generator(config: dict, skip_existing: bool = True) -> bool:
    """Stage 2: Generate CPGs using Joern."""
    logger.info("="*60)
    logger.info("Stage 2: CPG Generation with Joern")
    logger.info("="*60)
    
    joern_config = config.get("joern", {})
    output_config = config.get("output", {})
    processing_config = config.get("processing", {})
    
    # Check for repository metadata
    metadata_path = Path(output_config.get("repos_metadata_dir", "./dataset/repos_metadata")) / "repos_metadata.json"
    
    if not metadata_path.exists():
        logger.error(f"Repository metadata not found at {metadata_path}")
        logger.error("Run Stage 1 (scraper) first")
        return False
    
    generator = CPGGenerator(
        joern_path=joern_config.get("install_path", "/home/sagnnik/bin/joern/joern-cli"),
        output_dir=output_config.get("cpg_json_dir", "./dataset/cpg_json"),
        temp_dir=output_config.get("temp_clone_dir", "/tmp/cpg_repos"),
        timeout_seconds=joern_config.get("timeout_seconds", 300),
        cleanup_repos=processing_config.get("cleanup_repos", True)
    )
    
    # Load repository metadata
    import json
    with open(metadata_path) as f:
        data = json.load(f)
    
    repos = [{"name": r["name"], "clone_url": r["clone_url"]} for r in data["repositories"]]
    
    logger.info(f"Processing {len(repos)} repositories")
    results = generator.generate_cpgs_batch(repos, skip_existing=skip_existing)
    
    successful = sum(1 for r in results if r.success)
    logger.info(f"Generated {successful}/{len(results)} CPGs successfully")
    
    return successful > 0


def run_pyg_converter(config: dict, skip_existing: bool = True) -> bool:
    """Stage 3: Convert CPGs to PyTorch Geometric format."""
    logger.info("="*60)
    logger.info("Stage 3: CPG to PyTorch Geometric Conversion")
    logger.info("="*60)
    
    output_config = config.get("output", {})
    
    converter = CPGToPyGConverter(
        input_dir=output_config.get("cpg_json_dir", "./dataset/cpg_json"),
        output_dir=output_config.get("pyg_dataset_dir", "./dataset/pyg_dataset")
    )
    
    node_dim, edge_dim = converter.get_feature_dims()
    logger.info(f"Node feature dimension: {node_dim}")
    logger.info(f"Edge feature dimension: {edge_dim}")
    
    stats = converter.convert_all(skip_existing=skip_existing)
    
    logger.info(f"Converted {stats['success']}/{stats['total']} CPGs to PyG format")
    
    return stats['success'] > 0


def verify_dataset(config: dict) -> bool:
    """Verify the generated dataset."""
    logger.info("="*60)
    logger.info("Verification: Dataset Validation")
    logger.info("="*60)
    
    output_config = config.get("output", {})
    
    try:
        dataset = CPGDataset(
            root=output_config.get("pyg_dataset_dir", "./dataset/pyg_dataset")
        )
        
        if len(dataset) == 0:
            logger.error("Dataset is empty")
            return False
        
        # Test loading a sample
        sample = dataset[0]
        logger.info(f"Dataset contains {len(dataset)} graphs")
        logger.info(f"Sample graph: {sample.num_nodes} nodes, {sample.num_edges} edges")
        
        # Test DataLoader
        from torch_geometric.loader import DataLoader
        loader = DataLoader(dataset, batch_size=min(4, len(dataset)), shuffle=True)
        batch = next(iter(loader))
        logger.info(f"DataLoader test passed: batch with {batch.num_graphs} graphs")
        
        return True
        
    except Exception as e:
        logger.error(f"Verification failed: {e}")
        return False


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(
        description="CPG Dataset Generation Pipeline for PyTorch Geometric"
    )
    parser.add_argument(
        "--config", "-c",
        default="config.yml",
        help="Path to configuration file"
    )
    parser.add_argument(
        "--stage", "-s",
        choices=["all", "scrape", "generate", "convert", "verify"],
        default="all",
        help="Pipeline stage to run"
    )
    parser.add_argument(
        "--max-repos", "-n",
        type=int,
        help="Maximum number of repositories to process"
    )
    parser.add_argument(
        "--skip-existing",
        action="store_true",
        default=True,
        help="Skip already processed items"
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Reprocess all items, overwriting existing"
    )
    
    args = parser.parse_args()
    
    # Load configuration
    config = load_config(args.config)
    skip_existing = not args.force
    
    print(f"\n{'='*60}")
    print("CPG Dataset Generation Pipeline")
    print(f"{'='*60}\n")
    
    success = True
    
    if args.stage in ["all", "scrape"]:
        success = run_scraper(config, args.max_repos) and success
    
    if args.stage in ["all", "generate"]:
        success = run_cpg_generator(config, skip_existing) and success
    
    if args.stage in ["all", "convert"]:
        success = run_pyg_converter(config, skip_existing) and success
    
    if args.stage in ["all", "verify"]:
        success = verify_dataset(config) and success
    
    print(f"\n{'='*60}")
    if success:
        print("Pipeline completed successfully!")
    else:
        print("Pipeline completed with errors")
    print(f"{'='*60}\n")
    
    sys.exit(0 if success else 1)


if __name__ == "__main__":
    main()
