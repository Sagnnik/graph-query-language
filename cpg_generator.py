"""
CPG Generator using Joern

This module provides functionality to generate Code Property Graphs (CPGs) from
Python repositories using the Joern static analysis tool.
"""

import json
import logging
import os
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from git import Repo
from tqdm import tqdm

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@dataclass
class CPGResult:
    """Result of CPG generation for a repository."""
    repo_name: str
    success: bool
    cpg_path: Optional[str] = None
    error_message: Optional[str] = None
    processing_time_seconds: float = 0.0
    node_count: int = 0
    edge_count: int = 0


class CPGGenerator:
    """Generates Code Property Graphs from Python repositories using Joern."""
    
    def __init__(
        self,
        joern_path: str = "/home/sagnnik/bin/joern/joern-cli",
        output_dir: str = "./dataset/cpg_json",
        temp_dir: str = "/tmp/cpg_repos",
        timeout_seconds: int = 300,
        cleanup_repos: bool = True
    ):
        """
        Initialize the CPG generator.
        
        Args:
            joern_path: Path to Joern installation directory
            output_dir: Directory to save generated CPG JSON files
            temp_dir: Temporary directory for cloning repositories
            timeout_seconds: Timeout for Joern processing
            cleanup_repos: Whether to delete cloned repos after processing
        """
        self.joern_path = Path(joern_path)
        self.output_dir = Path(output_dir)
        self.temp_dir = Path(temp_dir)
        self.timeout_seconds = timeout_seconds
        self.cleanup_repos = cleanup_repos
        
        # Create directories
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.temp_dir.mkdir(parents=True, exist_ok=True)
        
        # Verify Joern installation
        self._verify_joern()
    
    def _verify_joern(self):
        """Verify that Joern is installed and accessible."""
        joern_parse = self.joern_path / "joern-parse"
        joern_export = self.joern_path / "joern-export"
        
        if not joern_parse.exists():
            raise FileNotFoundError(f"joern-parse not found at {joern_parse}")
        if not joern_export.exists():
            raise FileNotFoundError(f"joern-export not found at {joern_export}")
        
        logger.info(f"Joern installation verified at {self.joern_path}")
    
    def _clone_repository(self, clone_url: str, repo_name: str) -> Path:
        """Clone a repository to a temporary directory."""
        repo_dir = self.temp_dir / repo_name
        
        if repo_dir.exists():
            shutil.rmtree(repo_dir)
        
        logger.info(f"Cloning {clone_url} to {repo_dir}")
        Repo.clone_from(clone_url, repo_dir, depth=1)  # Shallow clone
        
        return repo_dir
    
    def _validate_python_project(self, repo_dir: Path) -> bool:
        """Check if the directory contains Python files."""
        py_files = list(repo_dir.rglob("*.py"))
        if not py_files:
            logger.warning(f"No Python files found in {repo_dir}")
            return False
        logger.info(f"Found {len(py_files)} Python files")
        return True
    
    def _run_joern_parse(self, repo_dir: Path, cpg_bin_path: Path) -> bool:
        """Run joern-parse to generate CPG binary."""
        joern_parse = self.joern_path / "joern-parse"
        
        cmd = [
            str(joern_parse),
            str(repo_dir),
            "--output", str(cpg_bin_path)
        ]
        
        logger.info(f"Running: {' '.join(cmd)}")
        
        try:
            result = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=self.timeout_seconds,
                cwd=str(self.joern_path)
            )
            
            if result.returncode != 0:
                logger.error(f"joern-parse failed: {result.stderr}")
                return False
            
            return cpg_bin_path.exists()
            
        except subprocess.TimeoutExpired:
            logger.error(f"joern-parse timed out after {self.timeout_seconds}s")
            return False
        except Exception as e:
            logger.error(f"joern-parse error: {e}")
            return False
    
    def _run_joern_export(self, cpg_bin_path: Path, output_path: Path) -> bool:
        """Run joern-export to convert CPG to JSON format."""
        joern_export = self.joern_path / "joern-export"
        
        # Create output directory for export
        export_dir = output_path.parent / f"{output_path.stem}_export"
        export_dir.mkdir(parents=True, exist_ok=True)
        
        cmd = [
            str(joern_export),
            str(cpg_bin_path),
            "--repr", "all",
            "--format", "graphson",
            "--out", str(export_dir)
        ]
        
        logger.info(f"Running: {' '.join(cmd)}")
        
        try:
            result = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=self.timeout_seconds,
                cwd=str(self.joern_path)
            )
            
            if result.returncode != 0:
                logger.error(f"joern-export failed: {result.stderr}")
                return False
            
            # Find exported files and combine into single JSON
            exported_files = list(export_dir.glob("*.json"))
            if not exported_files:
                # Try graphson format
                exported_files = list(export_dir.glob("*"))
            
            if exported_files:
                # Move/rename the main export file
                main_export = exported_files[0]
                shutil.move(str(main_export), str(output_path))
                shutil.rmtree(export_dir, ignore_errors=True)
                return True
            
            return False
            
        except subprocess.TimeoutExpired:
            logger.error(f"joern-export timed out after {self.timeout_seconds}s")
            return False
        except Exception as e:
            logger.error(f"joern-export error: {e}")
            return False
    
    def _count_graph_elements(self, json_path: Path) -> tuple[int, int]:
        """Count nodes and edges in a CPG JSON file."""
        try:
            with open(json_path) as f:
                data = json.load(f)
            
            if isinstance(data, dict):
                nodes = len(data.get("vertices", data.get("nodes", [])))
                edges = len(data.get("edges", []))
            elif isinstance(data, list):
                # GraphSON format might be a list
                nodes = sum(1 for item in data if item.get("type") == "vertex")
                edges = sum(1 for item in data if item.get("type") == "edge")
            else:
                nodes, edges = 0, 0
            
            return nodes, edges
        except Exception as e:
            logger.warning(f"Could not count graph elements: {e}")
            return 0, 0
    
    def generate_cpg(self, clone_url: str, repo_name: str) -> CPGResult:
        """
        Generate a CPG for a single repository.
        
        Args:
            clone_url: Git clone URL for the repository
            repo_name: Name for the repository (used for output filename)
            
        Returns:
            CPGResult with generation status and details
        """
        import time
        start_time = time.time()
        
        repo_dir = None
        cpg_bin_path = None
        
        try:
            # Clone repository
            repo_dir = self._clone_repository(clone_url, repo_name)
            
            # Validate Python project
            if not self._validate_python_project(repo_dir):
                return CPGResult(
                    repo_name=repo_name,
                    success=False,
                    error_message="No Python files found"
                )
            
            # Generate CPG binary
            cpg_bin_path = self.temp_dir / f"{repo_name}.bin"
            if not self._run_joern_parse(repo_dir, cpg_bin_path):
                return CPGResult(
                    repo_name=repo_name,
                    success=False,
                    error_message="joern-parse failed"
                )
            
            # Export to JSON
            output_path = self.output_dir / f"{repo_name}_cpg.json"
            if not self._run_joern_export(cpg_bin_path, output_path):
                return CPGResult(
                    repo_name=repo_name,
                    success=False,
                    error_message="joern-export failed"
                )
            
            # Count graph elements
            node_count, edge_count = self._count_graph_elements(output_path)
            
            processing_time = time.time() - start_time
            
            return CPGResult(
                repo_name=repo_name,
                success=True,
                cpg_path=str(output_path),
                processing_time_seconds=processing_time,
                node_count=node_count,
                edge_count=edge_count
            )
            
        except Exception as e:
            logger.error(f"Error generating CPG for {repo_name}: {e}")
            return CPGResult(
                repo_name=repo_name,
                success=False,
                error_message=str(e)
            )
        
        finally:
            # Cleanup
            if self.cleanup_repos:
                if repo_dir and repo_dir.exists():
                    shutil.rmtree(repo_dir, ignore_errors=True)
                if cpg_bin_path and cpg_bin_path.exists():
                    cpg_bin_path.unlink()
    
    def generate_cpgs_batch(
        self,
        repos: list[dict],
        skip_existing: bool = True
    ) -> list[CPGResult]:
        """
        Generate CPGs for a batch of repositories.
        
        Args:
            repos: List of repo dicts with 'clone_url' and 'name' keys
            skip_existing: Skip repos that already have CPG files
            
        Returns:
            List of CPGResult objects
        """
        results = []
        
        for repo in tqdm(repos, desc="Generating CPGs"):
            repo_name = repo["name"]
            clone_url = repo["clone_url"]
            
            # Check if already processed
            output_path = self.output_dir / f"{repo_name}_cpg.json"
            if skip_existing and output_path.exists():
                logger.info(f"Skipping {repo_name} (already processed)")
                continue
            
            result = self.generate_cpg(clone_url, repo_name)
            results.append(result)
            
            if result.success:
                logger.info(f"✓ {repo_name}: {result.node_count} nodes, {result.edge_count} edges")
            else:
                logger.warning(f"✗ {repo_name}: {result.error_message}")
        
        return results


def main():
    """Main entry point for CPG generation."""
    import yaml
    
    # Load config
    config_path = Path("config.yml")
    if config_path.exists():
        with open(config_path) as f:
            config = yaml.safe_load(f)
    else:
        config = {}
    
    joern_config = config.get("joern", {})
    output_config = config.get("output", {})
    processing_config = config.get("processing", {})
    
    generator = CPGGenerator(
        joern_path=joern_config.get("install_path", "/home/sagnnik/bin/joern/joern-cli"),
        output_dir=output_config.get("cpg_json_dir", "./dataset/cpg_json"),
        temp_dir=output_config.get("temp_clone_dir", "/tmp/cpg_repos"),
        timeout_seconds=joern_config.get("timeout_seconds", 300),
        cleanup_repos=processing_config.get("cleanup_repos", True)
    )
    
    # Load repository metadata
    metadata_path = Path(output_config.get("repos_metadata_dir", "./dataset/repos_metadata")) / "repos_metadata.json"
    
    if not metadata_path.exists():
        print("No repository metadata found. Run github_scraper.py first.")
        return
    
    with open(metadata_path) as f:
        data = json.load(f)
    
    repos = [{"name": r["name"], "clone_url": r["clone_url"]} for r in data["repositories"]]
    
    print(f"Generating CPGs for {len(repos)} repositories...")
    results = generator.generate_cpgs_batch(repos)
    
    # Print summary
    successful = sum(1 for r in results if r.success)
    failed = len(results) - successful
    
    print(f"\n{'='*60}")
    print(f"CPG Generation - Summary")
    print(f"{'='*60}")
    print(f"Total processed: {len(results)}")
    print(f"Successful: {successful}")
    print(f"Failed: {failed}")
    if results:
        total_nodes = sum(r.node_count for r in results if r.success)
        total_edges = sum(r.edge_count for r in results if r.success)
        print(f"Total nodes: {total_nodes:,}")
        print(f"Total edges: {total_edges:,}")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
