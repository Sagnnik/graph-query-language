"""
GitHub Repository Scraper for CPG Dataset Generation

This module provides functionality to discover and filter high-quality Python 
repositories from GitHub using the GitHub API.
"""

import json
import logging
import time
from dataclasses import dataclass, asdict
from datetime import datetime
from pathlib import Path
from typing import Optional

from github import Github, RateLimitExceededException
from github.Repository import Repository
from tqdm import tqdm

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@dataclass
class RepoMetadata:
    """Metadata for a GitHub repository."""
    name: str
    full_name: str
    clone_url: str
    html_url: str
    stars: int
    forks: int
    size_kb: int
    language: str
    topics: list[str]
    created_at: str
    updated_at: str
    description: Optional[str] = None


class GitHubScraper:
    """Scrapes GitHub for Python repositories based on configurable filters."""
    
    def __init__(
        self,
        api_token: Optional[str] = None,
        search_query: str = "language:python stars:>100",
        max_repos: int = 1000,
        output_dir: str = "./dataset/repos_metadata"
    ):
        """
        Initialize the GitHub scraper.
        
        Args:
            api_token: GitHub personal access token for higher rate limits
            search_query: GitHub search query string
            max_repos: Maximum number of repositories to collect
            output_dir: Directory to save metadata files
        """
        self.github = Github(api_token) if api_token else Github()
        self.search_query = search_query
        self.max_repos = max_repos
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        # Check rate limit
        rate_limit = self.github.get_rate_limit()
        logger.info(f"GitHub API rate limit: {rate_limit.search.remaining}/{rate_limit.search.limit}")
    
    def _extract_metadata(self, repo: Repository) -> RepoMetadata:
        """Extract metadata from a GitHub repository object."""
        return RepoMetadata(
            name=repo.name,
            full_name=repo.full_name,
            clone_url=repo.clone_url,
            html_url=repo.html_url,
            stars=repo.stargazers_count,
            forks=repo.forks_count,
            size_kb=repo.size,
            language=repo.language or "Unknown",
            topics=repo.get_topics(),
            created_at=repo.created_at.isoformat() if repo.created_at else "",
            updated_at=repo.updated_at.isoformat() if repo.updated_at else "",
            description=repo.description
        )
    
    def _handle_rate_limit(self):
        """Wait for rate limit to reset."""
        rate_limit = self.github.get_rate_limit()
        reset_time = rate_limit.search.reset
        wait_seconds = (reset_time - datetime.utcnow()).total_seconds() + 10
        if wait_seconds > 0:
            logger.warning(f"Rate limited. Waiting {wait_seconds:.0f} seconds...")
            time.sleep(wait_seconds)
    
    def search_repositories(self) -> list[RepoMetadata]:
        """
        Search GitHub for repositories matching the query.
        
        Returns:
            List of RepoMetadata objects for matching repositories
        """
        logger.info(f"Searching GitHub with query: {self.search_query}")
        repos_metadata: list[RepoMetadata] = []
        seen_repos: set[str] = set()
        
        try:
            search_results = self.github.search_repositories(
                query=self.search_query,
                sort="stars",
                order="desc"
            )
            
            total_count = min(search_results.totalCount, self.max_repos)
            logger.info(f"Found {search_results.totalCount} repos, collecting up to {total_count}")
            
            with tqdm(total=total_count, desc="Collecting repos") as pbar:
                for repo in search_results:
                    if len(repos_metadata) >= self.max_repos:
                        break
                    
                    # Skip duplicates
                    if repo.full_name in seen_repos:
                        continue
                    seen_repos.add(repo.full_name)
                    
                    try:
                        metadata = self._extract_metadata(repo)
                        repos_metadata.append(metadata)
                        pbar.update(1)
                    except RateLimitExceededException:
                        self._handle_rate_limit()
                        # Retry current repo
                        metadata = self._extract_metadata(repo)
                        repos_metadata.append(metadata)
                        pbar.update(1)
                    except Exception as e:
                        logger.warning(f"Error processing {repo.full_name}: {e}")
                        continue
                        
        except RateLimitExceededException:
            self._handle_rate_limit()
            return self.search_repositories()
        
        logger.info(f"Collected metadata for {len(repos_metadata)} repositories")
        return repos_metadata
    
    def save_metadata(self, repos: list[RepoMetadata], filename: str = "repos_metadata.json"):
        """Save repository metadata to JSON file."""
        output_path = self.output_dir / filename
        data = {
            "query": self.search_query,
            "collected_at": datetime.utcnow().isoformat(),
            "total_repos": len(repos),
            "repositories": [asdict(repo) for repo in repos]
        }
        
        with open(output_path, "w") as f:
            json.dump(data, f, indent=2)
        
        logger.info(f"Saved metadata to {output_path}")
        return output_path
    
    def load_metadata(self, filename: str = "repos_metadata.json") -> list[RepoMetadata]:
        """Load repository metadata from JSON file."""
        input_path = self.output_dir / filename
        with open(input_path) as f:
            data = json.load(f)
        
        repos = [RepoMetadata(**repo) for repo in data["repositories"]]
        logger.info(f"Loaded {len(repos)} repositories from {input_path}")
        return repos


def main():
    """Main entry point for the GitHub scraper."""
    import yaml
    
    # Load config
    config_path = Path("config.yml")
    if config_path.exists():
        with open(config_path) as f:
            config = yaml.safe_load(f)
    else:
        config = {}
    
    github_config = config.get("github", {})
    output_config = config.get("output", {})
    
    scraper = GitHubScraper(
        api_token=github_config.get("api_token"),
        search_query=github_config.get("search_query", "language:python stars:>100"),
        max_repos=github_config.get("max_repos", 1000),
        output_dir=output_config.get("repos_metadata_dir", "./dataset/repos_metadata")
    )
    
    # Search and save
    repos = scraper.search_repositories()
    scraper.save_metadata(repos)
    
    # Print summary
    print(f"\n{'='*60}")
    print(f"GitHub Repository Scraper - Summary")
    print(f"{'='*60}")
    print(f"Total repositories collected: {len(repos)}")
    if repos:
        print(f"Top 5 by stars:")
        for repo in repos[:5]:
            print(f"  - {repo.full_name}: {repo.stars:,} stars")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
