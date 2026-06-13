"""
Snooker Eye - Dataset Download Script
Downloads datasets from Roboflow Universe using the Roboflow API.
"""

import os
import json
import zipfile
from pathlib import Path
from typing import Optional
import requests

try:
    from tqdm import tqdm
    HAS_TQDM = True
except ImportError:
    HAS_TQDM = False


class RoboflowDownloader:
    """Download datasets from Roboflow Universe."""

    def __init__(self, api_key: Optional[str] = None):
        """
        Initialize downloader.

        Args:
            api_key: Roboflow API key. If None, uses ROBOFLOW_API_KEY env var.
        """
        self.api_key = api_key or os.environ.get("ROBOFLOW_API_KEY")
        if not self.api_key:
            raise ValueError(
                "Roboflow API key required. Set ROBOFLOW_API_KEY env var or pass api_key."
            )

        self.base_url = "https://api.roboflow.com"

    def download_dataset(
        self,
        workspace: str,
        project: str,
        version: int,
        output_dir: str,
        format: str = "yolov8",
    ) -> Path:
        """
        Download a dataset from Roboflow.

        Args:
            workspace: Roboflow workspace name
            project: Project name
            version: Version number
            output_dir: Output directory
            format: Export format (yolov8, coco, etc.)

        Returns:
            Path to downloaded dataset
        """
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)

        # Get download URL using API key as query parameter
        url = f"{self.base_url}/{workspace}/{project}/{version}?api_key={self.api_key}"
        print(f"Fetching dataset info from: {self.base_url}/{workspace}/{project}/{version}")
        
        response = requests.get(url)
        
        if response.status_code != 200:
            print(f"API Response: {response.status_code} - {response.text}")
            raise RuntimeError(f"Failed to get download URL. Status: {response.status_code}")
        
        data = response.json()
        download_url = data.get("download")
        
        if not download_url:
            raise RuntimeError(f"Failed to get download URL for {workspace}/{project}/{version}")
        
        print(f"Download URL obtained. Downloading dataset...")

        # Download and extract
        zip_path = output_path / f"{project}_v{version}.zip"
        self._download_file(download_url, zip_path)

        # Extract
        with zipfile.ZipFile(zip_path, "r") as zip_ref:
            zip_ref.extractall(output_path)

        # Clean up zip
        zip_path.unlink()

        print(f"Downloaded {workspace}/{project}/{version} to {output_path}")
        return output_path

    def _download_file(self, url: str, output_path: Path) -> None:
        """Download a file with progress bar."""
        response = requests.get(url, stream=True)
        response.raise_for_status()

        total_size = int(response.headers.get("content-length", 0))
        
        if HAS_TQDM:
            with tqdm(total=total_size, unit="B", unit_scale=True) as pbar:
                with open(output_path, "wb") as f:
                    for chunk in response.iter_content(chunk_size=8192):
                        f.write(chunk)
                        pbar.update(len(chunk))
        else:
            downloaded = 0
            with open(output_path, "wb") as f:
                for chunk in response.iter_content(chunk_size=8192):
                    f.write(chunk)
                    downloaded += len(chunk)
                    if total_size > 0:
                        percent = (downloaded / total_size) * 100
                        print(f"\rDownloading: {percent:.1f}% ({downloaded}/{total_size})", end="", flush=True)
            print()  # New line after progress


def download_all_datasets(output_dir: str = "data/raw") -> dict:
    """
    Download all required datasets.

    Args:
        output_dir: Base output directory

    Returns:
        Dictionary of dataset paths
    """
    datasets = {
        "snooker_ball_detection": {
            "workspace": "snooker-acvs8",
            "project": "snooker-ball-detection-rnhxo",
            "version": 1,
        },
        "snooker_supplementary": {
            "workspace": "snooker-znuzc",
            "project": "snooker-zmtks",
            "version": 3,
        },
        "snooker_vision": {
            "workspace": "morganlewis",
            "project": "snooker-vision-tjn0z",
            "version": 1,
        },
    }

    downloader = RoboflowDownloader()
    downloaded_paths = {}

    for name, config in datasets.items():
        try:
            path = downloader.download_dataset(
                workspace=config["workspace"],
                project=config["project"],
                version=config["version"],
                output_dir=os.path.join(output_dir, name),
            )
            downloaded_paths[name] = path
        except Exception as e:
            print(f"Error downloading {name}: {e}")

    return downloaded_paths


def print_manual_download_instructions():
    """Print instructions for manual download."""
    print("\n" + "=" * 70)
    print("MANUAL DOWNLOAD INSTRUCTIONS")
    print("=" * 70)
    print("\nIf API download fails, you can download datasets manually:\n")
    
    datasets = [
        {
            "name": "Snooker Ball Detection (Primary)",
            "url": "https://universe.roboflow.com/snooker-acvs8/snooker-ball-detection-rnhxo",
            "output": "data/raw/snooker_ball_detection",
        },
        {
            "name": "Snooker (Supplementary)",
            "url": "https://universe.roboflow.com/snooker-znuzc/snooker-zmtks",
            "output": "data/raw/snooker_supplementary",
        },
        {
            "name": "Snooker Vision (Table Detection)",
            "url": "https://universe.roboflow.com/morganlewis/snooker-vision-tjn0z",
            "output": "data/raw/snooker_vision",
        },
    ]
    
    for i, ds in enumerate(datasets, 1):
        print(f"{i}. {ds['name']}")
        print(f"   URL: {ds['url']}")
        print(f"   Save to: {ds['output']}/")
        print(f"   Steps:")
        print(f"   - Click 'Download' button on the page")
        print(f"   - Select 'YOLO v8' format")
        print(f"   - Extract zip to: {ds['output']}/")
        print()
    
    print("=" * 70)


if __name__ == "__main__":
    import sys
    
    # Check for manual flag
    if len(sys.argv) > 1 and sys.argv[1] == "--manual":
        print_manual_download_instructions()
    else:
        # Try API download
        print("Attempting API download...")
        print("If this fails, run: python src/data/download.py --manual\n")
        
        try:
            paths = download_all_datasets()
            print("\nDownloaded datasets:")
            for name, path in paths.items():
                print(f"  {name}: {path}")
            
            if not paths:
                print("\nNo datasets downloaded. Try manual download:")
                print_manual_download_instructions()
        except Exception as e:
            print(f"\nAPI download failed: {e}")
            print_manual_download_instructions()
