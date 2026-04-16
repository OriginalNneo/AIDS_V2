#!/usr/bin/env python3
"""
Script to download the top 10 most downloaded datasets from Hugging Face.
"""

import os
from huggingface_hub import HfApi, snapshot_download
from datasets import load_dataset
import pandas as pd

# Create output directory
OUTPUT_DIR = "huggingface_datasets"
os.makedirs(OUTPUT_DIR, exist_ok=True)

def get_top_datasets(api: HfApi, limit: int = 10):
    """
    Fetch the top most downloaded datasets from Hugging Face.
    """
    print(f"Fetching top {limit} most downloaded datasets...")
    
    # List datasets sorted by downloads (descending)
    datasets = api.list_datasets(sort="downloads", limit=limit)
    
    dataset_list = []
    for dataset in datasets:
        dataset_info = {
            "id": dataset.id,
            "downloads": dataset.downloads,
            "likes": dataset.likes,
            "tags": dataset.tags,
        }
        dataset_list.append(dataset_info)
        print(f"  - {dataset.id}: {dataset.downloads:,} downloads")
    
    return dataset_list

def download_dataset(dataset_id: str, output_dir: str):
    """
    Download a dataset from Hugging Face.
    """
    try:
        print(f"\nDownloading dataset: {dataset_id}")
        
        # Create a safe directory name from dataset ID
        safe_name = dataset_id.replace("/", "__")
        dataset_dir = os.path.join(output_dir, safe_name)
        os.makedirs(dataset_dir, exist_ok=True)
        
        # Try to download using snapshot_download for the dataset repo
        try:
            local_path = snapshot_download(
                repo_id=dataset_id,
                repo_type="dataset",
                local_dir=dataset_dir,
                local_dir_use_symlinks=False
            )
            print(f"  ✓ Downloaded to: {local_path}")
            return True
        except Exception as e:
            print(f"  ! snapshot_download failed: {e}")
            print(f"  Trying with load_dataset...")
            
            # Alternative: try loading with datasets library
            try:
                ds = load_dataset(dataset_id)
                # Save dataset info
                info_path = os.path.join(dataset_dir, "dataset_info.txt")
                with open(info_path, "w") as f:
                    f.write(f"Dataset: {dataset_id}\n")
                    f.write(f"Splits: {list(ds.keys())}\n")
                    for split_name, split_data in ds.items():
                        f.write(f"\n{split_name} split:\n")
                        f.write(f"  Rows: {len(split_data)}\n")
                        f.write(f"  Columns: {split_data.column_names}\n")
                
                # Save as CSV/JSON if possible
                for split_name, split_data in ds.items():
                    if len(split_data) < 100000:  # Only save if not too large
                        output_file = os.path.join(dataset_dir, f"{split_name}.csv")
                        split_data.to_csv(output_file, index=False)
                        print(f"  ✓ Saved {split_name} split to: {output_file}")
                    else:
                        print(f"  ! Skipping {split_name} split (too large: {len(split_data)} rows)")
                
                return True
            except Exception as inner_e:
                print(f"  ✗ load_dataset also failed: {inner_e}")
                return False
                
    except Exception as e:
        print(f"  ✗ Error downloading {dataset_id}: {e}")
        return False

def main():
    print("=" * 60)
    print("Hugging Face Top Datasets Downloader")
    print("=" * 60)
    
    # Initialize API
    api = HfApi()
    
    # Get top 10 most downloaded datasets
    top_datasets = get_top_datasets(api, limit=10)
    
    # Save dataset list
    df = pd.DataFrame(top_datasets)
    list_path = os.path.join(OUTPUT_DIR, "top_datasets_list.csv")
    df.to_csv(list_path, index=False)
    print(f"\nSaved dataset list to: {list_path}")
    
    # Download each dataset
    print("\n" + "=" * 60)
    print("Starting downloads...")
    print("=" * 60)
    
    results = []
    for dataset_info in top_datasets:
        dataset_id = dataset_info["id"]
        success = download_dataset(dataset_id, OUTPUT_DIR)
        results.append({
            "dataset_id": dataset_id,
            "downloads": dataset_info["downloads"],
            "download_success": success
        })
    
    # Summary
    print("\n" + "=" * 60)
    print("Download Summary")
    print("=" * 60)
    
    successful = sum(1 for r in results if r["download_success"])
    print(f"Successfully downloaded: {successful}/{len(results)} datasets")
    
    for r in results:
        status = "✓" if r["download_success"] else "✗"
        print(f"  {status} {r['dataset_id']} ({r['downloads']:,} downloads)")
    
    # Save results
    results_df = pd.DataFrame(results)
    results_path = os.path.join(OUTPUT_DIR, "download_results.csv")
    results_df.to_csv(results_path, index=False)
    print(f"\nResults saved to: {results_path}")

if __name__ == "__main__":
    main()
