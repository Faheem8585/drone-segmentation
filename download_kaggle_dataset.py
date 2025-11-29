#!/usr/bin/env python3
"""
Download Semantic Drone Dataset from Kaggle
"""
import os
import subprocess
import sys

def check_kaggle_setup():
    """Check if Kaggle CLI is installed and configured."""
    try:
        result = subprocess.run(['kaggle', '--version'], capture_output=True, text=True)
        print(f"✓ Kaggle CLI found: {result.stdout.strip()}")
    except FileNotFoundError:
        print("✗ Kaggle CLI not found. Installing...")
        subprocess.run([sys.executable, '-m', 'pip', 'install', 'kaggle'])
    
    kaggle_json = os.path.expanduser("~/.kaggle/kaggle.json")
    if not os.path.exists(kaggle_json):
        print("\n✗ Kaggle credentials not found!")
        print("\nPlease follow these steps:")
        print("1. Go to https://www.kaggle.com/settings")
        print("2. Click 'Create New API Token'")
        print("3. Move the downloaded kaggle.json to ~/.kaggle/")
        print("\nRun these commands:")
        print("  mkdir -p ~/.kaggle")
        print("  mv ~/Downloads/kaggle.json ~/.kaggle/")
        print("  chmod 600 ~/.kaggle/kaggle.json")
        return False
    
    print("✓ Kaggle credentials found")
    return True

def download_dataset():
    """Download the Semantic Drone Dataset."""
    dataset_name = "bulentsiyah/semantic-drone-dataset"
    output_dir = "data/kaggle_raw"
    
    os.makedirs(output_dir, exist_ok=True)
    
    print(f"\nDownloading dataset: {dataset_name}")
    print(f"Output directory: {output_dir}")
    print("This may take a few minutes...\n")
    
    try:
        subprocess.run([
            'kaggle', 'datasets', 'download',
            '-d', dataset_name,
            '-p', output_dir,
            '--unzip'
        ], check=True)
        
        print("\n✓ Dataset downloaded successfully!")
        print(f"\nNext step: Run 'python prepare_kaggle_data.py'")
        
    except subprocess.CalledProcessError as e:
        print(f"\n✗ Download failed: {e}")
        print("\nTry manual download instead:")
        print("1. Visit: https://www.kaggle.com/datasets/bulentsiyah/semantic-drone-dataset")
        print("2. Click 'Download'")
        print("3. Extract to data/kaggle_raw/")
        return False
    
    return True

if __name__ == "__main__":
    print("=" * 60)
    print("Kaggle Dataset Downloader - Semantic Drone Dataset")
    print("=" * 60)
    
    if check_kaggle_setup():
        download_dataset()
    else:
        print("\nSetup required before downloading.")
