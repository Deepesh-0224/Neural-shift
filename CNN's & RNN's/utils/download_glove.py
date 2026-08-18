"""
Utility script to download GloVe embeddings.

This script downloads the GloVe 6B 200-dimensional embeddings (300MB)
and extracts the glove.6B.200d.txt file needed for Tasks 3 and 4.

Usage:
    python utils/download_glove.py
"""

import os
import urllib.request
import zipfile
import sys


def download_glove():
    """Download and extract GloVe embeddings."""
    
    glove_path = 'glove.6B.200d.txt'
    zip_path = 'glove.6B.zip'
    
    # Check if already downloaded
    if os.path.exists(glove_path):
        print(f"✓ GloVe embeddings already exist at {glove_path}")
        return True
    
    # Check if zip exists but not extracted
    if os.path.exists(zip_path):
        print(f"✓ GloVe zip already exists, extracting...")
        try:
            with zipfile.ZipFile(zip_path, 'r') as zip_ref:
                zip_ref.extract('glove.6B.200d.txt')
            print(f"✓ Successfully extracted {glove_path}")
            return True
        except Exception as e:
            print(f"✗ Error extracting zip: {e}")
            return False
    
    # Download
    print("Downloading GloVe embeddings (6B tokens, 200D, ~300MB)...")
    print("This may take several minutes depending on your internet speed...")
    
    url = 'https://nlp.stanford.edu/data/glove.6B.zip'
    
    try:
        # Download with progress
        def download_progress(block_num, block_size, total_size):
            downloaded = block_num * block_size
            percent = min(downloaded * 100 // total_size, 100)
            sys.stdout.write(f'\rDownloading: {percent}% ({downloaded / 1024 / 1024:.1f}MB / {total_size / 1024 / 1024:.1f}MB)')
            sys.stdout.flush()
        
        urllib.request.urlretrieve(url, zip_path, download_progress)
        print("\n✓ Download complete!")
        
        # Extract
        print("Extracting glove.6B.200d.txt...")
        with zipfile.ZipFile(zip_path, 'r') as zip_ref:
            zip_ref.extract('glove.6B.200d.txt')
        print(f"✓ Successfully extracted {glove_path}")
        
        # Cleanup zip
        os.remove(zip_path)
        print("✓ Cleaned up zip file")
        
        return True
        
    except Exception as e:
        print(f"\n✗ Error downloading GloVe: {e}")
        print("\nAlternative: Download manually from https://nlp.stanford.edu/projects/glove/")
        print("Then place glove.6B.200d.txt in the project root directory")
        return False


if __name__ == '__main__':
    success = download_glove()
    sys.exit(0 if success else 1)
