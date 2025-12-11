"""
Quick aerial image downloader using Pixabay API
Downloads sample images for tree, forest, and mountains
"""

import requests
import os
from pathlib import Path
import time

def download_pixabay_images(query, save_folder, num_images=10):
    """
    Download images from Pixabay (no API key needed for basic use)
    Using their free image search
    """
    save_folder = Path(save_folder)
    save_folder.mkdir(parents=True, exist_ok=True)
    
    # Alternative: Use Unsplash Source (direct image URLs)
    # Format: https://source.unsplash.com/640x640/?{query}
    
    print(f"\nDownloading {num_images} images for: {query}")
    
    base_urls = [
        f"https://source.unsplash.com/640x640/?aerial,{query},{i}" 
        for i in range(num_images)
    ]
    
    downloaded = 0
    for i, url in enumerate(base_urls):
        try:
            print(f"  Downloading {i+1}/{num_images}...", end=' ')
            response = requests.get(url, timeout=15, allow_redirects=True)
            
            if response.status_code == 200:
                image_path = save_folder / f"{query}_{i+1:03d}.jpg"
                with open(image_path, 'wb') as f:
                    f.write(response.content)
                downloaded += 1
                print("✓")
                time.sleep(1)  # Be nice to the server
            else:
                print("✗")
        except Exception as e:
            print(f"✗ Error: {e}")
    
    print(f"  Downloaded: {downloaded}/{num_images}")
    return downloaded

def main():
    """Download sample aerial images"""
    base_path = Path(__file__).parent.parent / 'dataset' / 'train'
    
    print("=" * 60)
    print("Downloading Sample Aerial Images")
    print("=" * 60)
    print("\nUsing Unsplash Source for sample images...")
    print("Note: For production, use your own drone aerial photos!\n")
    
    categories = {
        'tree': 20,
        'forest': 20,
        'mountains': 20
    }
    
    total_downloaded = 0
    
    for category, count in categories.items():
        folder = base_path / category
        downloaded = download_pixabay_images(category, folder, count)
        total_downloaded += downloaded
        
        # Also add a few to test set
        test_folder = Path(__file__).parent.parent / 'dataset' / 'test' / category
        download_pixabay_images(category, test_folder, 5)
    
    print("\n" + "=" * 60)
    print(f"Download Complete! Total: {total_downloaded} images")
    print("=" * 60)
    print("\nDataset ready! You can now:")
    print("1. Add more images from your own drone footage")
    print("2. Start training: python training/train_classifier.py")

if __name__ == "__main__":
    main()
