"""
Download sample aerial images for tree, forest, and mountains
Uses free image datasets for training
"""

import os
import requests
from pathlib import Path
import time

def download_image(url, save_path):
    """Download image from URL"""
    try:
        response = requests.get(url, timeout=10, headers={
            'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36'
        })
        if response.status_code == 200:
            with open(save_path, 'wb') as f:
                f.write(response.content)
            return True
    except Exception as e:
        print(f"Error downloading {url}: {e}")
    return False

def download_sample_aerial_images():
    """Download sample aerial images for tree, forest, mountains"""
    
    base_path = Path(__file__).parent.parent / 'dataset' / 'train'
    
    # Sample aerial images (these are placeholder URLs - will use Unsplash API)
    # In production, you'd collect real drone aerial images
    
    print("=" * 60)
    print("Aerial Image Dataset Setup")
    print("=" * 60)
    print("\nNOTE: For best results, you should add your own drone aerial")
    print("images of trees, forests, and mountains to these folders:")
    print(f"  - {base_path / 'tree'}")
    print(f"  - {base_path / 'forest'}")
    print(f"  - {base_path / 'mountains'}")
    print("\nYou can use:")
    print("  1. Your own drone footage screenshots")
    print("  2. Public datasets like:")
    print("     - OpenAerialMap (openaerialmap.org)")
    print("     - AID Dataset (Aerial image dataset)")
    print("     - DOTA Dataset (Object detection in aerial images)")
    print("     - xView Dataset")
    print("\n" + "=" * 60)
    
    # Create placeholder README files in each folder
    for class_name in ['tree', 'forest', 'mountains']:
        for split in ['train', 'test']:
            folder = Path(__file__).parent.parent / 'dataset' / split / class_name
            folder.mkdir(parents=True, exist_ok=True)
            
            readme = folder / 'README.txt'
            readme.write_text(f"""
Add {class_name} images here for {split} set.

Recommended sources:
1. Your own drone aerial photos/videos (best option)
2. OpenAerialMap (openaerialmap.org) - Free aerial imagery
3. Kaggle datasets - Search for "aerial {class_name}"
4. Google Earth screenshots (check usage rights)

Image requirements:
- Format: JPG or PNG
- Recommended size: 640x640 or larger
- Quality: Clear, well-lit images
- Quantity: Minimum 50 images per class for training
           Minimum 10 images per class for testing

For drone navigation:
- Include various altitudes (10m - 100m)
- Different weather conditions
- Day and night (if applicable)
- Various angles and perspectives
""")
    
    print("\n✅ Folders created with instructions")
    print("\nNext steps:")
    print("1. Add your aerial images to the folders")
    print("2. Aim for at least 50 images per class (tree, forest, mountains)")
    print("3. Re-run training: python training/train_classifier.py")

if __name__ == "__main__":
    download_sample_aerial_images()
