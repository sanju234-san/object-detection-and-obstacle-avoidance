import cv2
import os
import argparse
import numpy as np

def convert_to_thermal(image_path, output_path=None, colormap=cv2.COLORMAP_JET):
    """
    Converts an RGB image to a pseudo-thermal image using OpenCV colormaps.
    """
    if not os.path.exists(image_path):
        print(f"Error: Image not found at {image_path}")
        return

    # Load image
    img = cv2.imread(image_path)
    if img is None:
        print(f"Error: Could not read image {image_path}")
        return

    # Convert to grayscale first (intensity represents heat)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # Apply colormap
    # INFERNO and JET are popular for thermal simulation
    thermal_img = cv2.applyColorMap(gray, colormap)

    # Display result
    cv2.imshow('Original', img)
    cv2.imshow('Pseudo-Thermal', thermal_img)
    
    # Save if output path is provided
    if output_path:
        cv2.imwrite(output_path, thermal_img)
        print(f"Saved thermal image to {output_path}")

    print("Press any key to close windows...")
    cv2.waitKey(0)
    cv2.destroyAllWindows()

def process_directory(input_dir, output_dir, colormap=cv2.COLORMAP_JET):
    """
    Process all images in a directory.
    """
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    supported_ext = ['.jpg', '.jpeg', '.png', '.bmp']
    
    for filename in os.listdir(input_dir):
        base, ext = os.path.splitext(filename)
        if ext.lower() not in supported_ext:
            continue
            
        img_path = os.path.join(input_dir, filename)
        output_path = os.path.join(output_dir, f"{base}_thermal{ext}")
        
        img = cv2.imread(img_path)
        if img is None:
            continue
            
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        thermal_img = cv2.applyColorMap(gray, colormap)
        
        cv2.imwrite(output_path, thermal_img)
        print(f"Processed: {filename} -> {output_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Convert images to pseudo-thermal vision.")
    parser.add_argument("--image", type=str, help="Path to a single image file")
    parser.add_argument("--dir", type=str, help="Path to directory of images to process")
    parser.add_argument("--out", type=str, help="Output directory (for batch) or file path (for single)", default="thermal_output")
    parser.add_argument("--style", type=str, choices=['jet', 'inferno', 'hot'], default='jet', help="Thermal color style")

    args = parser.parse_args()

    # Map string args to cv2 constants
    colormap_map = {
        'jet': cv2.COLORMAP_JET,
        'inferno': cv2.COLORMAP_INFERNO,
        'hot': cv2.COLORMAP_HOT
    }
    selected_colormap = colormap_map[args.style]

    if args.image:
        convert_to_thermal(args.image, args.out if args.out != "thermal_output" else None, selected_colormap)
    elif args.dir:
        process_directory(args.dir, args.out, selected_colormap)
    else:
        print("Please provide --image or --dir argument.")
        # Example usage suggestion if run without args
        print("\nExample (Single): python src/thermal_vision.py --image dataset/train/vehicle/example.jpg")
        print("Example (Batch):  python src/thermal_vision.py --dir dataset/train/vehicle --out thermal_results")
