#!/usr/bin/env python3
"""
Script to rotate images from vlm/images and save to vlm/images_vertical
"""

import os
from PIL import Image
import glob

def rotate_images(input_dir, output_dir, rotation_angle=90):
    """
    Rotate all images in input_dir by rotation_angle degrees and save to output_dir
    
    Args:
        input_dir: Source directory with images
        output_dir: Destination directory for rotated images  
        rotation_angle: Degrees to rotate (90, 180, 270, etc.)
    """
    
    # Create output directory if it doesn't exist
    os.makedirs(output_dir, exist_ok=True)
    
    # Supported image extensions
    extensions = ['*.jpg', '*.jpeg', '*.png', '*.bmp', '*.tiff']
    
    image_files = []
    for ext in extensions:
        image_files.extend(glob.glob(os.path.join(input_dir, ext)))
        image_files.extend(glob.glob(os.path.join(input_dir, ext.upper())))
    
    if not image_files:
        print(f"No images found in {input_dir}")
        return
    
    print(f"Found {len(image_files)} images to rotate by {rotation_angle}°")
    
    for img_path in image_files:
        try:
            # Open image
            with Image.open(img_path) as img:
                # Rotate image (counter-clockwise)
                rotated_img = img.rotate(rotation_angle, expand=True)
                
                # Get filename and create output path
                filename = os.path.basename(img_path)
                output_path = os.path.join(output_dir, filename)
                
                # Save rotated image
                rotated_img.save(output_path)
                print(f"Rotated: {filename} -> {output_path}")
                
        except Exception as e:
            print(f"Error rotating {img_path}: {e}")
    
    print(f"Rotation complete! Rotated images saved to: {output_dir}")

def main():
    # Get script directory (vlm/)
    script_dir = os.path.dirname(os.path.abspath(__file__))
    
    # Define paths
    input_dir = os.path.join(script_dir, "images")
    output_dir = os.path.join(script_dir, "images_vertical")
    
    print(f"Input directory: {input_dir}")
    print(f"Output directory: {output_dir}")
    
    if not os.path.exists(input_dir):
        print(f"Error: Input directory {input_dir} does not exist")
        return
    
    # Rotate images 90 degrees counter-clockwise (to make horizontal->vertical)
    rotate_images(input_dir, output_dir, rotation_angle=90)

if __name__ == "__main__":
    main()