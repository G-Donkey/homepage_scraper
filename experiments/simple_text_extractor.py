#!/usr/bin/env python3
"""
Simple Text Extractor - No Rules, Just Raw OCR Text
"""

import cv2
import pytesseract
import argparse
from pathlib import Path

def simple_ocr(img_path):
    """Extract raw text from image with minimal processing."""
    try:
        img = cv2.imread(str(img_path))
        if img is None:
            return ""
        
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        
        # Simple OCR extraction
        text = pytesseract.image_to_string(
            rgb, 
            lang="eng+nld", 
            config='--psm 6'
        )
        
        return text.strip()
        
    except Exception:
        return ""

def extract_all_text(input_folder, output_file):
    """Extract all text from all images, no filtering."""
    input_folder = Path(input_folder)
    output_file = Path(output_file)
    
    image_files = sorted(input_folder.glob("*.png"))
    
    if not image_files:
        print(f"❌ No PNG images found in {input_folder}")
        return
    
    print(f"🚀 Extracting raw text from {len(image_files)} images...")
    
    all_text = []
    
    for i, img_path in enumerate(image_files, 1):
        print(f"[{i:3d}/{len(image_files)}] {img_path.name}", end=" ... ")
        
        text = simple_ocr(img_path)
        
        if text:
            # Split by lines and add all non-empty lines
            lines = [line.strip() for line in text.split('\n') if line.strip()]
            all_text.extend(lines)
            print(f"✅ ({len(lines)} lines)")
        else:
            print("⚪")
    
    # Write all text to file
    output_file.parent.mkdir(parents=True, exist_ok=True)
    with open(output_file, 'w', encoding='utf-8') as f:
        for line in all_text:
            f.write(line + "\n")
    
    print(f"\n✅ Complete! {len(all_text)} lines extracted")
    print(f"📄 Output: {output_file}")

def main():
    parser = argparse.ArgumentParser(description='Simple text extraction - no rules, just raw OCR')
    parser.add_argument('input_folder', help='Folder containing PNG images')
    parser.add_argument('output_file', nargs='?', default='raw_extracted_text.txt',
                       help='Output text file (default: raw_extracted_text.txt)')
    
    args = parser.parse_args()
    extract_all_text(args.input_folder, args.output_file)

if __name__ == "__main__":
    main()
