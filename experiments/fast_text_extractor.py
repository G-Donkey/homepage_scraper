#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Simple Text Extractor with Tesseract Arguments
----------------------------------------------
Extracts text from images using Tesseract with confidence filtering.
Each extraction is kept on one line.

Usage:
    python fast_text_extractor.py input_folder [output_file]
"""

import cv2
import pytesseract
import re
import time
import argparse
import sys
from pathlib import Path

# =============================================================================
# TESSERACT ARGUMENTS - CONFIGUREER HIER
# =============================================================================
TESSERACT_LANG = "eng+nld"              # Languages: English + Dutch
TESSERACT_PSM = 1                       # Page Segmentation Mode: 1 = Automatic
TESSERACT_OEM = 3                       # OCR Engine Mode: 3 = default (LSTM + Legacy)
MIN_CONFIDENCE = 80                     # Minimum confidence threshold (0-100)

# Optional extra Tesseract config parameters
TESSERACT_EXTRA_CONFIG = ""             # Add extra config here if needed
# Examples:
# TESSERACT_EXTRA_CONFIG = "-c tessedit_char_whitelist=0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz "
# TESSERACT_EXTRA_CONFIG = "-c preserve_interword_spaces=1"

# =============================================================================


def clean_text_line(text: str) -> str:
    """Basic text cleaning - normalize whitespace and remove empty content."""
    if not text:
        return ""
    
    # Normalize whitespace
    text = re.sub(r'\s+', ' ', text.strip())
    
    # Remove lines that are too short or only punctuation
    if len(text) < 3 or re.match(r'^[\W_]+$', text):
        return ""
    
    return text


def extract_text_from_image(img_path: Path) -> str:
    """Extract text from a single image with confidence filtering."""
    try:
        # Load image
        img = cv2.imread(str(img_path))
        if img is None:
            print(f"   ⚠️ Warning: Could not read {img_path.name}")
            return ""
        
        # Convert to RGB
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        
        # Build Tesseract config
        config = f'--psm {TESSERACT_PSM} --oem {TESSERACT_OEM} {TESSERACT_EXTRA_CONFIG}'.strip()
        
        # Get OCR data with confidence scores
        data = pytesseract.image_to_data(
            rgb,
            lang=TESSERACT_LANG,
            config=config,
            output_type=pytesseract.Output.DICT
        )
        
        # Filter by confidence and collect text
        high_confidence_words = []
        for i in range(len(data['text'])):
            conf = int(data['conf'][i])
            word = data['text'][i].strip()
            
            if conf > MIN_CONFIDENCE and word:
                high_confidence_words.append(word)
        
        # Join words into one line
        if high_confidence_words:
            full_text = ' '.join(high_confidence_words)
            return clean_text_line(full_text)
        
        return ""
        
    except Exception as e:
        print(f"   ❌ Error processing {img_path.name}: {e}")
        return ""


def process_folder(input_folder: Path, output_file: Path) -> dict:
    """Process all PNG images in folder and save results."""
    if not input_folder.is_dir():
        print(f"❌ Error: Input folder not found at '{input_folder}'")
        return {"error": "Input folder not found"}

    image_files = sorted(list(input_folder.glob("*.png")))
    
    if not image_files:
        print(f"❌ No PNG images found in {input_folder}")
        return {"error": "No PNG images found"}
    
    print(f"🚀 Processing {len(image_files)} images...")
    print(f"📋 Config: lang={TESSERACT_LANG}, psm={TESSERACT_PSM}, confidence>{MIN_CONFIDENCE}%")
    
    start_time = time.time()
    extracted_lines = []
    processed_count = 0
    
    for i, img_path in enumerate(image_files, 1):
        print(f"[{i:3d}/{len(image_files)}] {img_path.name}", end=" ... ", flush=True)
        
        text_line = extract_text_from_image(img_path)
        
        if text_line:
            extracted_lines.append(text_line)
            print(f"✅ ({len(text_line)} chars)")
        else:
            print("⚪ (no text)")
            
        processed_count += 1
    
    # Save results
    try:
        output_file.parent.mkdir(parents=True, exist_ok=True)
        with open(output_file, 'w', encoding='utf-8') as f:
            for line in extracted_lines:
                f.write(line + "\n")
    except IOError as e:
        print(f"❌ Error writing to '{output_file}': {e}")
        return {"error": "File write error"}
    
    processing_time = time.time() - start_time
    total_words = sum(len(line.split()) for line in extracted_lines)
    
    print("-" * 60)
    print(f"✅ Complete! Processed {processed_count}/{len(image_files)} images.")
    print(f"📄 Extracted {len(extracted_lines)} lines ({total_words} words).")
    print(f"💾 Output saved to: {output_file}")
    print(f"⏱️  Processing time: {processing_time:.2f} seconds")
    
    return {
        "processed": processed_count,
        "total_images": len(image_files),
        "extracted_lines": len(extracted_lines),
        "total_words": total_words,
        "processing_time": processing_time,
        "output_file": str(output_file)
    }


def main():
    """Command line interface."""
    parser = argparse.ArgumentParser(
        description='Simple text extraction with Tesseract arguments.',
        formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument('input_folder', help='Folder containing PNG images.')
    parser.add_argument(
        'output_file', 
        nargs='?', 
        default='extracted_text.txt',
        help='Output text file (default: extracted_text.txt).'
    )
    
    if len(sys.argv) == 1:
        parser.print_help(sys.stderr)
        sys.exit(1)
        
    args = parser.parse_args()
    
    input_path = Path(args.input_folder)
    output_path = Path(args.output_file)
    
    process_folder(input_path, output_path)


if __name__ == "__main__":
    main()
