#!/usr/bin/env python3
"""
Black/White Text Extractor
Extract only black or white text blocks.
"""

import cv2
import pytesseract
import numpy as np
import argparse
from pathlib import Path

def is_uniform_color_text(img, word_boxes, color_variance_threshold=40):
    """
    Check if each WORD has uniform color within itself.
    Different words can have different colors, but each individual word must be uniform.
    Only rejects gradient text and multi-color within individual words.
    """
    if not word_boxes:
        return False
    
    for box in word_boxes:
        x, y, w, h = box
        # Extract word region with some padding
        word_region = img[max(0, y-2):min(img.shape[0], y+h+2), 
                         max(0, x-2):min(img.shape[1], x+w+2)]
        
        if word_region.size == 0:
            continue
            
        # Convert to grayscale to identify text pixels
        gray = cv2.cvtColor(word_region, cv2.COLOR_BGR2GRAY)
        
        # Try different thresholding methods to find text pixels
        text_pixels_found = False
        text_pixel_mask = None
        
        # Method 1: Adaptive threshold (works well for varied backgrounds)
        try:
            adaptive_thresh = cv2.adaptiveThreshold(
                gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 11, 2
            )
            if np.sum(adaptive_thresh > 0) > 5:  # Need some text pixels
                text_pixel_mask = adaptive_thresh
                text_pixels_found = True
        except:
            pass
        
        # Method 2: Otsu's threshold (if adaptive didn't work)
        if not text_pixels_found:
            try:
                _, otsu_thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
                if np.sum(otsu_thresh > 0) > 5:
                    text_pixel_mask = otsu_thresh
                    text_pixels_found = True
            except:
                pass
        
        # Method 3: Simple threshold (fallback)
        if not text_pixels_found:
            _, simple_thresh = cv2.threshold(gray, 127, 255, cv2.THRESH_BINARY_INV)
            if np.sum(simple_thresh > 0) > 5:
                text_pixel_mask = simple_thresh
                text_pixels_found = True
        
        if not text_pixels_found or text_pixel_mask is None:
            continue
        
        # Get the actual text pixels from the original color image
        text_pixel_positions = np.where(text_pixel_mask > 0)
        
        if len(text_pixel_positions[0]) == 0:
            continue
        
        # Extract RGB values of text pixels for THIS WORD only
        word_text_pixels = word_region[text_pixel_positions]
        
        if len(word_text_pixels) == 0:
            continue
        
        # Check if THIS WORD has uniform color
        # Calculate the standard deviation for each color channel within this word
        std_b = np.std(word_text_pixels[:, 0])
        std_g = np.std(word_text_pixels[:, 1]) 
        std_r = np.std(word_text_pixels[:, 2])
        
        # Check if color variation is within threshold for all channels
        max_std = max(std_b, std_g, std_r)
        
        # If this individual word has high color variation, reject the entire line
        if max_std > color_variance_threshold:
            return False
    
    # All words passed the individual uniformity test
    return True

def extract_uniform_color_text_single(img_path):
    """Extract only uniform color text from the image."""
    try:
        img = cv2.imread(str(img_path))
        if img is None:
            return ""
        
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        
        # Get detailed OCR data with bounding boxes
        ocr_data = pytesseract.image_to_data(
            rgb, 
            lang="eng+nld", 
            config='--psm 6',
            output_type=pytesseract.Output.DICT
        )
        
        # Group words by text lines
        lines = {}
        for i in range(len(ocr_data['text'])):
            if ocr_data['conf'][i] > 30:  # Confidence threshold
                line_num = ocr_data['line_num'][i]
                if line_num not in lines:
                    lines[line_num] = {
                        'words': [],
                        'boxes': [],
                        'text': []
                    }
                
                word = ocr_data['text'][i].strip()
                if word:
                    x = ocr_data['left'][i]
                    y = ocr_data['top'][i] 
                    w = ocr_data['width'][i]
                    h = ocr_data['height'][i]
                    
                    lines[line_num]['words'].append(word)
                    lines[line_num]['boxes'].append((x, y, w, h))
                    lines[line_num]['text'].append(word)
        
        # Check for black/white text and collect all valid text
        black_white_text_parts = []
        
        for line_num, line_data in lines.items():
            if len(line_data['words']) == 0:
                continue
                
            # Check if text has uniform color
            if is_uniform_color_text(img, line_data['boxes']):
                line_text = ' '.join(line_data['text'])
                if line_text.strip():
                    black_white_text_parts.append(line_text.strip())
        
        # Join all black/white text parts into one line for this image
        if black_white_text_parts:
            return ' '.join(black_white_text_parts)
        else:
            return ""
        
    except Exception as e:
        print(f"   ❌ Error processing {img_path.name}: {e}")
        return ""

def extract_uniform_color_text_batch(input_folder, output_file):
    """Extract uniform color text from all images."""
    input_folder = Path(input_folder)
    output_file = Path(output_file)
    
    image_files = sorted(input_folder.glob("*.png"))
    
    if not image_files:
        print(f"❌ No PNG images found in {input_folder}")
        return
    
    print(f"📝 Extracting text (rejecting only gradient/multi-color words) from {len(image_files)} images (one line per image)...")
    
    all_text = []
    processed = 0
    
    for i, img_path in enumerate(image_files, 1):
        print(f"[{i:3d}/{len(image_files)}] {img_path.name}", end=" ... ")
        
        uniform_text = extract_uniform_color_text_single(img_path)
        
        if uniform_text.strip():
            all_text.append(uniform_text.strip())
            processed += 1
            print(f"✅ (extracted)")
        else:
            print("⚪ (gradient/multi-color word detected)")
    
    # Write results
    output_file.parent.mkdir(parents=True, exist_ok=True)
    with open(output_file, 'w', encoding='utf-8') as f:
        for line in all_text:
            f.write(line + "\n")
    
    print(f"\n✅ Complete! {processed}/{len(image_files)} images")
    print(f"📄 {len(all_text)} lines extracted (one line per image)")
    print(f"💾 Output: {output_file}")

def main():
    parser = argparse.ArgumentParser(description='Extract text (reject only gradient/multi-color words)')
    parser.add_argument('input_folder', help='Folder containing PNG images')
    parser.add_argument('output_file', nargs='?', default='extracted_text.txt',
                       help='Output text file (default: extracted_text.txt)')
    
    args = parser.parse_args()
    extract_uniform_color_text_batch(args.input_folder, args.output_file)

if __name__ == "__main__":
    main()
