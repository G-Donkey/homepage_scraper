#!/usr/bin/env python3
"""
Ultra Clean Text Extractor - Maximum OCR Noise Filtering
Processes newspaper images with extremely aggressive artifact removal
"""

import cv2
import pytesseract
import re
import os
from pathlib import Path
import argparse
from collections import Counter

def is_meaningful_word(word):
    """Very strict word validation for Dutch/English"""
    if len(word) < 2:
        return word.lower() in ['a', 'i', 'o']  # Only allow meaningful single letters
    
    word_lower = word.lower()
    
    # Must contain at least one vowel
    vowels = 'aeiou'
    if not any(v in word_lower for v in vowels):
        return False
    
    # Check for reasonable vowel/consonant ratio
    vowel_count = sum(1 for c in word_lower if c in vowels)
    consonant_count = sum(1 for c in word_lower if c.isalpha() and c not in vowels)
    
    if consonant_count > 0:
        ratio = vowel_count / consonant_count
        if ratio < 0.15 or ratio > 4:  # Very strict ratio
            return False
    
    # No more than 3 consecutive consonants
    if re.search(r'[bcdfghjklmnpqrstvwxyz]{4,}', word_lower):
        return False
    
    # No more than 2 consecutive identical characters (except for common double letters)
    if re.search(r'(.)\1{2,}', word_lower):
        # Allow some common patterns
        if not re.search(r'(ll|ee|oo|ss|nn|mm|tt)', word_lower):
            return False
    
    # Reject words with too many different cases mixed randomly
    case_changes = 0
    for i in range(1, len(word)):
        if word[i-1].islower() != word[i].islower():
            case_changes += 1
    if case_changes > 2 and len(word) < 8:
        return False
    
    # Reject words that are mostly numbers
    if sum(c.isdigit() for c in word) > len(word) * 0.5:
        return False
    
    # Common Dutch/English patterns
    common_patterns = [
        r'^[a-z]+$',  # All lowercase
        r'^[A-Z][a-z]+$',  # Capitalized
        r'^[A-Z]+$',  # All caps (acronyms)
        r'^[a-z]+-[a-z]+$',  # Hyphenated
        r'^\d+$',  # Pure numbers
        r'^[a-z]+\d+$',  # Word with number
    ]
    
    if any(re.match(pattern, word) for pattern in common_patterns):
        return True
    
    # If it doesn't match common patterns, be very strict
    return len(word) >= 3 and vowel_count >= 1

def is_quality_line(line):
    """Check if a line contains quality content"""
    if not line or len(line.strip()) < 3:
        return False
    
    words = line.split()
    if len(words) == 0:
        return False
    
    # Count meaningful words
    meaningful_words = [w for w in words if is_meaningful_word(w)]
    quality_ratio = len(meaningful_words) / len(words)
    
    # Very high threshold for quality
    if quality_ratio < 0.6:
        return False
    
    # Must have at least one word longer than 3 characters
    if not any(len(w) > 3 for w in meaningful_words):
        return False
    
    # Reject lines that are mostly single characters
    single_chars = [w for w in words if len(w) == 1]
    if len(single_chars) > len(words) * 0.4:
        return False
    
    return True

def ultra_clean_text(text):
    """Ultra aggressive text cleaning"""
    if not text:
        return ""
    
    # Remove non-text characters but keep basic punctuation
    text = re.sub(r'[^\w\s.,!?:;()-]', ' ', text)
    
    # Split into lines and process
    lines = text.split('\n')
    clean_lines = []
    
    for line in lines:
        line = line.strip()
        if not line:
            continue
        
        # Skip lines with obvious patterns of noise
        if re.search(r'[a-z]{1}\s[a-z]{1}\s[a-z]{1}', line):  # Scattered single letters
            continue
        
        if re.search(r'[A-Z]{10,}', line):  # Too many caps in a row
            continue
        
        # Process words
        words = line.split()
        clean_words = []
        
        for word in words:
            # Clean word boundaries
            word = re.sub(r'^[^\w]+|[^\w]+$', '', word)
            
            if not word:
                continue
            
            # Apply strict validation
            if is_meaningful_word(word):
                clean_words.append(word)
        
        # Reconstruct and validate line
        if clean_words:
            clean_line = ' '.join(clean_words)
            if is_quality_line(clean_line):
                clean_lines.append(clean_line)
    
    return '\n'.join(clean_lines)

def ultra_ocr(image_path):
    """OCR with maximum noise reduction"""
    try:
        # Read and preprocess image
        image = cv2.imread(str(image_path))
        if image is None:
            return ""
        
        # Convert to grayscale
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        
        # Apply denoising
        denoised = cv2.fastNlMeansDenoising(gray)
        
        # Apply threshold
        _, thresh = cv2.threshold(denoised, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        
        # OCR with conservative settings
        config = '--psm 6 -l nld+eng'
        text = pytesseract.image_to_string(thresh, config=config)
        
        return ultra_clean_text(text)
        
    except Exception as e:
        print(f"Error processing {image_path}: {e}")
        return ""

def ultra_batch_extract(input_folder, output_file):
    """Extract only the highest quality text"""
    input_path = Path(input_folder)
    
    if not input_path.exists():
        print(f"Error: Input folder {input_folder} does not exist")
        return
    
    # Find image files
    image_extensions = {'.png', '.jpg', '.jpeg', '.tiff', '.bmp'}
    image_files = [f for f in input_path.glob('*') if f.suffix.lower() in image_extensions]
    
    if not image_files:
        print(f"No image files found in {input_folder}")
        return
    
    image_files.sort()
    print(f"Found {len(image_files)} images to process...")
    
    all_text = []
    processed_count = 0
    total_words = 0
    
    # Header
    all_text.append("ULTRA CLEAN EXTRACTED TEXT - MAXIMUM FILTERING")
    all_text.append("=" * 65)
    all_text.append("")
    
    import time
    start_time = time.time()
    
    for i, image_file in enumerate(image_files):
        print(f"Processing {i+1}/{len(image_files)}: {image_file.name}")
        
        extracted_text = ultra_ocr(image_file)
        
        if extracted_text.strip():
            all_text.append(f"=== {image_file.name} ===")
            all_text.append(extracted_text)
            all_text.append("")
            
            word_count = len(extracted_text.split())
            total_words += word_count
            processed_count += 1
    
    end_time = time.time()
    processing_time = end_time - start_time
    
    # Update header
    all_text[1] = f"Processed: {processed_count}/{len(image_files)} images"
    all_text.insert(2, f"Ultra clean words: {total_words}")
    all_text.insert(3, f"Processing time: {processing_time:.1f}s")
    all_text.insert(4, "=" * 65)
    
    # Write output
    with open(output_file, 'w', encoding='utf-8') as f:
        f.write('\n'.join(all_text))
    
    print(f"\n✨ Ultra clean extraction complete!")
    print(f"📁 Processed: {processed_count}/{len(image_files)} images")
    print(f"📝 Ultra clean words: {total_words}")
    print(f"⏱️  Processing time: {processing_time:.1f}s")
    print(f"💎 Output saved to: {output_file}")

def main():
    parser = argparse.ArgumentParser(description='Ultra clean text extraction')
    parser.add_argument('input_folder', help='Folder containing images')
    parser.add_argument('output_file', nargs='?', default='ultra_clean_text.txt',
                       help='Output file (default: ultra_clean_text.txt)')
    
    args = parser.parse_args()
    ultra_batch_extract(args.input_folder, args.output_file)

if __name__ == "__main__":
    main()
