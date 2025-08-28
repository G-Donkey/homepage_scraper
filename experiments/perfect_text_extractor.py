#!/usr/bin/env python3
"""
Perfect Text Extractor - Balanced OCR Noise Filtering
Optimally removes nonsense while preserving meaningful content
"""

import cv2
import pytesseract
import re
import os
from pathlib import Path
import argparse
from collections import Counter

def contains_valid_patterns(word):
    """Check if word contains valid language patterns"""
    word_lower = word.lower()
    
    # Must contain vowels for words longer than 2 chars
    if len(word) > 2:
        vowels = 'aeiou'
        if not any(v in word_lower for v in vowels):
            return False
    
    # Common Dutch/English word endings
    valid_endings = ['en', 'er', 'el', 'ig', 'ik', 'je', 'de', 'te', 'ed', 'ing', 'tion', 'ly']
    valid_starts = ['de', 'het', 'een', 'van', 'in', 'op', 'aan', 'the', 'and', 'for', 'with']
    
    # Allow common prefixes/suffixes
    if len(word) > 3:
        if any(word_lower.endswith(ending) for ending in valid_endings):
            return True
        if any(word_lower.startswith(start) for start in valid_starts):
            return True
    
    return False

def is_balanced_word(word):
    """Balanced word validation - not too strict, not too loose"""
    if len(word) < 1:
        return False
    
    # Allow single meaningful letters
    if len(word) == 1:
        return word.lower() in 'aio'
    
    # Allow pure numbers
    if word.isdigit():
        return True
    
    # Allow obvious acronyms
    if word.isupper() and len(word) <= 5:
        return True
    
    word_lower = word.lower()
    
    # Check for excessive consonants (more than 5 in a row)
    if re.search(r'[bcdfghjklmnpqrstvwxyz]{6,}', word_lower):
        return False
    
    # Check for excessive character repetition
    char_counts = Counter(word_lower)
    if char_counts:
        most_common_count = char_counts.most_common(1)[0][1]
        if most_common_count > len(word) * 0.7 and len(word) > 2:
            return False
    
    # Reject obvious OCR noise patterns
    noise_patterns = [
        r'^[^a-zA-Z0-9]*$',  # Only symbols
        r'[a-z][A-Z][a-z][A-Z][a-z]',  # Alternating case chaos
        r'^[yxqzj]{3,}$',  # Unlikely letter combinations
        r'(.)\1{4,}',  # Same char 5+ times
    ]
    
    if any(re.search(pattern, word) for pattern in noise_patterns):
        return False
    
    # For longer words, check for valid patterns
    if len(word) > 4 and not contains_valid_patterns(word):
        # Still allow if it has reasonable vowel distribution
        vowels = sum(1 for c in word_lower if c in 'aeiou')
        if vowels < len(word) * 0.2:  # Less than 20% vowels
            return False
    
    return True

def is_meaningful_line(line):
    """Check if line contains meaningful content"""
    if not line or len(line.strip()) < 2:
        return False
    
    words = line.split()
    if not words:
        return False
    
    # Count good words
    good_words = [w for w in words if is_balanced_word(w)]
    good_ratio = len(good_words) / len(words) if words else 0
    
    # Require at least 50% good words
    if good_ratio < 0.5:
        return False
    
    # Must have at least one substantial word (3+ chars)
    if not any(len(w) >= 3 for w in good_words):
        return False
    
    # Reject lines that are mostly fragments
    single_chars = sum(1 for w in words if len(w) == 1)
    if single_chars > len(words) * 0.5:
        return False
    
    return True

def perfect_clean_text(text):
    """Perfectly balanced text cleaning"""
    if not text:
        return ""
    
    # Keep most punctuation, remove only obvious noise
    text = re.sub(r'[^\w\s.,!?:;()\-€$%&+/]', ' ', text)
    
    # Process line by line
    lines = text.split('\n')
    clean_lines = []
    
    for line in lines:
        line = line.strip()
        if not line:
            continue
        
        # Skip obviously corrupted lines
        if len(line) > 200 and line.count(' ') < 5:  # Too long with too few spaces
            continue
        
        if re.search(r'[a-zA-Z]\s[a-zA-Z]\s[a-zA-Z]\s[a-zA-Z]\s', line):  # Too many single letters
            continue
        
        # Clean and validate words
        words = line.split()
        clean_words = []
        
        for word in words:
            # Clean word boundaries
            cleaned_word = re.sub(r'^[^\w]+|[^\w]+$', '', word)
            
            if cleaned_word and is_balanced_word(cleaned_word):
                clean_words.append(cleaned_word)
        
        # Check if line is worth keeping
        if clean_words:
            reconstructed_line = ' '.join(clean_words)
            if is_meaningful_line(reconstructed_line):
                clean_lines.append(reconstructed_line)
    
    return '\n'.join(clean_lines)

def perfect_ocr(image_path):
    """OCR with perfect balance of quality and completeness"""
    try:
        image = cv2.imread(str(image_path))
        if image is None:
            return ""
        
        # Optimal preprocessing
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        
        # Light denoising without losing detail
        denoised = cv2.bilateralFilter(gray, 9, 75, 75)
        
        # Adaptive threshold for varying lighting
        thresh = cv2.adaptiveThreshold(denoised, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 11, 2)
        
        # OCR with balanced settings
        config = '--psm 6 -l nld+eng'
        text = pytesseract.image_to_string(thresh, config=config)
        
        return perfect_clean_text(text)
        
    except Exception as e:
        print(f"Error processing {image_path}: {e}")
        return ""

def perfect_batch_extract(input_folder, output_file):
    """Perfect balance extraction for all images"""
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
    all_text.append("PERFECT EXTRACTED TEXT - BALANCED FILTERING")
    all_text.append("=" * 60)
    all_text.append("")
    
    import time
    start_time = time.time()
    
    for i, image_file in enumerate(image_files):
        print(f"Processing {i+1}/{len(image_files)}: {image_file.name}")
        
        extracted_text = perfect_ocr(image_file)
        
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
    all_text.insert(2, f"Perfect clean words: {total_words}")
    all_text.insert(3, f"Processing time: {processing_time:.1f}s")
    all_text.insert(4, "=" * 60)
    
    # Write output
    with open(output_file, 'w', encoding='utf-8') as f:
        f.write('\n'.join(all_text))
    
    print(f"\n🎯 Perfect extraction complete!")
    print(f"📁 Processed: {processed_count}/{len(image_files)} images")
    print(f"📝 Perfect words: {total_words}")
    print(f"⏱️  Processing time: {processing_time:.1f}s")
    print(f"💎 Output saved to: {output_file}")

def main():
    parser = argparse.ArgumentParser(description='Perfect balanced text extraction')
    parser.add_argument('input_folder', help='Folder containing images')
    parser.add_argument('output_file', nargs='?', default='perfect_clean_text.txt',
                       help='Output file (default: perfect_clean_text.txt)')
    
    args = parser.parse_args()
    perfect_batch_extract(args.input_folder, args.output_file)

if __name__ == "__main__":
    main()
