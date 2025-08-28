#!/usr/bin/env python3
"""
Smart Text Extractor with Advanced OCR Noise Filtering
Processes newspaper images and filters out OCR artifacts and nonsense text
"""

import cv2
import pytesseract
import re
import os
from pathlib import Path
import argparse
from collections import Counter

def is_valid_dutch_english_word(word):
    """Check if a word looks like valid Dutch/English text"""
    if len(word) < 2:
        return False
    
    # Convert to lowercase for analysis
    word_lower = word.lower()
    
    # Skip if too many numbers relative to letters
    if sum(c.isdigit() for c in word) > len(word) * 0.6:
        return False
    
    # Skip words with too many consecutive consonants (more than 4)
    consonants = 'bcdfghjklmnpqrstvwxyz'
    consonant_count = 0
    max_consonants = 0
    for char in word_lower:
        if char in consonants:
            consonant_count += 1
            max_consonants = max(max_consonants, consonant_count)
        else:
            consonant_count = 0
    
    if max_consonants > 4:
        return False
    
    # Skip words with too many repeated characters
    char_counts = Counter(word_lower)
    most_common_count = char_counts.most_common(1)[0][1] if char_counts else 0
    if most_common_count > len(word) * 0.6 and len(word) > 3:
        return False
    
    # Skip words that are mostly the same character repeated
    if len(set(word_lower)) == 1 and len(word) > 2:
        return False
    
    # Skip words with strange character patterns
    if re.search(r'[bcdfghjklmnpqrstvwxyz]{5,}', word_lower):
        return False
    
    # Skip words with too many uppercase letters in weird patterns
    upper_count = sum(c.isupper() for c in word)
    if upper_count > 1 and upper_count > len(word) * 0.7 and len(word) > 3:
        # Allow some exceptions like acronyms
        if not word.isupper():
            return False
    
    # Skip words that look like OCR artifacts (mixed case randomly)
    if re.search(r'[a-z][A-Z][a-z][A-Z]', word):
        return False
    
    return True

def is_valid_sentence_fragment(text):
    """Check if a text fragment contains meaningful content"""
    if not text or len(text.strip()) < 3:
        return False
    
    words = text.split()
    if len(words) == 0:
        return False
    
    # Calculate ratio of valid words
    valid_words = [w for w in words if is_valid_dutch_english_word(w)]
    valid_ratio = len(valid_words) / len(words)
    
    # Keep fragments with at least 40% valid words
    if valid_ratio < 0.4:
        return False
    
    # Skip fragments that are mostly single characters
    single_chars = [w for w in words if len(w) == 1]
    if len(single_chars) > len(words) * 0.6:
        return False
    
    return True

def advanced_clean_text(text):
    """Advanced text cleaning to remove OCR artifacts and nonsense"""
    if not text:
        return ""
    
    # Remove obvious OCR artifacts
    text = re.sub(r'[^\w\s\-.,!?:;()€$%&+/]', ' ', text)
    
    # Split into lines and process each
    lines = text.split('\n')
    cleaned_lines = []
    
    for line in lines:
        line = line.strip()
        if not line:
            continue
        
        # Skip lines that are mostly symbols or numbers
        if re.match(r'^[^a-zA-Z]*$', line):
            continue
        
        # Skip lines with too many repeated characters
        if re.search(r'(.)\1{8,}', line):
            continue
        
        # Process words in the line
        words = line.split()
        cleaned_words = []
        
        for word in words:
            # Clean the word
            word = re.sub(r'^[^a-zA-Z0-9]+|[^a-zA-Z0-9]+$', '', word)
            
            if not word:
                continue
            
            # Skip obvious garbage
            if len(word) == 1 and word not in 'IaAO':
                continue
            
            # Check if word is valid
            if is_valid_dutch_english_word(word):
                cleaned_words.append(word)
        
        # Reconstruct line and check if it's meaningful
        if cleaned_words:
            reconstructed_line = ' '.join(cleaned_words)
            if is_valid_sentence_fragment(reconstructed_line):
                cleaned_lines.append(reconstructed_line)
    
    return '\n'.join(cleaned_lines)

def smart_ocr(image_path):
    """OCR with preprocessing optimized for newspaper text"""
    try:
        # Read image
        image = cv2.imread(str(image_path))
        if image is None:
            return ""
        
        # Convert to grayscale
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        
        # Apply slight blur to reduce noise
        blurred = cv2.GaussianBlur(gray, (1, 1), 0)
        
        # Apply threshold to get black text on white background
        _, thresh = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        
        # OCR configuration optimized for text blocks
        config = '--psm 6 -l nld+eng'
        
        # Extract text
        text = pytesseract.image_to_string(thresh, config=config)
        
        return advanced_clean_text(text)
        
    except Exception as e:
        print(f"Error processing {image_path}: {e}")
        return ""

def smart_batch_extract(input_folder, output_file):
    """Extract text from all images with smart filtering"""
    input_path = Path(input_folder)
    
    if not input_path.exists():
        print(f"Error: Input folder {input_folder} does not exist")
        return
    
    # Find all image files
    image_extensions = {'.png', '.jpg', '.jpeg', '.tiff', '.bmp'}
    image_files = [f for f in input_path.glob('*') if f.suffix.lower() in image_extensions]
    
    if not image_files:
        print(f"No image files found in {input_folder}")
        return
    
    # Sort files naturally
    image_files.sort()
    
    print(f"Found {len(image_files)} images to process...")
    
    all_extracted_text = []
    processed_count = 0
    total_words = 0
    
    # Add header
    all_extracted_text.append("SMART EXTRACTED TEXT - ADVANCED FILTERING")
    all_extracted_text.append("=" * 60)
    all_extracted_text.append("")
    
    import time
    start_time = time.time()
    
    for i, image_file in enumerate(image_files):
        print(f"Processing {i+1}/{len(image_files)}: {image_file.name}")
        
        extracted_text = smart_ocr(image_file)
        
        if extracted_text.strip():
            all_extracted_text.append(f"=== {image_file.name} ===")
            all_extracted_text.append(extracted_text)
            all_extracted_text.append("")
            
            # Count words
            word_count = len(extracted_text.split())
            total_words += word_count
            processed_count += 1
    
    end_time = time.time()
    processing_time = end_time - start_time
    
    # Update header with statistics
    all_extracted_text[1] = f"Processed: {processed_count}/{len(image_files)} images"
    all_extracted_text.insert(2, f"Total clean words: {total_words}")
    all_extracted_text.insert(3, f"Processing time: {processing_time:.1f}s")
    all_extracted_text.insert(4, "=" * 60)
    
    # Write to file
    with open(output_file, 'w', encoding='utf-8') as f:
        f.write('\n'.join(all_extracted_text))
    
    print(f"\n✅ Smart extraction complete!")
    print(f"📁 Processed: {processed_count}/{len(image_files)} images")
    print(f"📝 Total clean words: {total_words}")
    print(f"⏱️  Processing time: {processing_time:.1f}s")
    print(f"💾 Output saved to: {output_file}")

def main():
    parser = argparse.ArgumentParser(description='Smart text extraction with advanced filtering')
    parser.add_argument('input_folder', help='Folder containing images to process')
    parser.add_argument('output_file', nargs='?', default='smart_extracted_text.txt', 
                       help='Output text file (default: smart_extracted_text.txt)')
    
    args = parser.parse_args()
    
    smart_batch_extract(args.input_folder, args.output_file)

if __name__ == "__main__":
    main()
