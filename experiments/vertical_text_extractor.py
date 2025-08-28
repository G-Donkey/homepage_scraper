#!/usr/bin/env python3
"""
Simple Text Extractor

Extracts ALL detected text from images using OCR (no filtering rules).
Provides visualization showing where text was detected.

Usage:
    python vertical_text_extractor.py image_path [output_folder]

Example:
    python vertical_text_extractor.py gva_full.png output/
"""

import cv2
import numpy as np
import pytesseract
import json
import time
import argparse
from pathlib import Path


def tesseract_ocr(img_bgr, lang="eng+nl", conf_min=60):
    """Extract text with position information using Tesseract OCR."""
    rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    data = pytesseract.image_to_data(
        rgb, 
        lang=lang, 
        output_type=pytesseract.Output.DICT,
        config='--psm 6'
    )
    
    word_info = []
    for i in range(len(data['level'])):
        if int(data['conf'][i]) > conf_min:
            text = data['text'][i].strip()
            if text:
                word_info.append({
                    'text': text,
                    'x': int(data['left'][i]),
                    'y': int(data['top'][i]),
                    'width': int(data['width'][i]),
                    'height': int(data['height'][i]),
                    'confidence': int(data['conf'][i])
                })
    
    return word_info


def find_vertical_text_blocks(word_info, x_tolerance=20, y_gap_max=50, min_lines=2):
    """Find vertical text blocks by detecting lines with similar X coordinates."""
    if not word_info:
        return []
    
    # Step 1: Group words into lines based on Y coordinate
    lines = []
    words_by_y = sorted(word_info, key=lambda w: w['y'])
    
    current_line = [words_by_y[0]]
    current_y = words_by_y[0]['y']
    
    for word in words_by_y[1:]:
        if abs(word['y'] - current_y) <= 10:  # Same line tolerance
            current_line.append(word)
        else:
            current_line.sort(key=lambda w: w['x'])
            lines.append(current_line)
            current_line = [word]
            current_y = word['y']
    
    if current_line:
        current_line.sort(key=lambda w: w['x'])
        lines.append(current_line)
    
    # Step 2: Split lines by large X gaps (different columns)
    processed_lines = []
    for line in lines:
        if len(line) == 1:
            processed_lines.append(line)
            continue
            
        gaps = []
        for i in range(len(line) - 1):
            gap = line[i+1]['x'] - (line[i]['x'] + line[i]['width'])
            gaps.append(gap)
        
        if gaps:
            median_gap = sorted(gaps)[len(gaps)//2]
            gap_threshold = max(100, median_gap * 3)
            
            current_segment = [line[0]]
            for i, gap in enumerate(gaps):
                if gap > gap_threshold:
                    processed_lines.append(current_segment)
                    current_segment = [line[i+1]]
                else:
                    current_segment.append(line[i+1])
            
            if current_segment:
                processed_lines.append(current_segment)
        else:
            processed_lines.append(line)
    
    # Step 3: Find vertical text blocks with similar starting X coordinates
    text_blocks = []
    
    # Calculate effective start X for each line (handle '+' symbols)
    line_starts = []
    for line in processed_lines:
        if not line:
            continue
            
        first_word = line[0]
        
        # Handle '+' or bullet symbols - use next word's position if available
        if first_word['text'] in ['+', '•', '-', '*'] and len(line) > 1:
            effective_x = line[1]['x']
        else:
            effective_x = first_word['x']
            
        line_starts.append({
            'line': line,
            'start_x': effective_x,
            'start_y': first_word['y'],
            'text': ' '.join(word['text'] for word in line)
        })
    
    # Group lines by similar start X coordinates
    line_starts.sort(key=lambda ls: (ls['start_x'], ls['start_y']))
    
    i = 0
    while i < len(line_starts):
        block_lines = [line_starts[i]]
        current_x = line_starts[i]['start_x']
        current_y = line_starts[i]['start_y']
        
        j = i + 1
        while j < len(line_starts):
            next_line = line_starts[j]
            
            x_diff = abs(next_line['start_x'] - current_x)
            y_diff = next_line['start_y'] - current_y
            
            if x_diff <= x_tolerance and 0 < y_diff <= y_gap_max:
                block_lines.append(next_line)
                current_y = next_line['start_y']
                j += 1
            else:
                break
        
        # Create text block if it has enough lines
        if len(block_lines) >= min_lines:
            block_text = '\n'.join(line['text'] for line in block_lines)
            word_count = sum(len(line['text'].split()) for line in block_lines)
            
            text_blocks.append({
                'text': block_text,
                'start_x': current_x,
                'start_y': block_lines[0]['start_y'],
                'line_count': len(block_lines),
                'word_count': word_count,
                'lines': [line['line'] for line in block_lines]  # Store line info for visualization
            })
        
        i = j if j > i + 1 else i + 1
    
    return text_blocks


def validate_text_block(text_block, min_total_words=4):
    """Validate if a text block meets criteria for meaningful text."""
    return text_block and text_block['word_count'] >= min_total_words


def create_text_detection_visualization(img, word_info, text_blocks, output_folder, filename_base):
    """
    Create visualization showing all detected words.
    
    Args:
        img: Original image (BGR format)
        word_info: List of detected words with position info
        text_blocks: List containing single text block with all words
        output_folder: Path to save visualization images
        filename_base: Base filename for the output files
    """
    h, w = img.shape[:2]
    
    # Colors (BGR format)
    DETECTED_WORD_COLOR = (0, 255, 0)      # Green for all detected words
    WORD_TEXT_COLOR = (255, 255, 255)      # White for word text
    
    # Create visualization: All detected words
    detected_img = img.copy()
    for word in word_info:
        x, y, width, height = word['x'], word['y'], word['width'], word['height']
        cv2.rectangle(detected_img, (x, y), (x + width, y + height), DETECTED_WORD_COLOR, 2)
        
        # Add word text (if space allows)
        if width > 20 and height > 10:  # Only show text for reasonably sized boxes
            # Add background for text readability
            text_size = cv2.getTextSize(word['text'], cv2.FONT_HERSHEY_SIMPLEX, 0.4, 1)[0]
            cv2.rectangle(detected_img, (x, y-15), (x + text_size[0] + 2, y-2), (0, 0, 0), -1)
            cv2.putText(detected_img, word['text'], (x+1, y-5), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.4, WORD_TEXT_COLOR, 1)
    
    # Add title and stats
    stats_text = f"Detected: {len(word_info)} words"
    cv2.rectangle(detected_img, (5, 5), (300, 35), (0, 0, 0), -1)
    cv2.putText(detected_img, "ALL DETECTED TEXT", (10, 25), 
               cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
    cv2.putText(detected_img, stats_text, (10, 50), 
               cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    
    # Save images
    detected_file = output_folder / f"{filename_base}_detected_words.png"
    cv2.imwrite(str(detected_file), detected_img)
    
    # Create simple comparison with original
    comparison_img = np.zeros((h, w*2, 3), dtype=np.uint8)
    comparison_img[:, :w] = img
    comparison_img[:, w:] = detected_img
    
    # Add labels
    cv2.putText(comparison_img, "ORIGINAL", (10, 30), 
               cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
    cv2.putText(comparison_img, "TEXT DETECTION", (w + 10, 30), 
               cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
    
    comparison_file = output_folder / f"{filename_base}_comparison.png"
    cv2.imwrite(str(comparison_file), comparison_img)
    
    return {
        'detected_words': str(detected_file),
        'comparison': str(comparison_file)
    }
    cv2.putText(comparison_img, "EXTRACTED TEXT BLOCKS", (w + 10, 30), 
               cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
    
    # Save images
    detected_path = output_folder / f"{filename_base}_detected_words.png"
    extracted_path = output_folder / f"{filename_base}_extracted_blocks.png"
    comparison_path = output_folder / f"{filename_base}_comparison.png"
    
    cv2.imwrite(str(detected_path), detected_img)
    cv2.imwrite(str(extracted_path), extracted_img)
    cv2.imwrite(str(comparison_path), comparison_img)
    
    return {
        'detected_words_image': str(detected_path),
        'extracted_blocks_image': str(extracted_path),
        'comparison_image': str(comparison_path)
    }


def extract_text_blocks(image_path, output_folder=None):
    """
    Extract all detected words from an image (no filtering rules).
    
    Args:
        image_path: Path to the image file
        output_folder: Optional folder to save results
    
    Returns:
        Dict with all extracted words and statistics
    """
    start_time = time.time()
    
    # Load image
    img = cv2.imread(str(image_path))
    if img is None:
        return {"error": f"Could not load image: {image_path}"}
    
    # Extract words with OCR
    word_info = tesseract_ocr(img, lang="eng+nl", conf_min=60)
    
    if not word_info:
        return {
            "image": str(image_path),
            "status": "no_text",
            "text_blocks": [],
            "all_words": [],
            "total_words": 0,
            "valid_blocks_count": 0,
            "processing_time": time.time() - start_time
        }
    
    # Sort words by position (top to bottom, left to right)
    sorted_words = sorted(word_info, key=lambda w: (w['y'], w['x']))
    
    # Create one big text block with all words
    all_text = ' '.join(word['text'] for word in sorted_words)
    
    text_block = {
        'text': all_text,
        'word_count': len(word_info),
        'words': word_info  # Store individual word info for visualization
    }
    
    # Prepare results
    result = {
        "image": str(image_path),
        "status": "text_detected" if word_info else "no_text",
        "text_blocks": [text_block] if word_info else [],
        "all_words": word_info,
        "total_words": len(word_info),
        "valid_blocks_count": 1 if word_info else 0,
        "processing_time": time.time() - start_time
    }
    
    # Save results if output folder specified
    if output_folder:
        output_folder = Path(output_folder)
        output_folder.mkdir(exist_ok=True)
        
        # Create visualizations
        filename_base = Path(image_path).stem
        visualization_files = create_text_detection_visualization(
            img, word_info, result['text_blocks'], output_folder, filename_base
        )
        result['visualization_files'] = visualization_files
        
        # Save extracted text
        text_file = output_folder / f"{filename_base}_text.txt"
        with open(text_file, 'w', encoding='utf-8') as f:
            if result['text_blocks']:
                f.write(f"All Extracted Words from: {Path(image_path).name}\n")
                f.write("=" * 50 + "\n\n")
                for i, block in enumerate(result['text_blocks'], 1):
                    f.write(f"ALL DETECTED TEXT ({block['word_count']} words):\n")
                    f.write(block['text'])
                    f.write("\n\n")
            else:
                f.write(f"No text found in: {Path(image_path).name}\n")
        
        # Save JSON results
        json_file = output_folder / f"{filename_base}_results.json"
        with open(json_file, 'w', encoding='utf-8') as f:
            # Remove 'words' from blocks for JSON serialization (contains complex objects)
            json_blocks = []
            for block in result['text_blocks']:
                json_block = {k: v for k, v in block.items() if k != 'words'}
                json_blocks.append(json_block)
            
            json_result = result.copy()
            json_result['text_blocks'] = json_blocks
            json.dump(json_result, f, indent=2, ensure_ascii=False)
        
        print(f"📁 Results saved to: {output_folder}/")
        print(f"📸 Visualizations:")
        print(f"   • All detected words: {filename_base}_detected_words.png")
        print(f"   • Extracted blocks: {filename_base}_extracted_blocks.png") 
        print(f"   • Comparison view: {filename_base}_comparison.png")
    
    return result


def main():
    """Command line interface for the text extractor."""
    parser = argparse.ArgumentParser(description='Extract all text from images')
    parser.add_argument('image_path', help='Path to the image file')
    parser.add_argument('output_folder', nargs='?', default=None, 
                       help='Optional output folder for results')
    
    args = parser.parse_args()
    
    image_path = Path(args.image_path)
    if not image_path.exists():
        print(f"Error: Image file not found: {image_path}")
        return
    
    print(f"📰 Extracting all text from: {image_path.name}")
    print("=" * 50)
    
    result = extract_text_blocks(image_path, args.output_folder)
    
    if "error" in result:
        print(f"❌ {result['error']}")
        return
    
    print(f"Status: {result['status']}")
    print(f"Total words detected: {result['total_words']}")
    print(f"Processing time: {result['processing_time']:.2f}s")
    
    if result['total_words'] > 0:
        print(f"\n📋 All Extracted Text:")
        for block in result['text_blocks']:
            preview = block['text'][:200]
            if len(block['text']) > 200:
                preview += "..."
            print(f"  \"{preview}\"")
    else:
        print("No text detected in the image.")


if __name__ == "__main__":
    main()
