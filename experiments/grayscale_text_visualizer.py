#!/usr/bin/env python3
"""
Grayscale Text Detection Visualizer
Visualizes what text is detected and extracted from images.
Creates output folder with original image, detection overlay, and extracted text.
"""

import cv2
import numpy as np
import pytesseract
from PIL import Image, ImageDraw, ImageFont
import argparse
from pathlib import Path
import json

def analyze_word_colors(img, word_box):
    """
    Analyze the color properties of a single word and return detailed information.
    """
    x, y, w, h = word_box
    word_region = img[max(0, y-2):min(img.shape[0], y+h+2), 
                     max(0, x-2):min(img.shape[1], x+w+2)]
    
    if word_region.size == 0:
        return None
    
    # Convert to grayscale to identify text pixels
    gray = cv2.cvtColor(word_region, cv2.COLOR_BGR2GRAY)
    
    # Try different thresholding methods to find text pixels
    text_pixel_mask = None
    
    # Try adaptive threshold first
    try:
        adaptive_thresh = cv2.adaptiveThreshold(
            gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 11, 2
        )
        if np.sum(adaptive_thresh > 0) > 5:
            text_pixel_mask = adaptive_thresh
    except:
        pass
    
    # Fallback to Otsu
    if text_pixel_mask is None:
        try:
            _, otsu_thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
            if np.sum(otsu_thresh > 0) > 5:
                text_pixel_mask = otsu_thresh
        except:
            pass
    
    # Final fallback
    if text_pixel_mask is None:
        _, text_pixel_mask = cv2.threshold(gray, 127, 255, cv2.THRESH_BINARY_INV)
    
    # Get text pixels
    text_pixel_positions = np.where(text_pixel_mask > 0)
    
    if len(text_pixel_positions[0]) == 0:
        return None
    
    # Extract RGB values of text pixels
    word_text_pixels = word_region[text_pixel_positions]
    
    if len(word_text_pixels) == 0:
        return None
    
    # Calculate color statistics
    mean_color = np.mean(word_text_pixels, axis=0)
    std_b = np.std(word_text_pixels[:, 0])
    std_g = np.std(word_text_pixels[:, 1]) 
    std_r = np.std(word_text_pixels[:, 2])
    max_std = max(std_b, std_g, std_r)
    
    # Get color range
    min_color = np.min(word_text_pixels, axis=0)
    max_color = np.max(word_text_pixels, axis=0)
    
    return {
        'mean_color_bgr': mean_color,
        'mean_color_rgb': [mean_color[2], mean_color[1], mean_color[0]],  # Convert BGR to RGB
        'std_deviation': [std_r, std_g, std_b],
        'max_std': max_std,
        'color_range_bgr': [min_color, max_color],
        'color_range_rgb': [[max_color[2], max_color[1], max_color[0]], 
                           [min_color[2], min_color[1], min_color[0]]],
        'num_pixels': len(word_text_pixels),
        'is_uniform': max_std <= 40
    }

def is_uniform_color_text_detailed(img, word_boxes, color_variance_threshold=40):
    """
    Enhanced version that returns detailed analysis for each word.
    """
    if not word_boxes:
        return False, []
    
    word_analyses = []
    line_is_uniform = True
    
    for i, box in enumerate(word_boxes):
        word_analysis = analyze_word_colors(img, box)
        
        if word_analysis is None:
            word_analyses.append({
                'word_index': i,
                'status': 'no_text_found',
                'reason': 'No text pixels detected',
                'is_uniform': False
            })
            line_is_uniform = False
            continue
        
        is_word_uniform = word_analysis['max_std'] <= color_variance_threshold
        
        if not is_word_uniform:
            line_is_uniform = False
            reason = f"High color variation (std: {word_analysis['max_std']:.1f} > {color_variance_threshold})"
        else:
            reason = f"Uniform color (std: {word_analysis['max_std']:.1f})"
        
        word_analyses.append({
            'word_index': i,
            'status': 'uniform' if is_word_uniform else 'gradient',
            'reason': reason,
            'is_uniform': is_word_uniform,
            'color_info': word_analysis
        })
    
    return line_is_uniform, word_analyses

def analyze_and_visualize_image(img_path, output_folder):
    """
    Analyze image and create visualization with detection results.
    """
    try:
        # Read image
        img = cv2.imread(str(img_path))
        if img is None:
            return None
        
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        pil_img = Image.fromarray(rgb)
        
        # Get OCR data with bounding boxes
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
        
        # Create visualization
        draw = ImageDraw.Draw(pil_img)
        
        # Analyze each line
        extracted_text_parts = []
        detection_results = []
        
        for line_num, line_data in lines.items():
            if len(line_data['words']) == 0:
                continue
                
            line_text = ' '.join(line_data['text'])
            is_uniform, word_analyses = is_uniform_color_text_detailed(img, line_data['boxes'])
            
            # Color coding: Green for extracted (uniform), Red for rejected (non-uniform)
            box_color = (0, 255, 0) if is_uniform else (255, 0, 0)  # Green or Red
            text_color = (0, 200, 0) if is_uniform else (200, 0, 0)  # Darker green or red
            
            # Draw bounding boxes around each word with individual color coding
            for i, box in enumerate(line_data['boxes']):
                x, y, w, h = box
                
                # Get individual word analysis if available
                word_color = box_color  # Default to line color
                if i < len(word_analyses):
                    word_analysis = word_analyses[i]
                    if word_analysis['is_uniform']:
                        word_color = (0, 255, 0)  # Green for uniform words
                    else:
                        word_color = (255, 0, 0)  # Red for non-uniform words
                
                # Draw rectangle
                draw.rectangle([x, y, x+w, y+h], outline=word_color, width=2)
                
                # Add small color info for rejected words
                if i < len(word_analyses) and not word_analyses[i]['is_uniform']:
                    try:
                        font_small = ImageFont.truetype("/System/Library/Fonts/Arial.ttf", 8)
                    except:
                        font_small = ImageFont.load_default()
                    
                    if 'color_info' in word_analyses[i]:
                        std_val = word_analyses[i]['color_info']['max_std']
                        draw.text((x, y+h+2), f"std:{std_val:.0f}", fill=(255, 0, 0), font=font_small)
            
            # Add text label above the first box with detailed reason
            if line_data['boxes']:
                first_box = line_data['boxes'][0]
                x, y = first_box[0], first_box[1]
                
                if is_uniform:
                    status = "✅ EXTRACTED"
                    detail = f"All {len(word_analyses)} words uniform"
                else:
                    status = "❌ REJECTED"
                    non_uniform_count = sum(1 for wa in word_analyses if not wa['is_uniform'])
                    detail = f"{non_uniform_count}/{len(word_analyses)} words have gradients"
                
                try:
                    font = ImageFont.truetype("/System/Library/Fonts/Arial.ttf", 12)
                    font_small = ImageFont.truetype("/System/Library/Fonts/Arial.ttf", 10)
                except:
                    font = ImageFont.load_default()
                    font_small = ImageFont.load_default()
                
                draw.text((x, max(0, y-35)), status, fill=text_color, font=font)
                draw.text((x, max(0, y-20)), detail, fill=text_color, font=font_small)
            
        # Convert numpy arrays to lists for JSON serialization
        serializable_word_analyses = []
        for wa in word_analyses:
            serializable_wa = {
                'word_index': wa['word_index'],
                'status': wa['status'],
                'reason': wa['reason'],
                'is_uniform': bool(wa['is_uniform'])
            }
            
            if 'color_info' in wa:
                ci = wa['color_info']
                serializable_wa['color_info'] = {
                    'mean_color_bgr': [float(x) for x in ci['mean_color_bgr']],
                    'mean_color_rgb': [float(x) for x in ci['mean_color_rgb']],
                    'std_deviation': [float(x) for x in ci['std_deviation']],
                    'max_std': float(ci['max_std']),
                    'color_range_bgr': [[float(x) for x in ci['color_range_bgr'][0]], 
                                       [float(x) for x in ci['color_range_bgr'][1]]],
                    'color_range_rgb': [[float(x) for x in ci['color_range_rgb'][0]], 
                                       [float(x) for x in ci['color_range_rgb'][1]]],
                    'num_pixels': int(ci['num_pixels']),
                    'is_uniform': bool(ci['is_uniform'])
                }
            
            serializable_word_analyses.append(serializable_wa)
        
        # Store results with detailed analysis
        detection_results.append({
            'line_num': line_num,
            'text': line_text.strip(),
            'is_uniform': bool(is_uniform),
            'status': 'extracted' if is_uniform else 'rejected',
            'boxes': line_data['boxes'],
            'word_analyses': serializable_word_analyses,
            'rejection_summary': {
                'total_words': len(word_analyses),
                'uniform_words': sum(1 for wa in word_analyses if wa['is_uniform']),
                'gradient_words': sum(1 for wa in word_analyses if not wa['is_uniform'])
            } if word_analyses else None
        })
        
        if is_uniform:
            extracted_text_parts.append(line_text.strip())
        
        # Save results
        img_name = img_path.stem
        output_subfolder = output_folder / img_name
        output_subfolder.mkdir(parents=True, exist_ok=True)
        
        # 1. Save original image
        original_path = output_subfolder / f"{img_name}_original.png"
        pil_original = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        pil_original.save(original_path)
        
        # 2. Save visualization with detection overlay
        viz_path = output_subfolder / f"{img_name}_detection.png"
        pil_img.save(viz_path)
        
        # 3. Save extracted text
        extracted_text = ' '.join(extracted_text_parts) if extracted_text_parts else ""
        text_path = output_subfolder / f"{img_name}_extracted.txt"
        with open(text_path, 'w', encoding='utf-8') as f:
            f.write(extracted_text)
        
        # 4. Save detailed analysis JSON
        analysis_path = output_subfolder / f"{img_name}_analysis.json"
        analysis_data = {
            'image_name': img_name,
            'total_lines_detected': len(detection_results),
            'lines_extracted': len(extracted_text_parts),
            'lines_rejected': len(detection_results) - len(extracted_text_parts),
            'extracted_text': extracted_text,
            'detection_details': detection_results
        }
        
        with open(analysis_path, 'w', encoding='utf-8') as f:
            json.dump(analysis_data, f, indent=2, ensure_ascii=False)
        
        return {
            'image_name': img_name,
            'extracted_count': len(extracted_text_parts),
            'total_count': len(detection_results),
            'extracted_text': extracted_text
        }
        
    except Exception as e:
        print(f"❌ Error processing {img_path.name}: {e}")
        return None

def create_summary_visualization(results, output_folder):
    """Create a summary HTML file with all results."""
    html_content = """
<!DOCTYPE html>
<html>
<head>
    <title>Uniform Color Text Detection Results</title>
    <style>
        body { font-family: Arial, sans-serif; margin: 20px; }
        .result { border: 1px solid #ccc; margin: 10px 0; padding: 15px; }
        .extracted { border-left: 5px solid green; }
        .rejected { border-left: 5px solid red; }
        .stats { background: #f5f5f5; padding: 10px; margin: 10px 0; }
        img { max-width: 400px; margin: 10px; }
        .word-analysis { margin: 5px 0; padding: 8px; background: #f0f0f0; border-radius: 4px; }
        .word-uniform { border-left: 3px solid green; }
        .word-gradient { border-left: 3px solid red; }
        .color-info { font-family: monospace; font-size: 12px; }
        .color-swatch { display: inline-block; width: 20px; height: 20px; border: 1px solid #ccc; margin-right: 5px; }
    </style>
</head>
<body>
    <h1>Uniform Color Text Detection Results</h1>
"""
    
    total_images = len(results)
    total_extracted = sum(1 for r in results if r and r['extracted_count'] > 0)
    
    html_content += f"""
    <div class="stats">
        <h2>Summary</h2>
        <p><strong>Total Images:</strong> {total_images}</p>
        <p><strong>Images with Extracted Text:</strong> {total_extracted}</p>
        <p><strong>Images with No Text:</strong> {total_images - total_extracted}</p>
    </div>
"""
    
    for result in results:
        if result:
            img_name = result['image_name']
            status_class = "extracted" if result['extracted_count'] > 0 else "rejected"
            
            html_content += f"""
    <div class="result {status_class}">
        <h3>{img_name}</h3>
        <p><strong>Extracted:</strong> {result['extracted_count']} lines | 
           <strong>Total Detected:</strong> {result['total_count']} lines</p>
        
        <div style="display: flex; flex-wrap: wrap;">
            <div>
                <h4>Original</h4>
                <img src="{img_name}/{img_name}_original.png" alt="Original">
            </div>
            <div>
                <h4>Detection Overlay</h4>
                <img src="{img_name}/{img_name}_detection.png" alt="Detection">
                <p><em>Green = Extracted (uniform color), Red = Rejected (mixed colors)</em></p>
            </div>
        </div>
        
        <div class="text-sample">
            <h4>Extracted Text:</h4>
            <p>{result['extracted_text'] if result['extracted_text'] else '<em>No uniform color text found</em>'}</p>
        </div>
        
        <div class="analysis-details">
            <h4>Detailed Analysis:</h4>"""
            
            # Add detailed word analysis for rejected lines
            for detail in result.get('detection_details', []):
                if not detail.get('is_uniform', True):
                    html_content += f"""
            <div class="word-analysis">
                <strong>Line {detail['line_num']}: "{detail['text']}"</strong> - {detail['status'].upper()}<br>"""
                    
                    if 'word_analyses' in detail:
                        for i, word_analysis in enumerate(detail['word_analyses']):
                            word_class = "word-uniform" if word_analysis['is_uniform'] else "word-gradient"
                            html_content += f"""
                <div class="{word_class}">
                    <strong>Word {i+1}:</strong> {word_analysis['status']} - {word_analysis['reason']}<br>"""
                            
                            if 'color_info' in word_analysis:
                                color_info = word_analysis['color_info']
                                mean_rgb = [int(c) for c in color_info['mean_color_rgb']]
                                color_hex = f"#{mean_rgb[0]:02x}{mean_rgb[1]:02x}{mean_rgb[2]:02x}"
                                
                                html_content += f"""
                    <div class="color-info">
                        <span class="color-swatch" style="background-color: {color_hex};"></span>
                        Mean Color: RGB({mean_rgb[0]}, {mean_rgb[1]}, {mean_rgb[2]})<br>
                        Color Std: R={color_info['std_deviation'][0]:.1f}, G={color_info['std_deviation'][1]:.1f}, B={color_info['std_deviation'][2]:.1f}<br>
                        Max Std: {color_info['max_std']:.1f} (threshold: 40.0)<br>
                        Text Pixels: {color_info['num_pixels']}
                    </div>"""
                            html_content += "</div>"
                    html_content += "</div>"
            
            html_content += """
        </div>
    </div>
"""
    
    html_content += """
</body>
</html>
"""
    
    summary_path = output_folder / "detection_summary.html"
    with open(summary_path, 'w', encoding='utf-8') as f:
        f.write(html_content)
    
    return summary_path

def main():
    parser = argparse.ArgumentParser(description='Visualize uniform color text detection and extraction')
    parser.add_argument('input_folder', help='Folder containing PNG images')
    parser.add_argument('output_folder', nargs='?', default='detection_results',
                       help='Output folder for results (default: detection_results)')
    parser.add_argument('--limit', type=int, help='Limit number of images to process (for testing)')
    
    args = parser.parse_args()
    
    input_folder = Path(args.input_folder)
    output_folder = Path(args.output_folder)
    
    # Create output folder
    output_folder.mkdir(parents=True, exist_ok=True)
    
    # Get all PNG files
    image_files = sorted(input_folder.glob("*.png"))
    
    if args.limit:
        image_files = image_files[:args.limit]
    
    if not image_files:
        print(f"❌ No PNG images found in {input_folder}")
        return
    
    print(f"🔍 Processing {len(image_files)} images...")
    print(f"📁 Output folder: {output_folder}")
    
    results = []
    
    for i, img_path in enumerate(image_files, 1):
        print(f"[{i:3d}/{len(image_files)}] {img_path.name} ... ", end="", flush=True)
        
        result = analyze_and_visualize_image(img_path, output_folder)
        results.append(result)
        
        if result:
            if result['extracted_count'] > 0:
                print(f"✅ ({result['extracted_count']}/{result['total_count']} lines extracted)")
            else:
                print(f"⚪ (0/{result['total_count']} lines extracted)")
        else:
            print("❌ (error)")
    
    # Create summary
    print(f"\n📊 Creating summary...")
    summary_path = create_summary_visualization(results, output_folder)
    
    successful_results = [r for r in results if r]
    total_extracted = sum(r['extracted_count'] for r in successful_results)
    total_detected = sum(r['total_count'] for r in successful_results)
    
    print(f"\n✅ Complete!")
    print(f"📁 Results saved to: {output_folder}")
    print(f"📊 Summary: {summary_path}")
    print(f"📈 Statistics:")
    print(f"   - {len(successful_results)}/{len(image_files)} images processed successfully")
    print(f"   - {total_extracted}/{total_detected} text lines extracted")
    print(f"   - {len([r for r in successful_results if r['extracted_count'] > 0])} images had extractable text")

if __name__ == "__main__":
    main()
