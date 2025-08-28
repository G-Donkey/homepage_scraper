#!/usr/bin/env python3
"""
Batch Text Extractor

Processes all images in the adaptive_splits folder and extracts text from each one.
Creates a comprehensive summary of all extracted text.

Usage:
    python batch_text_extractor.py [output_folder]

Example:
    python batch_text_extractor.py batch_results/
"""

import os
import json
import time
import argparse
from pathlib import Path
from experiments.vertical_text_extractor import extract_text_blocks


def process_all_images(input_folder, output_folder):
    """
    Process all PNG images in the input folder.
    
    Args:
        input_folder: Path to folder containing images
        output_folder: Path to save results
    
    Returns:
        Dict with batch processing results
    """
    input_folder = Path(input_folder)
    output_folder = Path(output_folder)
    output_folder.mkdir(exist_ok=True)
    
    # Find all PNG images
    image_files = sorted(input_folder.glob("*.png"))
    
    if not image_files:
        return {"error": f"No PNG images found in {input_folder}"}
    
    print(f"🔍 Found {len(image_files)} images to process")
    print(f"📁 Output folder: {output_folder}")
    print("=" * 60)
    
    # Process each image
    results = []
    successful = 0
    total_words = 0
    start_time = time.time()
    
    for i, image_path in enumerate(image_files, 1):
        print(f"[{i:3d}/{len(image_files)}] Processing: {image_path.name}", end=" ... ")
        
        try:
            result = extract_text_blocks(image_path, output_folder)
            
            if "error" in result:
                print(f"❌ ERROR: {result['error']}")
                result['filename'] = image_path.name
                result['success'] = False
            else:
                words_found = result['total_words']
                total_words += words_found
                successful += 1
                result['filename'] = image_path.name
                result['success'] = True
                
                # Show preview of extracted text
                if result['text_blocks']:
                    preview = result['text_blocks'][0]['text'][:50]
                    if len(result['text_blocks'][0]['text']) > 50:
                        preview += "..."
                    print(f"✅ {words_found} words: \"{preview}\"")
                else:
                    print(f"✅ {words_found} words (empty)")
            
            results.append(result)
            
        except Exception as e:
            print(f"❌ EXCEPTION: {str(e)}")
            results.append({
                'filename': image_path.name,
                'success': False,
                'error': str(e),
                'total_words': 0
            })
    
    # Create summary
    processing_time = time.time() - start_time
    
    summary = {
        'batch_info': {
            'total_images': len(image_files),
            'successful': successful,
            'failed': len(image_files) - successful,
            'total_words_extracted': total_words,
            'processing_time': processing_time,
            'avg_time_per_image': processing_time / len(image_files),
            'input_folder': str(input_folder),
            'output_folder': str(output_folder)
        },
        'results': results
    }
    
    return summary


def save_batch_summary(summary, output_folder):
    """Save comprehensive batch summary files."""
    output_folder = Path(output_folder)
    
    # Save detailed JSON
    json_file = output_folder / "batch_summary.json"
    with open(json_file, 'w', encoding='utf-8') as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    
    # Save readable text summary
    summary_file = output_folder / "batch_summary.txt"
    with open(summary_file, 'w', encoding='utf-8') as f:
        info = summary['batch_info']
        
        f.write("BATCH TEXT EXTRACTION SUMMARY\n")
        f.write("=" * 50 + "\n\n")
        
        f.write(f"📊 STATISTICS:\n")
        f.write(f"   Total images processed: {info['total_images']}\n")
        f.write(f"   Successful extractions: {info['successful']}\n")
        f.write(f"   Failed extractions: {info['failed']}\n")
        f.write(f"   Total words extracted: {info['total_words_extracted']}\n")
        f.write(f"   Processing time: {info['processing_time']:.2f}s\n")
        f.write(f"   Average per image: {info['avg_time_per_image']:.2f}s\n\n")
        
        f.write(f"📁 FOLDERS:\n")
        f.write(f"   Input: {info['input_folder']}\n")
        f.write(f"   Output: {info['output_folder']}\n\n")
        
        f.write("📋 DETAILED RESULTS:\n")
        f.write("-" * 50 + "\n")
        
        for result in summary['results']:
            if result['success']:
                text_preview = ""
                if result.get('text_blocks') and result['text_blocks']:
                    text_preview = result['text_blocks'][0]['text'][:80]
                    if len(result['text_blocks'][0]['text']) > 80:
                        text_preview += "..."
                
                f.write(f"✅ {result['filename']}: {result['total_words']} words\n")
                if text_preview:
                    f.write(f"   \"{text_preview}\"\n")
            else:
                f.write(f"❌ {result['filename']}: FAILED - {result.get('error', 'Unknown error')}\n")
            f.write("\n")
    
    # Save words-only file (all extracted text concatenated)
    all_text_file = output_folder / "all_extracted_text.txt"
    with open(all_text_file, 'w', encoding='utf-8') as f:
        f.write("ALL EXTRACTED TEXT FROM BATCH PROCESSING\n")
        f.write("=" * 50 + "\n\n")
        
        for result in summary['results']:
            if result['success'] and result.get('text_blocks'):
                f.write(f"=== {result['filename']} ===\n")
                for block in result['text_blocks']:
                    f.write(block['text'])
                    f.write("\n")
                f.write("\n")
    
    return {
        'json_summary': str(json_file),
        'text_summary': str(summary_file),
        'all_text': str(all_text_file)
    }


def main():
    """Command line interface for batch processing."""
    parser = argparse.ArgumentParser(description='Batch process images for text extraction')
    parser.add_argument('--input', '-i', default='adaptive_splits', 
                       help='Input folder containing images (default: adaptive_splits)')
    parser.add_argument('--output', '-o', default='batch_text_results', 
                       help='Output folder for results (default: batch_text_results)')
    
    args = parser.parse_args()
    
    input_folder = Path(args.input)
    if not input_folder.exists():
        print(f"❌ Error: Input folder not found: {input_folder}")
        return
    
    print("🚀 BATCH TEXT EXTRACTION")
    print("=" * 60)
    print(f"📂 Input folder: {input_folder}")
    print(f"📁 Output folder: {args.output}")
    print()
    
    # Process all images
    summary = process_all_images(input_folder, args.output)
    
    if "error" in summary:
        print(f"❌ {summary['error']}")
        return
    
    # Save summary files
    print("\n" + "=" * 60)
    print("💾 Saving batch summary...")
    summary_files = save_batch_summary(summary, args.output)
    
    # Print final statistics
    info = summary['batch_info']
    print("\n🎉 BATCH PROCESSING COMPLETE!")
    print("=" * 60)
    print(f"📊 FINAL STATISTICS:")
    print(f"   ✅ Successfully processed: {info['successful']}/{info['total_images']} images")
    print(f"   📝 Total words extracted: {info['total_words_extracted']}")
    print(f"   ⏱️  Total processing time: {info['processing_time']:.1f}s")
    print(f"   📈 Average per image: {info['avg_time_per_image']:.2f}s")
    
    if info['failed'] > 0:
        print(f"   ❌ Failed: {info['failed']} images")
    
    print(f"\n📁 SUMMARY FILES CREATED:")
    print(f"   📋 Summary report: {Path(summary_files['text_summary']).name}")
    print(f"   📊 Detailed data: {Path(summary_files['json_summary']).name}")
    print(f"   📝 All text: {Path(summary_files['all_text']).name}")
    print(f"   🖼️  Individual results: {info['successful']} sets of image files")
    
    print(f"\n📂 All results saved to: {info['output_folder']}")


if __name__ == "__main__":
    main()
