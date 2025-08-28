#!/usr/bin/env python3
"""
Quick Tesseract Parameter Tester
===============================

Eenvoudige versie voor snelle parameter tests en vergelijkingen.
"""

import os
import sys
import glob
import json
import pandas as pd
import cv2
import pytesseract
from pathlib import Path
import datetime

def find_images(folder, pattern='*.png'):
    """Vind afbeeldingen in folder"""
    folder = Path(folder)
    extensions = ['*.png', '*.jpg', '*.jpeg', '*.webp', '*.bmp']
    files = []
    for ext in extensions:
        files.extend(folder.glob(ext))
    return sorted(files)

def preprocess_image(image_path, to_gray=True, do_threshold=False, upscale=1.0):
    """Basis preprocessing"""
    img = cv2.imread(str(image_path))
    if img is None:
        return None
    
    if upscale != 1.0:
        new_width = int(img.shape[1] * upscale)
        new_height = int(img.shape[0] * upscale)
        img = cv2.resize(img, (new_width, new_height), interpolation=cv2.INTER_CUBIC)
    
    if to_gray:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    
    if do_threshold and len(img.shape) == 2:
        _, img = cv2.threshold(img, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    
    return img

def test_ocr_config(image_path, psm=6, oem=3, **preprocessing_args):
    """Test een OCR configuratie"""
    try:
        img = preprocess_image(image_path, **preprocessing_args)
        if img is None:
            return None
        
        config = f"--oem {oem} --psm {psm}"
        
        # OCR uitvoeren
        text = pytesseract.image_to_string(img, lang='nld', config=config)
        data = pytesseract.image_to_data(img, lang='nld', config=config, 
                                        output_type=pytesseract.Output.DATAFRAME)
        
        # Statistieken
        valid_data = data[data['text'].astype(str).str.strip() != '']
        if len(valid_data) > 0:
            avg_conf = valid_data['conf'].mean()
            word_count = len(valid_data)
            high_conf = len(valid_data[valid_data['conf'] > 80])
        else:
            avg_conf = 0
            word_count = 0
            high_conf = 0
        
        return {
            'psm': psm,
            'oem': oem,
            'preprocessing': preprocessing_args,
            'text': text.strip(),
            'avg_confidence': avg_conf,
            'word_count': word_count,
            'high_confidence_words': high_conf,
            'text_length': len(text.strip())
        }
    
    except Exception as e:
        print(f"❌ Error: {e}")
        return None

def quick_parameter_test(input_folder, output_folder="quick_test_results"):
    """Snelle test van verschillende parameters"""
    print("🚀 Quick Parameter Test")
    print("="*30)
    
    # Setup output
    output_path = Path(output_folder)
    timestamp = datetime.datetime.now().strftime('%Y%m%d_%H%M%S')
    output_path = output_path / f"quick_test_{timestamp}"
    output_path.mkdir(parents=True, exist_ok=True)
    
    # Vind afbeeldingen
    images = find_images(input_folder)[:5]  # Limiteer tot 5 voor snelheid
    if not images:
        print("❌ Geen afbeeldingen gevonden")
        return
    
    print(f"📁 Testen met {len(images)} afbeeldingen")
    
    # Test configuraties
    configs = [
        # Basis configuraties
        {'psm': 6, 'oem': 3, 'to_gray': True, 'do_threshold': False, 'upscale': 1.0},
        {'psm': 7, 'oem': 3, 'to_gray': True, 'do_threshold': False, 'upscale': 1.0},
        {'psm': 11, 'oem': 3, 'to_gray': True, 'do_threshold': False, 'upscale': 1.0},
        
        # Met preprocessing variaties
        {'psm': 6, 'oem': 1, 'to_gray': True, 'do_threshold': False, 'upscale': 1.0},
        {'psm': 6, 'oem': 3, 'to_gray': True, 'do_threshold': True, 'upscale': 1.0},
        {'psm': 6, 'oem': 3, 'to_gray': True, 'do_threshold': False, 'upscale': 2.0},
        
        # Beste combinaties
        {'psm': 7, 'oem': 1, 'to_gray': True, 'do_threshold': True, 'upscale': 1.5},
        {'psm': 11, 'oem': 1, 'to_gray': True, 'do_threshold': False, 'upscale': 2.0},
    ]
    
    all_results = []
    
    # Test elke afbeelding met elke configuratie
    for i, image_path in enumerate(images):
        print(f"\n📷 [{i+1}/{len(images)}] {image_path.name}")
        
        for j, config in enumerate(configs):
            result = test_ocr_config(image_path, **config)
            if result:
                result['image'] = image_path.name
                result['config_id'] = j + 1
                all_results.append(result)
                print(f"   Config {j+1}: {result['word_count']} woorden, conf: {result['avg_confidence']:.1f}")
    
    # Sla resultaten op
    if all_results:
        # CSV voor overzicht
        df = pd.DataFrame(all_results)
        csv_path = output_path / "parameter_comparison.csv"
        df.to_csv(csv_path, index=False)
        
        # JSON voor details
        json_path = output_path / "detailed_results.json"
        with open(json_path, 'w', encoding='utf-8') as f:
            json.dump(all_results, f, indent=2, ensure_ascii=False)
        
        # Summary per afbeelding
        summary = []
        for image_name in df['image'].unique():
            image_results = df[df['image'] == image_name]
            best_idx = image_results['avg_confidence'].idxmax()
            best = df.loc[best_idx]
            
            summary.append({
                'image': image_name,
                'best_config_id': best['config_id'],
                'best_psm': best['psm'],
                'best_oem': best['oem'],
                'best_confidence': best['avg_confidence'],
                'best_word_count': best['word_count'],
                'total_configs_tested': len(image_results)
            })
        
        summary_df = pd.DataFrame(summary)
        summary_path = output_path / "best_configs_summary.csv"
        summary_df.to_csv(summary_path, index=False)
        
        # Tekst output voor elke afbeelding
        for image_name in df['image'].unique():
            image_results = df[df['image'] == image_name]
            best_result = image_results.loc[image_results['avg_confidence'].idxmax()]
            
            text_path = output_path / f"{Path(image_name).stem}_best_text.txt"
            with open(text_path, 'w', encoding='utf-8') as f:
                f.write(f"Afbeelding: {image_name}\n")
                f.write(f"Beste configuratie: PSM {best_result['psm']}, OEM {best_result['oem']}\n")
                f.write(f"Confidence: {best_result['avg_confidence']:.1f}\n")
                f.write(f"Woorden: {best_result['word_count']}\n")
                f.write("="*50 + "\n\n")
                f.write(best_result['text'])
        
        print(f"\n✅ Resultaten opgeslagen in: {output_path}")
        print(f"📊 {len(all_results)} totale tests uitgevoerd")
        print(f"📈 Gemiddelde confidence: {df['avg_confidence'].mean():.1f}")
        print(f"📝 Totaal woorden gevonden: {df['word_count'].sum()}")
        
        # Toon beste configuratie overall
        overall_best = df.loc[df['avg_confidence'].idxmax()]
        print(f"\n🏆 Beste configuratie overall:")
        print(f"   📷 Afbeelding: {overall_best['image']}")
        print(f"   ⚙️  PSM: {overall_best['psm']}, OEM: {overall_best['oem']}")
        print(f"   📊 Confidence: {overall_best['avg_confidence']:.1f}")
        print(f"   📝 Woorden: {overall_best['word_count']}")

def main():
    if len(sys.argv) < 2:
        print("Gebruik: python quick_tesseract_test.py <input_folder> [output_folder]")
        print("Voorbeeld: python quick_tesseract_test.py ./adaptive_splits quick_results")
        sys.exit(1)
    
    input_folder = sys.argv[1]
    output_folder = sys.argv[2] if len(sys.argv) > 2 else "quick_test_results"
    
    if not os.path.exists(input_folder):
        print(f"❌ Input folder niet gevonden: {input_folder}")
        sys.exit(1)
    
    quick_parameter_test(input_folder, output_folder)

if __name__ == "__main__":
    main()
