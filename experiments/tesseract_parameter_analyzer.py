#!/usr/bin/env python3
"""
Minimaal Tesseract Parameter Analyzer Script
===========================================

Dit script voert een uitgebreide analyse uit van alle Tesseract parameters
en slaat de resultaten op in een georganiseerde folder structuur.

Gebruik: python tesseract_parameter_analyzer.py <input_folder> [output_folder]
"""

import os
import sys
import glob
import json
import csv
import datetime
from pathlib import Path

# Required imports
import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import pytesseract
from PIL import Image

# Configuration
plt.rcParams['figure.figsize'] = (15, 8)
plt.rcParams['font.size'] = 10

class TesseractAnalyzer:
    def __init__(self, input_folder, output_folder="tesseract_analysis_results"):
        self.input_folder = Path(input_folder)
        self.output_folder = Path(output_folder)
        self.setup_output_folder()
        
        # Detecteer beschikbare talen
        self.available_lang = self.detect_available_language()
        print(f"🌍 Gebruikte taal: {self.available_lang}")
        
        # Parameter grid voor comprehensive testing
        self.parameter_grid = {
            'psm': [3, 6, 7, 8, 11, 12, 13],
            'oem': [0, 1, 2, 3],
            'to_gray': [True, False],
            'do_threshold': [True, False],
            'upscale': [1.0, 1.5, 2.0],
            'blur_ksize': [0, 3, 5]
        }
        
        # Preprocessing configuraties
        self.preprocessing_configs = [
            {'name': 'original', 'to_gray': False, 'do_threshold': False, 'upscale': 1.0, 'blur_ksize': 0},
            {'name': 'grayscale_only', 'to_gray': True, 'do_threshold': False, 'upscale': 1.0, 'blur_ksize': 0},
            {'name': 'grayscale_threshold', 'to_gray': True, 'do_threshold': True, 'upscale': 1.0, 'blur_ksize': 0},
            {'name': 'grayscale_2x_upscale', 'to_gray': True, 'do_threshold': False, 'upscale': 2.0, 'blur_ksize': 0},
            {'name': 'full_preprocessing', 'to_gray': True, 'do_threshold': True, 'upscale': 2.0, 'blur_ksize': 3},
            {'name': 'blur_only', 'to_gray': True, 'do_threshold': False, 'upscale': 1.0, 'blur_ksize': 5},
        ]

    def setup_output_folder(self):
        """Maak output folder structuur"""
        timestamp = datetime.datetime.now().strftime('%Y%m%d_%H%M%S')
        self.output_folder = self.output_folder / f"analysis_{timestamp}"
        
        # Maak subfolders
        folders = [
            'preprocessing_steps',
            'ocr_visualizations',
            'parameter_comparisons',
            'grid_search_results',
            'summary_reports'
        ]
        
        for folder in folders:
            (self.output_folder / folder).mkdir(parents=True, exist_ok=True)
        
        print(f"✅ Output folder gemaakt: {self.output_folder}")

    def detect_available_language(self):
        """Detecteer beste beschikbare taal voor OCR"""
        try:
            # Probeer beschikbare talen op te halen
            langs_output = pytesseract.get_languages()
            available_langs = [lang for lang in langs_output if lang not in ['osd', 'snum']]
            
            # Voorkeursvolgorde: Nederlands -> Engels -> eerste beschikbare
            preferred_langs = ['nld', 'eng', 'deu', 'fra']
            
            for lang in preferred_langs:
                if lang in available_langs:
                    return lang
            
            # Als geen voorkeurstaal beschikbaar is, gebruik eerste beschikbare
            if available_langs:
                return available_langs[0]
            
            # Fallback naar Engels
            return 'eng'
            
        except Exception as e:
            print(f"⚠️  Kon talen niet detecteren: {e}")
            return 'eng'  # Fallback naar Engels

    def find_images(self, pattern='*.png'):
        """Vind alle afbeeldingen in de input folder"""
        extensions = ['*.png', '*.jpg', '*.jpeg', '*.webp', '*.bmp', '*.tif', '*.tiff']
        if pattern != '*':
            extensions = [pattern]
        
        files = []
        for ext in extensions:
            files.extend(self.input_folder.glob(ext))
        
        return sorted(files)

    def preprocess_with_steps(self, image_path, to_gray=True, do_threshold=False, upscale=1.0, blur_ksize=0):
        """Preprocessing met stap-voor-stap opslag"""
        steps = {}
        
        try:
            # Stap 1: Originele afbeelding
            img_original = cv2.imread(str(image_path))
            if img_original is None:
                return None, {}
            
            steps['1_original'] = cv2.cvtColor(img_original, cv2.COLOR_BGR2RGB)
            img = img_original.copy()
            
            # Stap 2: Upscaling
            if upscale != 1.0:
                new_width = int(img.shape[1] * upscale)
                new_height = int(img.shape[0] * upscale)
                img = cv2.resize(img, (new_width, new_height), interpolation=cv2.INTER_CUBIC)
                steps['2_upscaled'] = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            
            # Stap 3: Grijstinten
            if to_gray:
                img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
                steps['3_grayscale'] = img
            
            # Stap 4: Blur
            if blur_ksize > 0:
                if blur_ksize % 2 == 0:
                    blur_ksize += 1
                img = cv2.GaussianBlur(img, (blur_ksize, blur_ksize), 0)
                steps['4_blurred'] = img
            
            # Stap 5: Threshold
            if do_threshold:
                if len(img.shape) == 3:
                    img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
                _, img = cv2.threshold(img, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
                steps['5_threshold'] = img
            
            return img, steps
            
        except Exception as e:
            print(f"❌ Preprocessing error voor {image_path}: {e}")
            return None, {}

    def analyze_ocr(self, image_path, lang=None, oem=3, psm=6, extra_config='',
                   to_gray=True, do_threshold=False, upscale=1.0, blur_ksize=0):
        """Volledige OCR analyse"""
        
        # Gebruik automatisch gedetecteerde taal als geen taal opgegeven
        if lang is None:
            lang = self.available_lang
        
        try:
            # Preprocessing
            processed_img, preprocessing_steps = self.preprocess_with_steps(
                image_path, to_gray, do_threshold, upscale, blur_ksize
            )
            
            if processed_img is None:
                return None
            
            # OCR configuratie
            config = f"--oem {oem} --psm {psm}"
            if extra_config:
                config += f" {extra_config}"
            
            # OCR uitvoeren
            try:
                ocr_data = pytesseract.image_to_data(
                    processed_img, lang=lang, config=config,
                    output_type=pytesseract.Output.DATAFRAME
                )
                
                text_result = pytesseract.image_to_string(processed_img, lang=lang, config=config)
                
            except pytesseract.TesseractError as e:
                if 'nld' in str(e) and lang == 'nld':
                    # Probeer opnieuw met Engels
                    print(f"⚠️  Nederlandse taal niet beschikbaar, probeer Engels...")
                    lang = 'eng'
                    try:
                        ocr_data = pytesseract.image_to_data(
                            processed_img, lang=lang, config=config,
                            output_type=pytesseract.Output.DATAFRAME
                        )
                        text_result = pytesseract.image_to_string(processed_img, lang=lang, config=config)
                    except Exception as e2:
                        print(f"❌ OCR ook met Engels mislukt: {e2}")
                        return None
                else:
                    print(f"❌ OCR Tesseract error: {e}")
                    return None
            except Exception as e:
                print(f"❌ OCR algemene error: {e}")
                return None
            
            # Statistieken berekenen
            valid_data = ocr_data[ocr_data['text'].astype(str).str.strip() != '']
            
            if len(valid_data) > 0:
                stats = {
                    'average_confidence': float(valid_data['conf'].mean()),
                    'word_count': int(len(valid_data)),
                    'high_confidence_words': int(len(valid_data[valid_data['conf'] > 80])),
                    'low_confidence_words': int(len(valid_data[valid_data['conf'] < 60])),
                    'confidence_std': float(valid_data['conf'].std())
                }
            else:
                stats = {
                    'average_confidence': 0.0,
                    'word_count': 0,
                    'high_confidence_words': 0,
                    'low_confidence_words': 0,
                    'confidence_std': 0.0
                }
            
            return {
                'filename': image_path.name,
                'preprocessing_steps': preprocessing_steps,
                'processed_image': processed_img,
                'ocr_data': valid_data,
                'text_result': text_result.strip(),
                'config_used': config,
                'parameters': {
                    'psm': psm, 'oem': oem, 'lang': lang,
                    'to_gray': to_gray, 'do_threshold': do_threshold,
                    'upscale': upscale, 'blur_ksize': blur_ksize
                },
                'confidence_stats': stats
            }
            
        except Exception as e:
            print(f"❌ OCR error voor {image_path}: {e}")
            return None

    def save_preprocessing_steps(self, result, base_filename):
        """Sla preprocessing stappen op als afbeeldingen"""
        if not result or not result['preprocessing_steps']:
            return
        
        steps_folder = self.output_folder / 'preprocessing_steps' / base_filename
        steps_folder.mkdir(exist_ok=True)
        
        for step_name, step_img in result['preprocessing_steps'].items():
            try:
                plt.figure(figsize=(10, 8))
                
                if step_name in ['1_original', '2_upscaled']:
                    plt.imshow(step_img)
                else:
                    plt.imshow(step_img, cmap='gray')
                
                plt.title(f"{step_name.replace('_', ' ').title()}")
                plt.axis('off')
                
                save_path = steps_folder / f"{step_name}.png"
                plt.savefig(save_path, bbox_inches='tight', dpi=150)
                plt.close()
                
            except Exception as e:
                print(f"⚠️  Kon {step_name} niet opslaan: {e}")
                plt.close()

    def save_ocr_visualization(self, result, base_filename):
        """Sla OCR detectie visualisatie op"""
        if not result or len(result['ocr_data']) == 0:
            return
        
        try:
            img = result['processed_image']
            ocr_data = result['ocr_data']
            
            # Converteer naar RGB
            if len(img.shape) == 3:
                display_img = img
            else:
                display_img = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
            
            fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(20, 10))
            
            # Links: detecties met confidence
            ax1.imshow(display_img)
            ax1.set_title('OCR Detecties met Confidence')
            
            # Rechts: confidence heatmap
            ax2.imshow(display_img)
            ax2.set_title('Confidence Heatmap')
            
            for _, row in ocr_data.iterrows():
                x, y, w, h = row['left'], row['top'], row['width'], row['height']
                conf = row['conf']
                text = str(row['text'])
                
                if conf < 0:
                    continue
                
                # Kleur op basis van confidence
                if conf > 80:
                    color = 'green'
                    alpha = 0.3
                elif conf > 60:
                    color = 'yellow'
                    alpha = 0.4
                else:
                    color = 'red'
                    alpha = 0.5
                
                # Bounding boxes
                rect1 = Rectangle((x, y), w, h, linewidth=2, edgecolor=color, 
                                facecolor='none', alpha=0.8)
                rect2 = Rectangle((x, y), w, h, linewidth=1, edgecolor='white', 
                                facecolor=color, alpha=alpha)
                
                ax1.add_patch(rect1)
                ax2.add_patch(rect2)
                
                # Labels
                if len(text) > 0 and conf > 30:
                    ax1.text(x, y-5, f"{text[:10]}({conf:.0f})", 
                            fontsize=8, color=color, weight='bold',
                            bbox=dict(boxstyle="round,pad=0.1", facecolor='white', alpha=0.7))
            
            ax1.axis('off')
            ax2.axis('off')
            
            save_path = self.output_folder / 'ocr_visualizations' / f"{base_filename}_detection.png"
            plt.savefig(save_path, bbox_inches='tight', dpi=150)
            plt.close()
            
        except Exception as e:
            print(f"⚠️  Kon OCR visualisatie niet opslaan: {e}")
            plt.close()

    def run_parameter_comparison(self, image_path):
        """Vergelijk verschillende parameter combinaties"""
        print(f"🔍 Parameter vergelijking voor {image_path.name}")
        
        # Basis configuraties om te testen
        configs = [
            {'psm': 6, 'oem': 3, 'to_gray': True, 'do_threshold': False, 'upscale': 1.0},
            {'psm': 7, 'oem': 3, 'to_gray': True, 'do_threshold': False, 'upscale': 1.0},
            {'psm': 11, 'oem': 3, 'to_gray': True, 'do_threshold': False, 'upscale': 1.0},
            {'psm': 6, 'oem': 1, 'to_gray': True, 'do_threshold': False, 'upscale': 1.0},
            {'psm': 6, 'oem': 3, 'to_gray': True, 'do_threshold': True, 'upscale': 1.0},
            {'psm': 6, 'oem': 3, 'to_gray': True, 'do_threshold': False, 'upscale': 2.0},
            {'psm': 7, 'oem': 1, 'to_gray': True, 'do_threshold': True, 'upscale': 1.5},
            {'psm': 11, 'oem': 1, 'to_gray': True, 'do_threshold': False, 'upscale': 2.0},
        ]
        
        results = []
        for i, config in enumerate(configs):
            result = self.analyze_ocr(image_path, **config)
            if result:
                # Flatten result voor CSV
                flat_result = {
                    'config_id': i + 1,
                    'filename': result['filename'],
                    **result['parameters'],
                    **result['confidence_stats'],
                    'text_length': len(result['text_result']),
                    'text_preview': result['text_result'][:100].replace('\n', ' ') if result['text_result'] else '',
                    'config_used': result['config_used']
                }
                results.append(flat_result)
        
        # Sla resultaten op
        if results:
            df = pd.DataFrame(results)
            
            # CSV bestand
            csv_path = self.output_folder / 'parameter_comparisons' / f"{image_path.stem}_comparison.csv"
            df.to_csv(csv_path, index=False)
            
            # JSON bestand met meer details
            json_path = self.output_folder / 'parameter_comparisons' / f"{image_path.stem}_comparison.json"
            with open(json_path, 'w', encoding='utf-8') as f:
                json.dump(results, f, indent=2, ensure_ascii=False)
            
            print(f"   💾 Vergelijking opgeslagen: {len(results)} configuraties")
            return df
        
        return None

    def run_preprocessing_comparison(self, image_path):
        """Vergelijk preprocessing effecten"""
        print(f"🔧 Preprocessing vergelijking voor {image_path.name}")
        
        results = []
        for config in self.preprocessing_configs:
            result = self.analyze_ocr(image_path, psm=6, oem=3, **{k:v for k,v in config.items() if k != 'name'})
            if result:
                flat_result = {
                    'preprocessing_name': config['name'],
                    'filename': result['filename'],
                    **result['parameters'],
                    **result['confidence_stats'],
                    'text_length': len(result['text_result']),
                    'text_preview': result['text_result'][:100].replace('\n', ' ') if result['text_result'] else ''
                }
                results.append(flat_result)
        
        # Sla op
        if results:
            df = pd.DataFrame(results)
            csv_path = self.output_folder / 'parameter_comparisons' / f"{image_path.stem}_preprocessing.csv"
            df.to_csv(csv_path, index=False)
            
            print(f"   💾 Preprocessing vergelijking opgeslagen: {len(results)} configuraties")
            return df
        
        return None

    def run_grid_search(self, image_path, max_combinations=50):
        """Voer grid search uit over parameter space"""
        print(f"🧪 Grid search voor {image_path.name}")
        
        # Beperk grid voor performance
        limited_grid = {
            'psm': [6, 7, 11],
            'oem': [1, 3],
            'do_threshold': [False, True],
            'upscale': [1.0, 2.0]
        }
        
        results = []
        count = 0
        
        for psm in limited_grid['psm']:
            for oem in limited_grid['oem']:
                for threshold in limited_grid['do_threshold']:
                    for upscale in limited_grid['upscale']:
                        if count >= max_combinations:
                            break
                        
                        result = self.analyze_ocr(
                            image_path, psm=psm, oem=oem,
                            do_threshold=threshold, upscale=upscale, to_gray=True
                        )
                        
                        if result:
                            # Composite score berekenen
                            stats = result['confidence_stats']
                            score = stats['average_confidence'] * max(1, stats['word_count'] / 5)
                            
                            flat_result = {
                                'combination_id': count + 1,
                                'score': score,
                                **result['parameters'],
                                **result['confidence_stats'],
                                'text_length': len(result['text_result'])
                            }
                            results.append(flat_result)
                        
                        count += 1
        
        # Sorteer op score en sla op
        if results:
            df = pd.DataFrame(results)
            df = df.sort_values('score', ascending=False)
            
            csv_path = self.output_folder / 'grid_search_results' / f"{image_path.stem}_grid_search.csv"
            df.to_csv(csv_path, index=False)
            
            print(f"   💾 Grid search opgeslagen: {len(results)} combinaties, beste score: {df.iloc[0]['score']:.1f}")
            return df
        
        return None

    def analyze_single_image(self, image_path):
        """Volledige analyse van één afbeelding"""
        print(f"\n📷 Analyseren: {image_path.name}")
        base_filename = image_path.stem
        
        # 1. Beste configuratie analyse (PSM 6, OEM 3)
        best_result = self.analyze_ocr(image_path, psm=6, oem=3, to_gray=True, do_threshold=False)
        
        if best_result:
            # Sla preprocessing stappen op
            self.save_preprocessing_steps(best_result, base_filename)
            
            # Sla OCR visualisatie op
            self.save_ocr_visualization(best_result, base_filename)
            
            # Sla tekst resultaat op
            text_path = self.output_folder / 'summary_reports' / f"{base_filename}_text.txt"
            with open(text_path, 'w', encoding='utf-8') as f:
                f.write(f"Afbeelding: {image_path.name}\n")
                f.write(f"Configuratie: {best_result['config_used']}\n")
                f.write(f"Confidence: {best_result['confidence_stats']['average_confidence']:.1f}\n")
                f.write(f"Woorden: {best_result['confidence_stats']['word_count']}\n")
                f.write("="*50 + "\n\n")
                f.write(best_result['text_result'])
        
        # 2. Parameter vergelijking
        param_comparison = self.run_parameter_comparison(image_path)
        
        # 3. Preprocessing vergelijking
        prep_comparison = self.run_preprocessing_comparison(image_path)
        
        # 4. Grid search
        grid_results = self.run_grid_search(image_path)
        
        return {
            'best_result': best_result,
            'parameter_comparison': param_comparison,
            'preprocessing_comparison': prep_comparison,
            'grid_search': grid_results
        }

    def generate_summary_report(self, all_results):
        """Genereer een master summary rapport"""
        print("\n📊 Genereren van summary rapport...")
        
        # Verzamel alle data
        summary_data = []
        best_configs = []
        
        for image_name, results in all_results.items():
            if results['best_result']:
                stats = results['best_result']['confidence_stats']
                summary_data.append({
                    'filename': image_name,
                    'average_confidence': stats['average_confidence'],
                    'word_count': stats['word_count'],
                    'high_confidence_words': stats['high_confidence_words'],
                    'text_length': len(results['best_result']['text_result'])
                })
            
            # Beste configuratie per afbeelding
            if results['grid_search'] is not None and len(results['grid_search']) > 0:
                best_config = results['grid_search'].iloc[0]
                best_configs.append({
                    'filename': image_name,
                    'best_psm': best_config['psm'],
                    'best_oem': best_config['oem'],
                    'best_score': best_config['score'],
                    'best_confidence': best_config['average_confidence']
                })
        
        # Sla summary op
        if summary_data:
            summary_df = pd.DataFrame(summary_data)
            summary_path = self.output_folder / 'summary_reports' / 'master_summary.csv'
            summary_df.to_csv(summary_path, index=False)
            
            # Statistieken
            avg_confidence = summary_df['average_confidence'].mean()
            total_words = summary_df['word_count'].sum()
            
            print(f"✅ Summary rapport gegenereerd:")
            print(f"   📊 Gemiddelde confidence: {avg_confidence:.1f}")
            print(f"   📝 Totaal woorden: {total_words}")
            print(f"   📁 Bestanden verwerkt: {len(summary_data)}")
        
        if best_configs:
            best_df = pd.DataFrame(best_configs)
            best_path = self.output_folder / 'summary_reports' / 'best_configurations.csv'
            best_df.to_csv(best_path, index=False)

    def run_analysis(self, max_images=10):
        """Hoofdfunctie om volledige analyse uit te voeren"""
        print("🚀 Starten van Tesseract Parameter Analyse")
        print("="*60)
        
        # Vind afbeeldingen
        images = self.find_images()
        if not images:
            print("❌ Geen afbeeldingen gevonden")
            return
        
        # Limiteer voor performance
        images = images[:max_images]
        print(f"📁 Gevonden {len(images)} afbeeldingen om te analyseren")
        
        # Analyseer elke afbeelding
        all_results = {}
        for i, image_path in enumerate(images):
            print(f"\n[{i+1}/{len(images)}]", end=" ")
            results = self.analyze_single_image(image_path)
            all_results[image_path.name] = results
        
        # Genereer master rapport
        self.generate_summary_report(all_results)
        
        print(f"\n🎉 Analyse compleet! Resultaten opgeslagen in: {self.output_folder}")
        print(f"📂 Open de folder om alle resultaten te bekijken")

def main():
    if len(sys.argv) < 2:
        print("Gebruik: python tesseract_parameter_analyzer.py <input_folder> [output_folder] [max_images]")
        print("Voorbeeld: python tesseract_parameter_analyzer.py ./adaptive_splits results 5")
        sys.exit(1)
    
    input_folder = sys.argv[1]
    output_folder = sys.argv[2] if len(sys.argv) > 2 else "tesseract_analysis_results"
    max_images = int(sys.argv[3]) if len(sys.argv) > 3 else 10
    
    # Controleer of input folder bestaat
    if not os.path.exists(input_folder):
        print(f"❌ Input folder niet gevonden: {input_folder}")
        sys.exit(1)
    
    # Controleer Tesseract installatie
    try:
        version = pytesseract.get_tesseract_version()
        print(f"✅ Tesseract versie: {version}")
    except Exception as e:
        print(f"❌ Tesseract niet gevonden: {e}")
        print("💡 Installeer met: brew install tesseract")
        sys.exit(1)
    
    # Toon beschikbare talen
    try:
        langs = pytesseract.get_languages()
        print(f"📚 Beschikbare talen: {', '.join(langs)}")
        if 'nld' not in langs:
            print("💡 Voor Nederlandse tekst installeer: brew install tesseract-lang")
    except:
        pass
    
    # Maak analyzer en voer analyse uit
    analyzer = TesseractAnalyzer(input_folder, output_folder)
    analyzer.run_analysis(max_images)

if __name__ == "__main__":
    main()
