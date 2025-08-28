# Tesseract Parameter Analysis Scripts

Deze scripts voeren uitgebreide analyses uit van Tesseract OCR parameters en slaan alle resultaten georganiseerd op in folders.

## 📁 Beschikbare Scripts

### 1. `tesseract_parameter_analyzer.py` - Volledige Analyse
**Uitgebreide analyse met alle features uit de notebook**

```bash
python tesseract_parameter_analyzer.py <input_folder> [output_folder] [max_images]
```

**Voorbeeld:**
```bash
python tesseract_parameter_analyzer.py ./adaptive_splits analysis_results 10
```

**Features:**
- ✅ Preprocessing stap-voor-stap visualisatie
- ✅ OCR detectie met bounding boxes en confidence heatmaps
- ✅ Parameter vergelijking (8+ configuraties)
- ✅ Preprocessing effect analyse (6 variaties)
- ✅ Grid search voor optimale parameters
- ✅ Master summary rapporten

**Output folder structuur:**
```
analysis_results/
├── preprocessing_steps/          # Stap-voor-stap afbeeldingen per bestand
├── ocr_visualizations/          # OCR detectie visualisaties
├── parameter_comparisons/       # CSV/JSON vergelijkingen
├── grid_search_results/         # Optimale parameter combinaties
└── summary_reports/            # Master rapporten en tekst extracties
```

### 2. `quick_tesseract_test.py` - Snelle Test
**Lightweight versie voor snelle parameter vergelijkingen**

```bash
python quick_tesseract_test.py <input_folder> [output_folder]
```

**Voorbeeld:**
```bash
python quick_tesseract_test.py ./adaptive_splits quick_results
```

**Features:**
- ⚡ Snelle uitvoering (beperkt tot 5 afbeeldingen)
- ✅ 8 belangrijkste parameter combinaties
- ✅ CSV overzichten en JSON details
- ✅ Beste configuratie per afbeelding
- ✅ Tekst extractie resultaten

**Output:**
```
quick_results/
├── parameter_comparison.csv      # Alle test resultaten
├── detailed_results.json        # Gedetailleerde data
├── best_configs_summary.csv     # Beste configuraties per afbeelding
└── [filename]_best_text.txt     # Geëxtraheerde tekst per afbeelding
```

## 🚀 Quick Start

1. **Installeer dependencies:**
```bash
pip install opencv-python-headless pytesseract pandas matplotlib pillow numpy
brew install tesseract  # macOS
```

2. **Voor snelle test:**
```bash
python quick_tesseract_test.py ./adaptive_splits
```

3. **Voor volledige analyse:**
```bash
python tesseract_parameter_analyzer.py ./adaptive_splits analysis_results 5
```

## 📊 Wat wordt getest?

### Parameter Combinaties
- **PSM modes**: 3, 6, 7, 8, 11, 12, 13
- **OEM modes**: 0, 1, 2, 3
- **Preprocessing**: grijstinten, threshold, upscaling, blur

### Belangrijkste Test Configuraties
1. **PSM 6, OEM 3** - Standaard voor tekstblokken
2. **PSM 7, OEM 3** - Voor enkele tekstregels
3. **PSM 11, OEM 3** - Voor verspreide tekst
4. **PSM 6, OEM 1** - LSTM engine
5. **PSM 6 + threshold** - Voor slechte contrast
6. **PSM 6 + 2x upscale** - Voor kleine tekst
7. **PSM 7, OEM 1 + preprocessing** - Optimale combinatie
8. **PSM 11, OEM 1 + 2x upscale** - Voor complexe layouts

### Preprocessing Variaties
1. **Original** - Geen preprocessing
2. **Grayscale only** - Alleen grijstinten
3. **Grayscale + threshold** - Met contrast verbetering
4. **Grayscale + 2x upscale** - Met vergroting
5. **Full preprocessing** - Alle technieken gecombineerd
6. **Blur only** - Met noise reduction

## 📈 Output Interpretatie

### CSV Kolommen
- **avg_confidence**: Gemiddelde confidence score (0-100)
- **word_count**: Aantal gedetecteerde woorden
- **high_confidence_words**: Woorden met confidence > 80
- **text_length**: Lengte van geëxtraheerde tekst
- **psm/oem**: Gebruikte parameters

### Scores
- **Confidence > 80**: Hoge kwaliteit detectie
- **Confidence 60-80**: Gemiddelde kwaliteit
- **Confidence < 60**: Lage kwaliteit, mogelijk problematisch

### Beste Configuratie Kiezen
1. **Hoogste gemiddelde confidence**
2. **Meeste high-confidence woorden**
3. **Redelijk aantal gedetecteerde woorden**
4. **Zinvolle tekst output**

## 🛠️ Troubleshooting

### "Tesseract not found"
```bash
# macOS
brew install tesseract

# Ubuntu/Debian
sudo apt-get install tesseract-ocr

# Windows
# Download van UB Mannheim en voeg toe aan PATH
```

### Lege resultaten
- Controleer of afbeeldingen leesbaar zijn
- Probeer verschillende PSM modes (6, 7, 11)
- Test met threshold preprocessing voor slechte contrast
- Overweeg upscaling voor kleine tekst

### Lage confidence scores
- Gebruik preprocessing (threshold, upscale)
- Test OEM 1 (LSTM) in plaats van OEM 3
- Controleer afbeelding kwaliteit
- Probeer verschillende PSM modes

## 💡 Tips voor Optimale Resultaten

### Voor verschillende soorten content:
- **Koppen/titels**: PSM 6 of 7
- **Losse woorden**: PSM 11
- **Tabellen**: PSM 6 met preprocessing
- **Kleine tekst**: PSM 6 + 2x upscale
- **Slechte kwaliteit**: Threshold + upscale

### Parameter optimalisatie workflow:
1. Start met quick test
2. Bekijk beste configuraties per afbeelding
3. Voer volledige analyse uit op interessante cases
4. Fine-tune parameters gebaseerd op grid search resultaten

## 📞 Support

Voor vragen of problemen, check:
1. Tesseract installatie: `tesseract --version`
2. Python dependencies: `pip list | grep -E "(opencv|pytesseract|pandas)"`
3. Input folder bestaat en bevat afbeeldingen
4. Schrijfrechten voor output folder
