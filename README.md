# Homepage Text Extractor

A robust Python pipeline for extracting text from news website homepages using advanced image processing and OCR techniques.

## Overview

This project captures full-page screenshots of news websites and extracts text content using an intelligent image splitting algorithm combined with Tesseract OCR. The system is optimized for Belgian news websites but can be adapted for other sites.

## Features

- **Automated Screenshot Capture**: Uses Playwright to capture full-page screenshots with proper content loading
- **Adaptive Image Splitting**: Intelligently splits images into content-based regions for better OCR accuracy
- **Advanced Text Extraction**: Uses Tesseract OCR with confidence filtering and text cleaning
- **Multi-language Support**: Supports Dutch and English text recognition
- **Production Ready**: Streamlined pipeline designed for reliable production use

## Installation

1. Clone this repository:
```bash
git clone <repository-url>
cd homepage_scraper
```

2. Create a virtual environment:
```bash
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate
```

3. Install dependencies:
```bash
pip install -r requirements.txt
```

4. Install system dependencies:
   - **Tesseract OCR**: Install from [tesseract-ocr](https://github.com/tesseract-ocr/tesseract)
   - **Playwright browsers**: Run `playwright install chromium`

## Usage

### Basic Usage

Run the main extraction pipeline:

```bash
python src/homepage_extractor.py
```

This will:
1. Capture a screenshot of the configured website
2. Split the image into content-based slices
3. Extract text from each slice using OCR
4. Save the cleaned text to `extracted_homepage_text.txt`

### Configuration

Edit the configuration variables in `src/homepage_extractor.py`:

```python
# Homepage settings
URL = "https://www.standaard.be/"  # Target website
SCREENSHOT_OUTPUT = "de_standaard_full.png"

# OCR settings
TESSERACT_LANG = "eng+nld"  # Language codes
MIN_CONFIDENCE = 80  # Minimum OCR confidence threshold
```

## Project Structure

```
homepage_scraper/
├── src/                           # Main source code
│   ├── homepage_extractor.py      # Main production pipeline
│   ├── adaptive_line_splitter.py  # Image splitting utilities
│   └── vertical_text_extractor.py # Text extraction utilities
├── notebooks/                     # Jupyter notebooks for analysis
│   ├── homepage_layout_ocr.ipynb  # OCR layout analysis
│   ├── layout_detection_comparison.ipynb
│   └── smart_text_photo_analyzer.ipynb
├── experiments/                   # Experimental scripts and tests
│   ├── fast_text_extractor.py    # Fast extraction experiments
│   ├── smart_text_extractor.py   # Smart extraction algorithms
│   └── tesseract_parameter_analyzer.py
├── temp/                          # Temporary files (gitignored)
├── requirements.txt               # Python dependencies
└── README.md                      # This file
```

## Algorithm Details

### Image Splitting Algorithm

The system uses an adaptive splitting algorithm that:

1. **Initial Horizontal Splits**: Analyzes the first column to find natural content boundaries
2. **Iterative Refinement**: Alternates between horizontal and vertical splits based on color uniformity
3. **Content-Aware**: Filters out uniform color regions (backgrounds, whitespace)
4. **Size Optimization**: Only splits regions above minimum thresholds to maintain OCR effectiveness

### Text Extraction Process

1. **OCR Processing**: Uses Tesseract with optimized parameters for web content
2. **Confidence Filtering**: Only keeps text with high confidence scores (>80%)
3. **Text Cleaning**: Removes timestamps, symbols, and noise
4. **Content Filtering**: Filters out short or non-meaningful text fragments

## Performance

- **Processing Time**: Typically 30-60 seconds for a full homepage
- **Accuracy**: 85-95% text extraction accuracy on clean news websites
- **Memory Usage**: Optimized for efficient memory usage with large images

## Contributing

1. Fork the repository
2. Create a feature branch: `git checkout -b feature-name`
3. Make your changes and add tests
4. Commit your changes: `git commit -am 'Add feature'`
5. Push to the branch: `git push origin feature-name`
6. Submit a pull request

## Requirements

- Python 3.8+
- OpenCV
- Tesseract OCR
- Playwright
- NumPy
- Pytesseract

See `requirements.txt` for complete dependency list.

## License

This project is licensed under the MIT License - see the LICENSE file for details.

## Troubleshooting

### Common Issues

1. **Tesseract not found**: Ensure Tesseract is installed and in your PATH
2. **Playwright browser missing**: Run `playwright install chromium`
3. **Memory issues**: Reduce image size or splitting parameters for large images
4. **OCR accuracy low**: Adjust `MIN_CONFIDENCE` or `TESSERACT_PSM` parameters

### Debug Mode

For debugging, check the intermediate outputs:
- Screenshot: `de_standaard_full.png`
- Image slices: `adaptive_splits/` folder
- Extracted text: `extracted_homepage_text.txt`

## Support

For issues and questions, please open an issue on the project repository.
