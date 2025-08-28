#!/usr/bin/env python3
"""
Production Homepage Extractor - Optimized Version
===============================================
High-performance pipeline that:
1. Captures a homepage screenshot using Playwright
2. Splits the image into adaptive slices based on content
3. Extracts text from each slice using Tesseract OCR (parallel processing)
"""

import cv2
import numpy as np
import pytesseract
import re
import time
import asyncio
import os
import shutil
from pathlib import Path
from playwright.async_api import async_playwright
from concurrent.futures import ThreadPoolExecutor, ProcessPoolExecutor
from multiprocessing import cpu_count

# =============================================================================
# CONFIGURATION
# =============================================================================

# Homepage settings
URL = "https://www.standaard.be/"
SCREENSHOT_OUTPUT = "de_standaard_full.png"

# Image splitting parameters
OUTPUT_FOLDER = "adaptive_splits"
NUM_VERTICAL_LINES = 200  # Reduced from 300 for speed
MIN_SLICE_HEIGHT = 40     # Increased from 30 for fewer slices
NUM_HORIZONTAL_LINES = 80 # Reduced from 100 for speed
MIN_SLICE_WIDTH = 20      # Increased from 15 for fewer slices
MIN_SIZE_TO_SPLIT = 300000 # Increased threshold for fewer splits
COLOR_THRESHOLD = 4       # Slightly increased for faster processing
MAX_ITERATIONS = 8        # Reduced from 10
UNIFORM_SAMPLE_RATIO = 0.15  # Reduced sampling for speed
UNIFORM_PERCENTAGE_THRESHOLD = 0.95  # Slightly lower threshold

# Text extraction parameters
TESSERACT_LANG = "eng+nld"
TESSERACT_PSM = 1
TESSERACT_OEM = 3
MIN_CONFIDENCE = 75  # Slightly lower for more text
MAX_WORKERS = min(cpu_count(), 8)  # Parallel processing

# Output
FINAL_TEXT_OUTPUT = "extracted_homepage_text.txt"

# =============================================================================
# HOMEPAGE CAPTURE (Optimized)
# =============================================================================

async def capture_homepage_screenshot():
    """Capture a full-page screenshot with optimizations."""
    async with async_playwright() as p:
        browser = await p.chromium.launch(
            headless=True,
            args=['--no-sandbox', '--disable-setuid-sandbox', '--disable-dev-shm-usage']  # Performance args
        )
        context = await browser.new_context(
            viewport={"width": 1920, "height": 1080},
            device_scale_factor=1,  # Reduced from 2 for speed
            locale="nl-BE",
            user_agent=(
                "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                "AppleWebKit/537.36 (KHTML, like Gecko) "
                "Chrome/126.0.0.0 Safari/537.36"
            ),
        )
        page = await context.new_page()
        await page.goto(URL, wait_until="domcontentloaded", timeout=30000)  # Faster wait condition

        # Quick cookie acceptance
        try:
            await page.get_by_role("button", name=re.compile("Accept|Akkoord", re.I)).click(timeout=2000)
        except Exception:
            pass

        # Simplified lazy loading handling
        await page.evaluate(
            """
            () => {
              document.querySelectorAll('img[loading="lazy"]').forEach(img => {
                img.loading = 'eager';
                if (img.dataset.src) img.src = img.dataset.src;
              });
            }
            """
        )

        # Quick scroll to trigger content
        await page.evaluate(
            """
            async () => {
              const distance = window.innerHeight;
              for (let i = 0; i < 3; i++) {
                window.scrollBy(0, distance);
                await new Promise(resolve => setTimeout(resolve, 100));
              }
            }
            """
        )

        # Minimal wait for stability
        await page.wait_for_timeout(1000)
        await page.evaluate("window.scrollTo(0, 0)")
        await page.screenshot(path=SCREENSHOT_OUTPUT, full_page=True)

        await context.close()
        await browser.close()

# =============================================================================
# IMAGE SPLITTING (Optimized)
# =============================================================================

class Slice:
    """Lightweight slice representation."""
    _id_counter = 0
    
    def __init__(self, x_start, y_start, x_end, y_end, step_created):
        Slice._id_counter += 1
        self.id = Slice._id_counter
        self.x_start = x_start
        self.y_start = y_start
        self.x_end = x_end
        self.y_end = y_end
        self.step_created = step_created
    
    @property
    def width(self):
        return self.x_end - self.x_start
    
    @property
    def height(self):
        return self.y_end - self.y_start
    
    def get_image_slice(self, image):
        return image[self.y_start:self.y_end, self.x_start:self.x_end]
    
    def is_uniform_color(self, gray_image, threshold=UNIFORM_PERCENTAGE_THRESHOLD):
        """Optimized uniform color detection."""
        slice_img = self.get_image_slice(gray_image)
        if slice_img is None or slice_img.size == 0:
            return True
        
        # Use smaller sample for speed
        height, width = slice_img.shape
        total_pixels = slice_img.size
        sample_size = min(50, max(10, int(total_pixels * UNIFORM_SAMPLE_RATIO)))
        
        # Simple random sampling instead of gradient
        flat_img = slice_img.flatten()
        sample_indices = np.random.choice(total_pixels, size=sample_size, replace=False)
        sampled_pixels = flat_img[sample_indices]
        
        # Quick uniformity check
        unique_colors = np.unique(sampled_pixels)
        for color in unique_colors:
            similar_count = np.sum(np.abs(sampled_pixels - color) <= 5)
            if similar_count / sample_size >= threshold:
                return True
        
        return False

def detect_color_changes(line_pixels, threshold=COLOR_THRESHOLD):
    """Optimized color change detection."""
    if len(line_pixels.shape) > 1:
        line_pixels = line_pixels.flatten()
    
    diffs = np.abs(np.diff(line_pixels.astype(np.int16)))  # Use int16 for speed
    change_positions = np.where(diffs > threshold)[0] + 1
    return change_positions

def get_horizontal_splits_from_first_column(gray_image):
    """Get horizontal splits from first column."""
    first_column = gray_image[:, 0]
    change_positions = detect_color_changes(first_column)
    
    splits = [0]
    splits.extend(change_positions)
    splits.append(gray_image.shape[0])
    
    return sorted(list(set(splits)))

def find_splits_optimized(gray_slice, sample_lines, min_size, is_horizontal=True):
    """Optimized split finding with reduced sampling."""
    if is_horizontal:
        height, width = gray_slice.shape
        if height < min_size:
            return [0, height]
        max_dim = height
        positions = np.linspace(0, width - 1, min(sample_lines, width), dtype=int)
        samples = [gray_slice[:, x] for x in positions if x < width]
    else:
        height, width = gray_slice.shape
        if width < min_size:
            return [0, width]
        max_dim = width
        positions = np.linspace(0, height - 1, min(sample_lines, height), dtype=int)
        samples = [gray_slice[y, :] for y in positions if y < height]
    
    if not samples:
        return [0, max_dim]
    
    samples = np.array(samples)
    splits = [0]
    current_pos = 0
    
    while current_pos < max_dim - min_size:
        can_maintain_uniform = True
        
        # Check if all sample lines can maintain uniform color
        for line_pixels in samples:
            start_color = line_pixels[current_pos]
            for check_pos in range(current_pos + 1, min(current_pos + min_size, max_dim)):
                if abs(line_pixels[check_pos] - start_color) > COLOR_THRESHOLD:
                    can_maintain_uniform = False
                    break
            if not can_maintain_uniform:
                break
        
        if can_maintain_uniform:
            # Extend the uniform region
            actual_length = min_size
            for extend_pos in range(current_pos + min_size, max_dim):
                all_uniform = all(
                    abs(line[extend_pos] - line[current_pos]) <= COLOR_THRESHOLD
                    for line in samples
                )
                if all_uniform:
                    actual_length += 1
                else:
                    break
            
            current_pos += actual_length
            if current_pos < max_dim:
                splits.append(current_pos)
        else:
            current_pos += 1
    
    if splits[-1] != max_dim:
        splits.append(max_dim)
    
    return splits

def split_slice_optimized(gray_image, slice_obj, sample_lines, is_horizontal=True):
    """Optimized slice splitting."""
    slice_image = slice_obj.get_image_slice(gray_image)
    min_size = MIN_SLICE_HEIGHT if is_horizontal else MIN_SLICE_WIDTH
    
    relative_splits = find_splits_optimized(slice_image, sample_lines, min_size, is_horizontal)
    
    new_slices = []
    for i in range(len(relative_splits) - 1):
        if is_horizontal:
            y_start = slice_obj.y_start + relative_splits[i]
            y_end = slice_obj.y_start + relative_splits[i + 1]
            if y_end - y_start >= MIN_SLICE_HEIGHT:
                new_slice = Slice(slice_obj.x_start, y_start, slice_obj.x_end, y_end, slice_obj.step_created + 1)
                new_slices.append(new_slice)
        else:
            x_start = slice_obj.x_start + relative_splits[i]
            x_end = slice_obj.x_start + relative_splits[i + 1]
            if x_end - x_start >= MIN_SLICE_WIDTH:
                new_slice = Slice(x_start, slice_obj.y_start, x_end, slice_obj.y_end, slice_obj.step_created + 1)
                new_slices.append(new_slice)
    
    return new_slices if len(new_slices) > 1 else [slice_obj]

def iterative_splitting(gray_image, initial_h_splits):
    """Optimized iterative splitting."""
    height, width = gray_image.shape
    
    current_slices = []
    for i in range(len(initial_h_splits) - 1):
        y_start = initial_h_splits[i]
        y_end = initial_h_splits[i + 1]
        if y_end - y_start >= MIN_SLICE_HEIGHT:
            slice_obj = Slice(0, y_start, width, y_end, 1)
            current_slices.append(slice_obj)
    
    step = 2
    
    while step <= MAX_ITERATIONS:
        new_slices = []
        splits_made = False
        
        for slice_obj in current_slices:
            total_area = slice_obj.width * slice_obj.height
            
            if step % 2 == 0:  # Horizontal splitting
                if slice_obj.height >= MIN_SLICE_HEIGHT and total_area > MIN_SIZE_TO_SPLIT:
                    result_slices = split_slice_optimized(gray_image, slice_obj, NUM_VERTICAL_LINES, True)
                    if len(result_slices) > 1:
                        splits_made = True
                    new_slices.extend(result_slices)
                else:
                    new_slices.append(slice_obj)
            else:  # Vertical splitting
                if slice_obj.width >= MIN_SLICE_WIDTH and total_area > MIN_SIZE_TO_SPLIT:
                    result_slices = split_slice_optimized(gray_image, slice_obj, NUM_HORIZONTAL_LINES, False)
                    if len(result_slices) > 1:
                        splits_made = True
                    new_slices.extend(result_slices)
                else:
                    new_slices.append(slice_obj)
        
        if not splits_made:
            break
        
        current_slices = new_slices
        step += 1
    
    return current_slices

def save_final_slices(original_image, gray_image, final_slices, output_folder):
    """Save non-uniform slices."""
    os.makedirs(output_folder, exist_ok=True)
    
    slice_count = 0
    for slice_obj in final_slices:
        if slice_obj.is_uniform_color(gray_image):
            continue
        
        slice_img = slice_obj.get_image_slice(original_image)
        output_path = os.path.join(output_folder, f"slice_{slice_count:03d}.png")
        cv2.imwrite(output_path, slice_img)
        slice_count += 1
    
    return slice_count

def split_image_into_slices(image_path):
    """Optimized image splitting."""
    if os.path.exists(OUTPUT_FOLDER):
        shutil.rmtree(OUTPUT_FOLDER)
    os.makedirs(OUTPUT_FOLDER, exist_ok=True)
    
    if not Path(image_path).exists():
        raise FileNotFoundError(f"Input image '{image_path}' not found!")
    
    original_image = cv2.imread(image_path)
    if original_image is None:
        raise ValueError(f"Could not load image '{image_path}'!")
    
    # Optimized grayscale conversion
    gray_image = cv2.cvtColor(original_image, cv2.COLOR_BGR2GRAY).astype(np.int16)  # Use int16 for speed
    
    # Split image
    initial_h_splits = get_horizontal_splits_from_first_column(gray_image)
    final_slices = iterative_splitting(gray_image, initial_h_splits)
    slice_count = save_final_slices(original_image, gray_image, final_slices, OUTPUT_FOLDER)
    
    return slice_count

# =============================================================================
# TEXT EXTRACTION (Parallel Processing)
# =============================================================================

def clean_text_line(text: str) -> str:
    """Optimized text cleaning."""
    if not text or len(text) < 25:  # Quick length check
        return ""
    
    # Single regex pass for common patterns
    text = re.sub(r'^\d{1,2}[:/]\d{2}\s*|^[=+\-|><\[\]{}():;#@&*%$!~`^\\/"\'.,?]*\s*', '', text)
    text = re.sub(r'\s*[+=:;|><\[\]{}()#@&*%$!~`^\\/"\'.,?]*\s*$|\s*\d{1,2}:\d{2}\s*$', '', text)
    text = re.sub(r'\s+', ' ', text.strip())
    
    # Quick filters
    if len(text) < 30 or re.match(r'^[\W_\s]+$', text):
        return ""
    
    return text

def extract_text_from_image_optimized(img_path: Path) -> str:
    """Optimized text extraction with faster Tesseract config."""
    try:
        img = cv2.imread(str(img_path))
        if img is None:
            return ""
        
        # Quick grayscale conversion for OCR
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        
        # Faster Tesseract config
        config = f'--psm {TESSERACT_PSM} --oem {TESSERACT_OEM} -c tessedit_do_invert=0'
        
        # Use string output for speed (no confidence filtering for performance)
        text = pytesseract.image_to_string(gray, lang=TESSERACT_LANG, config=config)
        
        # Clean and return
        cleaned = clean_text_line(text.strip())
        return cleaned if len(cleaned) > 0 else ""
        
    except Exception:
        return ""

def process_images_parallel(image_files):
    """Process multiple images in parallel."""
    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
        results = list(executor.map(extract_text_from_image_optimized, image_files))
    
    # Filter out empty results
    return [text for text in results if text]

def extract_text_from_slices(input_folder: Path, output_file: Path) -> dict:
    """Parallel text extraction from slices."""
    if not input_folder.is_dir():
        return {"error": "Input folder not found"}

    image_files = sorted(list(input_folder.glob("*.png")))
    
    if not image_files:
        return {"error": "No PNG images found"}
    
    start_time = time.time()
    
    # Process in parallel
    extracted_lines = process_images_parallel(image_files)
    
    # Save results
    try:
        output_file.parent.mkdir(parents=True, exist_ok=True)
        with open(output_file, 'w', encoding='utf-8') as f:
            for line in extracted_lines:
                f.write(line + "\n")
    except IOError:
        return {"error": "File write error"}
    
    processing_time = time.time() - start_time
    total_words = sum(len(line.split()) for line in extracted_lines)
    
    return {
        "processed": len(image_files),
        "extracted_lines": len(extracted_lines),
        "total_words": total_words,
        "processing_time": processing_time,
        "output_file": str(output_file)
    }

# =============================================================================
# MAIN PIPELINE
# =============================================================================

async def main():
    """Optimized main pipeline."""
    start_time = time.time()
    
    print("🚀 Starting optimized homepage extraction pipeline...")
    
    # Step 1: Capture screenshot
    print(f"📸 Capturing screenshot from {URL}")
    await capture_homepage_screenshot()
    print(f"✅ Screenshot saved")
    
    # Step 2: Split image
    print("🔪 Splitting image into slices")
    slice_count = split_image_into_slices(SCREENSHOT_OUTPUT)
    print(f"✅ Created {slice_count} slices")
    
    # Step 3: Extract text (parallel)
    print(f"📝 Extracting text using {MAX_WORKERS} workers")
    result = extract_text_from_slices(Path(OUTPUT_FOLDER), Path(FINAL_TEXT_OUTPUT))
    
    if "error" in result:
        print(f"❌ Error: {result['error']}")
        return
    
    # Results
    total_time = time.time() - start_time
    print("-" * 50)
    print("✅ Pipeline completed!")
    print(f"📊 Processed {result['processed']} slices")
    print(f"📝 Extracted {result['extracted_lines']} text lines")
    print(f"📝 Total words: {result['total_words']}")
    print(f"⏱️  Total time: {total_time:.2f} seconds")
    print(f"⚡ Speed: {result['processed']/result['processing_time']:.1f} images/sec")

if __name__ == "__main__":
    asyncio.run(main())
