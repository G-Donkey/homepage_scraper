#!/usr/bin/env python3
"""
Production Homepage Extractor - Clean Version
===========================================
Streamlined pipeline that:
1. Captures a homepage screenshot using Playwright
2. Splits the image into adaptive slices based on content
3. Extracts text from each slice using Tesseract OCR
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
import base64
import re

# =============================================================================
# CONFIGURATION
# =============================================================================

# Homepage settings
URL = "https://www.standaard.be"
SCREENSHOT_OUTPUT = "ds.png"

# Image splitting parameters
OUTPUT_FOLDER = "adaptive_splits"
NUM_VERTICAL_LINES = 300
MIN_SLICE_HEIGHT = 25
NUM_HORIZONTAL_LINES = 100
MIN_SLICE_WIDTH = 15
MIN_SIZE_TO_SPLIT = 250000
COLOR_THRESHOLD = 3
MAX_ITERATIONS = 10
UNIFORM_COLOR_THRESHOLD = 1
UNIFORM_SAMPLE_RATIO = 0.25
UNIFORM_PERCENTAGE_THRESHOLD = 0.98

# Text extraction parameters
TESSERACT_LANG = "eng+nld"
TESSERACT_PSM = 1
TESSERACT_OEM = 3
MIN_CONFIDENCE = 80

# Output
FINAL_TEXT_OUTPUT = "extracted_homepage_text.txt"

# =============================================================================
# HOMEPAGE CAPTURE
# =============================================================================

DARK_GREEN_PIXEL_PNG_BASE64 = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk+M/wHwAEGgJ7n/s1pwAAAABJRU5ErkJggg=="

async def capture_homepage_screenshot():
    """
    Capture a full-page screenshot of the homepage, replacing images with
    dark green placeholders to preserve layout.
    """
    print(f"📸 Capturing screenshot from {URL} (with dark green image placeholders)...")
    
    async with async_playwright() as p:
        browser = await p.chromium.launch(headless=True)
        context = await browser.new_context(
            viewport={"width": 1920, "height": 1080},
            device_scale_factor=2,
            locale="nl-BE",
            user_agent=(
                "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                "AppleWebKit/537.36 (KHTML, like Gecko) "
                "Chrome/126.0.0.0 Safari/537.36"
            ),
        )
        page = await context.new_page()

        # ==========================================================
        # HIER WORDEN AFBEELDINGEN ONDERSCHEPT EN VERVANGEN
        # ==========================================================
        # Gebruik nu de donkergroene pixel body
        dark_green_pixel_body = base64.b64decode(DARK_GREEN_PIXEL_PNG_BASE64)

        async def handle_route(route, request):
            if request.resource_type == "image":
                await route.fulfill(
                    status=200,
                    # Belangrijk: het content_type moet nu 'image/png' zijn
                    content_type="image/png", 
                    body=dark_green_pixel_body
                )
            else:
                await route.continue_()

        await page.route("**/*", handle_route)
        # ==========================================================

        await page.goto(URL, wait_until="networkidle", timeout=60000)

        # Accept cookies if present
        try:
            await page.get_by_role("button", name=re.compile("Accept|Akkoord|Alles accepteren|Toestaan", re.I)).click(timeout=3000)
        except Exception:
            pass
            
        # Auto-scroll and wait for content to settle (ongewijzigd)
        await page.evaluate(
            """
            async () => {
              await new Promise((resolve) => {
                let total = 0;
                const distance = Math.max(300, Math.floor(window.innerHeight * 0.75));
                const timer = setInterval(() => {
                  const prev = window.pageYOffset;
                  window.scrollBy(0, distance);
                  total += distance;
                  if (window.pageYOffset === prev || (window.innerHeight + window.pageYOffset) >= document.body.scrollHeight) {
                    clearInterval(timer);
                    resolve();
                  }
                }, 150);
              });
            }
            """
        )

        async def wait_height_stable(max_checks=10, delay=500):
            last = await page.evaluate("document.body.scrollHeight")
            for _ in range(max_checks):
                await page.wait_for_timeout(delay)
                cur = await page.evaluate("document.body.scrollHeight")
                if cur == last:
                    return
                last = cur
        await wait_height_stable()

        await page.evaluate("window.scrollTo(0, 0)")
        await page.wait_for_timeout(500)
        await page.screenshot(path=SCREENSHOT_OUTPUT, full_page=True)

        print(f"✅ Screenshot saved to {SCREENSHOT_OUTPUT}")
        await context.close()
        await browser.close()

# =============================================================================
# IMAGE SPLITTING
# =============================================================================

class Slice:
    """Represents a rectangular slice of the image."""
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
        """Extract this slice from the given image."""
        return image[self.y_start:self.y_end, self.x_start:self.x_end]
    
    def is_uniform_color(self, gray_image, threshold=UNIFORM_PERCENTAGE_THRESHOLD):
        """Check if slice has uniform color."""
        slice_img = self.get_image_slice(gray_image)
        if slice_img is None or slice_img.size == 0:
            return True
        
        height, width = slice_img.shape
        total_pixels = slice_img.size
        sample_size = max(10, int(total_pixels * UNIFORM_SAMPLE_RATIO))
        
        # Create gradient probability map favoring top-left
        y_coords, x_coords = np.meshgrid(np.arange(height), np.arange(width), indexing='ij')
        y_norm = y_coords / max(1, height - 1)
        x_norm = x_coords / max(1, width - 1)
        distance_from_top_left = np.sqrt(x_norm**2 + y_norm**2) / np.sqrt(2)
        probability_map = 1.0 - 0.9 * distance_from_top_left
        
        # Sample pixels based on probability
        flat_probabilities = probability_map.flatten()
        flat_img = slice_img.flatten()
        normalized_probs = flat_probabilities / np.sum(flat_probabilities)
        sample_indices = np.random.choice(total_pixels, size=sample_size, replace=False, p=normalized_probs)
        sampled_pixels = flat_img[sample_indices]
        
        # Check if any color is prevalent enough
        unique_colors = np.unique(sampled_pixels)
        for color in unique_colors:
            similar_count = np.sum(np.abs(sampled_pixels - color) <= 5)
            if similar_count / sample_size >= threshold:
                return True
        
        return False

def detect_color_changes(line_pixels, threshold=COLOR_THRESHOLD):
    """Detect positions where color changes occur."""
    if len(line_pixels.shape) > 1:
        line_pixels = line_pixels.flatten()
    
    diffs = np.abs(np.diff(line_pixels.astype(np.float32)))
    change_positions = np.where(diffs > threshold)[0] + 1
    return change_positions

def get_horizontal_splits_from_first_column(gray_image):
    """Get horizontal splits based on color changes in first column."""
    first_column = gray_image[:, 0]
    change_positions = detect_color_changes(first_column)
    
    splits = [0]
    splits.extend(change_positions)
    splits.append(gray_image.shape[0])
    
    return sorted(list(set(splits)))

def find_horizontal_splits_in_slice(gray_slice, num_vertical_lines):
    """Find horizontal splits within a slice."""
    height, width = gray_slice.shape
    
    if height < MIN_SLICE_HEIGHT:
        return [0, height]
    
    vertical_positions = np.linspace(0, width - 1, min(num_vertical_lines, width), dtype=int)
    vertical_samples = []
    for x_pos in vertical_positions:
        if x_pos < width:
            vertical_samples.append(gray_slice[:, x_pos])
    
    if not vertical_samples:
        return [0, height]
    
    vertical_samples = np.array(vertical_samples)
    splits = [0]
    current_row = 0
    
    while current_row < height - MIN_SLICE_HEIGHT:
        can_all_maintain_uniform = True
        
        for line_idx in range(len(vertical_samples)):
            line_pixels = vertical_samples[line_idx]
            start_color = line_pixels[current_row]
            
            for check_row in range(current_row + 1, min(current_row + MIN_SLICE_HEIGHT, height)):
                if abs(line_pixels[check_row] - start_color) > COLOR_THRESHOLD:
                    can_all_maintain_uniform = False
                    break
            
            if not can_all_maintain_uniform:
                break
        
        if can_all_maintain_uniform:
            actual_length = MIN_SLICE_HEIGHT
            for extend_row in range(current_row + MIN_SLICE_HEIGHT, height):
                all_still_uniform = True
                for line_idx in range(len(vertical_samples)):
                    line_pixels = vertical_samples[line_idx]
                    start_color = line_pixels[current_row]
                    if abs(line_pixels[extend_row] - start_color) > COLOR_THRESHOLD:
                        all_still_uniform = False
                        break
                if all_still_uniform:
                    actual_length += 1
                else:
                    break
            
            current_row += actual_length
            if current_row < height:
                splits.append(current_row)
        else:
            current_row += 1
    
    if splits[-1] != height:
        splits.append(height)
    
    return splits

def find_vertical_splits_in_slice(gray_slice, num_horizontal_lines):
    """Find vertical splits within a slice."""
    height, width = gray_slice.shape
    
    if width < MIN_SLICE_WIDTH:
        return [0, width]
    
    horizontal_positions = np.linspace(0, height - 1, min(num_horizontal_lines, height), dtype=int)
    horizontal_samples = []
    for y_pos in horizontal_positions:
        if y_pos < height:
            horizontal_samples.append(gray_slice[y_pos, :])
    
    if not horizontal_samples:
        return [0, width]
    
    horizontal_samples = np.array(horizontal_samples)
    splits = [0]
    current_col = 0
    
    while current_col < width - MIN_SLICE_WIDTH:
        can_all_maintain_uniform = True
        
        for line_idx in range(len(horizontal_samples)):
            line_pixels = horizontal_samples[line_idx]
            start_color = line_pixels[current_col]
            
            for check_col in range(current_col + 1, min(current_col + MIN_SLICE_WIDTH, width)):
                if abs(line_pixels[check_col] - start_color) > COLOR_THRESHOLD:
                    can_all_maintain_uniform = False
                    break
            
            if not can_all_maintain_uniform:
                break
        
        if can_all_maintain_uniform:
            actual_length = MIN_SLICE_WIDTH
            for extend_col in range(current_col + MIN_SLICE_WIDTH, width):
                all_still_uniform = True
                for line_idx in range(len(horizontal_samples)):
                    line_pixels = horizontal_samples[line_idx]
                    start_color = line_pixels[current_col]
                    if abs(line_pixels[extend_col] - start_color) > COLOR_THRESHOLD:
                        all_still_uniform = False
                        break
                if all_still_uniform:
                    actual_length += 1
                else:
                    break
            
            current_col += actual_length
            if current_col < width:
                splits.append(current_col)
        else:
            current_col += 1
    
    if splits[-1] != width:
        splits.append(width)
    
    return splits

def split_slice_horizontally(gray_image, slice_obj, num_vertical_lines):
    """Split a slice horizontally."""
    slice_image = slice_obj.get_image_slice(gray_image)
    relative_splits = find_horizontal_splits_in_slice(slice_image, num_vertical_lines)
    
    new_slices = []
    for i in range(len(relative_splits) - 1):
        y_start = slice_obj.y_start + relative_splits[i]
        y_end = slice_obj.y_start + relative_splits[i + 1]
        
        if y_end - y_start >= MIN_SLICE_HEIGHT:
            new_slice = Slice(slice_obj.x_start, y_start, slice_obj.x_end, y_end, slice_obj.step_created + 1)
            new_slices.append(new_slice)
    
    return new_slices if len(new_slices) > 1 else [slice_obj]

def split_slice_vertically(gray_image, slice_obj, num_horizontal_lines):
    """Split a slice vertically."""
    slice_image = slice_obj.get_image_slice(gray_image)
    relative_splits = find_vertical_splits_in_slice(slice_image, num_horizontal_lines)
    
    new_slices = []
    for i in range(len(relative_splits) - 1):
        x_start = slice_obj.x_start + relative_splits[i]
        x_end = slice_obj.x_start + relative_splits[i + 1]
        
        if x_end - x_start >= MIN_SLICE_WIDTH:
            new_slice = Slice(x_start, slice_obj.y_start, x_end, slice_obj.y_end, slice_obj.step_created + 1)
            new_slices.append(new_slice)
    
    return new_slices if len(new_slices) > 1 else [slice_obj]

def iterative_splitting(gray_image, initial_h_splits):
    """Perform iterative splitting alternating between horizontal and vertical."""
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
        
        if step % 2 == 0:  # Even steps: horizontal splitting
            for slice_obj in current_slices:
                total_area = slice_obj.width * slice_obj.height
                if slice_obj.height >= MIN_SLICE_HEIGHT and total_area > MIN_SIZE_TO_SPLIT:
                    result_slices = split_slice_horizontally(gray_image, slice_obj, NUM_VERTICAL_LINES)
                    if len(result_slices) > 1:
                        splits_made = True
                    new_slices.extend(result_slices)
                else:
                    new_slices.append(slice_obj)
        else:  # Odd steps: vertical splitting
            for slice_obj in current_slices:
                total_area = slice_obj.width * slice_obj.height
                if slice_obj.width >= MIN_SLICE_WIDTH and total_area > MIN_SIZE_TO_SPLIT:
                    result_slices = split_slice_vertically(gray_image, slice_obj, NUM_HORIZONTAL_LINES)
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
    """Save individual slices as images, filtering out uniform color slices."""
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
    """Split the image into adaptive slices."""
    if os.path.exists(OUTPUT_FOLDER):
        shutil.rmtree(OUTPUT_FOLDER)
    os.makedirs(OUTPUT_FOLDER, exist_ok=True)
    
    if not Path(image_path).exists():
        raise FileNotFoundError(f"Input image '{image_path}' not found!")
    
    original_image = cv2.imread(image_path)
    if original_image is None:
        raise ValueError(f"Could not load image '{image_path}'!")
    
    # Convert to grayscale (with GPU acceleration if available)
    gpu_available = cv2.cuda.getCudaEnabledDeviceCount() > 0
    if gpu_available:
        gpu_img = cv2.cuda_GpuMat()
        gpu_img.upload(original_image)
        gpu_gray = cv2.cuda.cvtColor(gpu_img, cv2.COLOR_BGR2GRAY)
        gray_image = gpu_gray.download().astype(np.int32)
    else:
        gray_image = cv2.cvtColor(original_image, cv2.COLOR_BGR2GRAY).astype(np.int32)
    
    # Split image
    initial_h_splits = get_horizontal_splits_from_first_column(gray_image)
    final_slices = iterative_splitting(gray_image, initial_h_splits)
    slice_count = save_final_slices(original_image, gray_image, final_slices, OUTPUT_FOLDER)
    
    return slice_count

# =============================================================================
# TEXT EXTRACTION
# =============================================================================

def clean_text_line(text: str) -> str:
    """Clean and filter text lines."""
    if not text:
        return ""
    
    # Normalize whitespace
    text = re.sub(r'\s+', ' ', text.strip())
    
    # Remove time stamps and leading symbols
    text = re.sub(r'^\d{1,2}[:/]\d{2}\s*', '', text)
    text = re.sub(r'^[=+\-|><\[\]{}():;#@&*%$!~`^\\/"\'.,?]*\s*', '', text)
    text = re.sub(r'^[a-z]\s+LIVE\s+', '', text, flags=re.IGNORECASE)
    
    # Remove trailing symbols and timestamps
    text = re.sub(r'\s*[+=:;|><\[\]{}()#@&*%$!~`^\\/"\'.,?]*\s*$', '', text)
    text = re.sub(r'\s*\d{1,2}:\d{2}\s*$', '', text)
    
    # Filter out short or symbol-only content
    if len(text) < 30 or re.match(r'^[\W_\s]+$', text):
        return ""
    
    return text.strip()

def extract_text_from_image(img_path: Path) -> str:
    """Extract text from a single image with confidence filtering."""
    try:
        img = cv2.imread(str(img_path))
        if img is None:
            return ""
        
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        config = f'--psm {TESSERACT_PSM} --oem {TESSERACT_OEM}'
        
        data = pytesseract.image_to_data(
            rgb,
            lang=TESSERACT_LANG,
            config=config,
            output_type=pytesseract.Output.DICT
        )
        
        high_confidence_words = []
        for i in range(len(data['text'])):
            conf = int(data['conf'][i])
            word = data['text'][i].strip()
            
            if conf > MIN_CONFIDENCE and word:
                high_confidence_words.append(word)
        
        if high_confidence_words:
            full_text = ' '.join(high_confidence_words)
            return clean_text_line(full_text)
        
        return ""
        
    except Exception:
        return ""

def extract_text_from_slices(input_folder: Path, output_file: Path) -> dict:
    """Process all PNG images in folder and save results."""
    if not input_folder.is_dir():
        return {"error": "Input folder not found"}

    image_files = sorted(list(input_folder.glob("*.png")))
    
    if not image_files:
        return {"error": "No PNG images found"}
    
    start_time = time.time()
    extracted_lines = []
    
    for img_path in image_files:
        text_line = extract_text_from_image(img_path)
        if text_line:
            extracted_lines.append(text_line)
    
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
    """Main pipeline that runs all steps in sequence."""
    start_time = time.time()
    
    print("🚀 Starting homepage extraction pipeline...")
    
    # Step 1: Capture screenshot
    print(f"📸 Capturing screenshot from {URL}")
    await capture_homepage_screenshot()
    print(f"✅ Screenshot saved to {SCREENSHOT_OUTPUT}")
    
    # Step 2: Split image
    print("🔪 Splitting image into adaptive slices")
    slice_count = split_image_into_slices(SCREENSHOT_OUTPUT)
    print(f"✅ Created {slice_count} image slices")
    
    # Step 3: Extract text
    print("📝 Extracting text from slices")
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
    print(f"💾 Output: {result['output_file']}")
    print(f"⏱️  Total time: {total_time:.2f} seconds")

if __name__ == "__main__":
    asyncio.run(main())
