#!/usr/bin/env python3
"""
Adaptive Line Splitter - Creates horizontal slices based on color changes
in the first line, then refines splits using vertical sampling lines.
"""

import cv2
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import os

# =============================================================================
# PARAMETERS
# =============================================================================
INPUT_IMAGE = "de_standaard_full.png"  # Input image path
OUTPUT_PREFIX = "adaptive_split"     # Output file prefix
OUTPUT_FOLDER = "adaptive_splits"    # Folder to save all outputs

# Step 2: Horizontal splitting parameters (using vertical sampling lines)
NUM_VERTICAL_LINES = 300              # Number of vertical lines to sample per slice
MIN_SLICE_HEIGHT = 35               # Minimum height for a slice (pixels)

# Step 3: Vertical splitting parameters (using horizontal sampling lines)
NUM_HORIZONTAL_LINES = 100           # Number of horizontal lines to sample per slice
MIN_SLICE_WIDTH = 15                # Minimum width for a slice (pixels)

# Splitting control parameters
MIN_SIZE_TO_SPLIT = 250000             # Minimum size (pixels) before stopping further splits

# General parameters
COLOR_THRESHOLD = 3                # Threshold for detecting color changes
DISPLAY_SPLITS = True              # Show split lines on original image
SAVE_INDIVIDUAL_SLICES = True       # Save each slice as separate image
MAX_ITERATIONS = 10                # Maximum number of splitting iterations (safety limit)
UNIFORM_COLOR_THRESHOLD = 1        # Threshold for detecting uniform color slices
UNIFORM_SAMPLE_RATIO = 0.25        # Sample 25% of pixels for uniform color detection
UNIFORM_PERCENTAGE_THRESHOLD = 0.98 # Minimum percentage of pixels that must be the same color (95%)

# Visualization colors (BGR format)
STEP1_COLOR = (0, 255, 0)          # Fluo green for step 1 (first column splits)
STEP2_PLUS_COLOR = (0, 255, 255)   # Fluo cyan for all steps after step 1
SAMPLING_LINES_COLOR = (128, 128, 128)  # Gray for sampling lines
UNIFORM_OVERLAY_COLOR = (0, 0, 255)  # Red for uniform regions overlay
UNIFORM_OVERLAY_ALPHA = 0.7        # Transparency for uniform regions (30% opacity)

# Line thickness parameters
STEP1_THICKNESS = 3                # Thickness for step 1 lines
STEP2_PLUS_THICKNESS = 7           # Thickness for all steps after step 1
SAMPLING_LINES_THICKNESS = 1       # Thickness for sampling lines

class Slice:
    """Represents a rectangular slice of the image that can be further subdivided."""
    _id_counter = 0
    
    def __init__(self, x_start, y_start, x_end, y_end, step_created, parent_id=None):
        Slice._id_counter += 1
        self.id = Slice._id_counter
        self.x_start = x_start
        self.y_start = y_start
        self.x_end = x_end
        self.y_end = y_end
        self.step_created = step_created
        self.parent_id = parent_id
    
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
        """Check if slice has uniform color (90% of pixels are similar).
        
        Gradient sampling algorithm:
        1. Use denser sampling in top-left, less dense toward bottom-right
        2. Create probability map where top-left has higher sampling probability
        3. Find unique colors in sample
        4. For each unique color, count similar pixels (±5 threshold)
        5. Return True if any color reaches ≥90% prevalence
        """
        slice_img = self.get_image_slice(gray_image)
        if slice_img is None or slice_img.size == 0:
            return True
        
        height, width = slice_img.shape
        total_pixels = slice_img.size
        base_sample_ratio = UNIFORM_SAMPLE_RATIO  # 0.25 = 25%
        sample_size = max(10, int(total_pixels * base_sample_ratio))
        
        # Create gradient probability map (higher values = higher sampling probability)
        # Top-left corner gets max probability (1.0), bottom-right gets min probability (0.1)
        y_coords, x_coords = np.meshgrid(np.arange(height), np.arange(width), indexing='ij')
        
        # Normalize coordinates to [0, 1] range
        y_norm = y_coords / max(1, height - 1)
        x_norm = x_coords / max(1, width - 1)
        
        # Create gradient: starts at 1.0 (top-left) and decreases to 0.1 (bottom-right)
        # Using distance from top-left corner
        distance_from_top_left = np.sqrt(x_norm**2 + y_norm**2) / np.sqrt(2)  # Normalized to [0,1]
        probability_map = 1.0 - 0.9 * distance_from_top_left  # Range: [0.1, 1.0]
        
        # Flatten the probability map to match flattened image
        flat_probabilities = probability_map.flatten()
        flat_img = slice_img.flatten()
        
        # Sample pixels based on probability distribution
        # Higher probability = more likely to be sampled
        normalized_probs = flat_probabilities / np.sum(flat_probabilities)
        sample_indices = np.random.choice(total_pixels, size=sample_size, replace=False, p=normalized_probs)
        sampled_pixels = flat_img[sample_indices]
        
        # Find unique colors in the sample
        unique_colors = np.unique(sampled_pixels)
        
        # For each unique color, count similar pixels in sample
        for color in unique_colors:
            # Count pixels within ±5 of this color
            similar_count = np.sum(np.abs(sampled_pixels - color) <= 5)
            prevalence = similar_count / sample_size
            
            # Early exit if this color reaches the threshold prevalence
            if prevalence >= threshold:
                return True
        
        return False
    
    def __repr__(self):
        return f"Slice({self.x_start}-{self.x_end}, {self.y_start}-{self.y_end}, step={self.step_created})"

def detect_color_changes(line_pixels, threshold=COLOR_THRESHOLD):
    """Detect positions where color changes occur in a line of pixels."""
    if len(line_pixels.shape) > 1:
        line_pixels = line_pixels.flatten()
    
    # Calculate differences between adjacent pixels
    diffs = np.abs(np.diff(line_pixels.astype(np.float32)))
    
    # Find positions where difference exceeds threshold
    change_positions = np.where(diffs > threshold)[0] + 1
    
    return change_positions

def get_horizontal_splits_from_first_column(gray_image):
    """Get horizontal splits based on color changes in the first column of the image."""
    first_column = gray_image[:, 0]  # Get first vertical line (column)
    change_positions = detect_color_changes(first_column)
    
    # Add image boundaries
    splits = [0]
    splits.extend(change_positions)
    splits.append(gray_image.shape[0])  # Add bottom boundary
    
    return sorted(list(set(splits)))

def find_horizontal_splits_in_slice(gray_slice, num_vertical_lines):
    """Find horizontal splits within a slice by checking when each vertical sample line maintains uniform color for a certain length."""
    height, width = gray_slice.shape
    
    if height < MIN_SLICE_HEIGHT:
        return [0, height]
    
    # Get uniformly distributed vertical line positions across the slice width
    vertical_positions = np.linspace(0, width - 1, min(num_vertical_lines, width), dtype=int)
    
    # Sample all vertical lines
    vertical_samples = []
    for x_pos in vertical_positions:
        if x_pos < width:
            vertical_samples.append(gray_slice[:, x_pos])
    
    if not vertical_samples:
        return [0, height]
    
    vertical_samples = np.array(vertical_samples)  # Shape: (num_lines, height)
    
    splits = [0]  # Start with top of slice
    current_row = 0
    
    while current_row < height - MIN_SLICE_HEIGHT:
        # Check if each line can maintain uniform color for at least MIN_SLICE_HEIGHT
        can_all_maintain_uniform = True
        max_possible_length = height - current_row
        
        for line_idx in range(len(vertical_samples)):
            line_pixels = vertical_samples[line_idx]
            start_color = line_pixels[current_row]
            
            # Check if this line can maintain uniform color for at least MIN_SLICE_HEIGHT
            uniform_length = 1
            for check_row in range(current_row + 1, min(current_row + MIN_SLICE_HEIGHT, height)):
                if abs(line_pixels[check_row] - start_color) <= COLOR_THRESHOLD:
                    uniform_length += 1
                else:
                    can_all_maintain_uniform = False
                    break
            
            if not can_all_maintain_uniform:
                break
        
        if can_all_maintain_uniform:
            # All lines can maintain uniform color for at least MIN_SLICE_HEIGHT
            # Now find how long they can actually maintain it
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
            
            # Move to the end of this uniform region and add a split
            current_row += actual_length
            if current_row < height:
                splits.append(current_row)
        else:
            # Move forward by 1 pixel if no sufficient uniform region found
            current_row += 1
    
    # Add the bottom of the slice
    if splits[-1] != height:
        splits.append(height)
    
    return splits

def find_vertical_splits_in_slice(gray_slice, num_horizontal_lines):
    """Find vertical splits within a slice by checking when each horizontal sample line maintains uniform color for a certain length."""
    height, width = gray_slice.shape
    
    if width < MIN_SLICE_WIDTH:
        return [0, width]
    
    # Get uniformly distributed horizontal line positions across the slice height
    horizontal_positions = np.linspace(0, height - 1, min(num_horizontal_lines, height), dtype=int)
    
    # Sample all horizontal lines
    horizontal_samples = []
    for y_pos in horizontal_positions:
        if y_pos < height:
            horizontal_samples.append(gray_slice[y_pos, :])
    
    if not horizontal_samples:
        return [0, width]
    
    horizontal_samples = np.array(horizontal_samples)  # Shape: (num_lines, width)
    
    splits = [0]  # Start with left of slice
    current_col = 0
    
    while current_col < width - MIN_SLICE_WIDTH:
        # Check if each line can maintain uniform color for at least MIN_SLICE_WIDTH
        can_all_maintain_uniform = True
        
        for line_idx in range(len(horizontal_samples)):
            line_pixels = horizontal_samples[line_idx]
            start_color = line_pixels[current_col]
            
            # Check if this line can maintain uniform color for at least MIN_SLICE_WIDTH
            uniform_length = 1
            for check_col in range(current_col + 1, min(current_col + MIN_SLICE_WIDTH, width)):
                if abs(line_pixels[check_col] - start_color) <= COLOR_THRESHOLD:
                    uniform_length += 1
                else:
                    can_all_maintain_uniform = False
                    break
            
            if not can_all_maintain_uniform:
                break
        
        if can_all_maintain_uniform:
            # All lines can maintain uniform color for at least MIN_SLICE_WIDTH
            # Now find how long they can actually maintain it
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
            
            # Move to the end of this uniform region and add a split
            current_col += actual_length
            if current_col < width:
                splits.append(current_col)
        else:
            # Move forward by 1 pixel if no sufficient uniform region found
            current_col += 1
    
    # Add the right edge of the slice
    if splits[-1] != width:
        splits.append(width)
    
    return splits

def split_slice_horizontally(gray_image, slice_obj, num_vertical_lines):
    """Split a slice horizontally using vertical sampling lines."""
    slice_image = slice_obj.get_image_slice(gray_image)
    relative_splits = find_horizontal_splits_in_slice(slice_image, num_vertical_lines)
    
    # Convert relative splits to absolute coordinates and create new Slice objects
    new_slices = []
    for i in range(len(relative_splits) - 1):
        y_start = slice_obj.y_start + relative_splits[i]
        y_end = slice_obj.y_start + relative_splits[i + 1]
        
        if y_end - y_start >= MIN_SLICE_HEIGHT:
            new_slice = Slice(
                slice_obj.x_start, y_start, slice_obj.x_end, y_end,
                step_created=slice_obj.step_created + 1,
                parent_id=slice_obj.id
            )
            new_slices.append(new_slice)
    
    return new_slices if len(new_slices) > 1 else [slice_obj]  # Return original if no split

def split_slice_vertically(gray_image, slice_obj, num_horizontal_lines):
    """Split a slice vertically using horizontal sampling lines."""
    slice_image = slice_obj.get_image_slice(gray_image)
    relative_splits = find_vertical_splits_in_slice(slice_image, num_horizontal_lines)
    
    # Convert relative splits to absolute coordinates and create new Slice objects
    new_slices = []
    for i in range(len(relative_splits) - 1):
        x_start = slice_obj.x_start + relative_splits[i]
        x_end = slice_obj.x_start + relative_splits[i + 1]
        
        if x_end - x_start >= MIN_SLICE_WIDTH:
            new_slice = Slice(
                x_start, slice_obj.y_start, x_end, slice_obj.y_end,
                step_created=slice_obj.step_created + 1,
                parent_id=slice_obj.id
            )
            new_slices.append(new_slice)
    
    return new_slices if len(new_slices) > 1 else [slice_obj]  # Return original if no split

def iterative_splitting(gray_image, initial_h_splits):
    """Perform iterative splitting alternating between horizontal and vertical splits."""
    height, width = gray_image.shape
    
    # Initialize with Step 1 slices (from first column splits)
    current_slices = []
    for i in range(len(initial_h_splits) - 1):
        y_start = initial_h_splits[i]
        y_end = initial_h_splits[i + 1]
        if y_end - y_start >= MIN_SLICE_HEIGHT:
            slice_obj = Slice(0, y_start, width, y_end, step_created=1)
            current_slices.append(slice_obj)
    
    all_slices = current_slices.copy()  # Keep track of all slices for visualization
    step = 2
    
    print(f"Starting iterative splitting with {len(current_slices)} initial slices")
    
    while step <= MAX_ITERATIONS:
        new_slices = []
        splits_made = False
        
        if step % 2 == 0:  # Even steps: horizontal splitting
            print(f"Step {step}: Horizontal splitting ({len(current_slices)} slices)")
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
            print(f"Step {step}: Vertical splitting ({len(current_slices)} slices)")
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
            print(f"No more splits found at step {step}. Stopping iteration.")
            break
        
        current_slices = new_slices
        all_slices.extend([s for s in new_slices if s.step_created == step])
        print(f"Step {step} complete: {len(current_slices)} total slices")
        step += 1
    
    print(f"Iterative splitting complete after {step - 1} steps")
    return current_slices, all_slices

def create_split_visualization(original_image, gray_image, all_slices, final_slices, v_sample_positions=None, h_sample_positions=None):
    """Create visualization showing all split lines and uniform regions on the original image."""
    vis_image = original_image.copy()
    height, width = vis_image.shape[:2]
    
    # Create overlay for uniform regions
    overlay = vis_image.copy()
    
    # Mark uniform regions that will be filtered out
    uniform_slices = []
    for slice_obj in final_slices:
        if slice_obj.is_uniform_color(gray_image):  # Use grayscale image for uniform detection
            uniform_slices.append(slice_obj)
            # Fill the uniform region with red color
            cv2.rectangle(overlay, 
                         (slice_obj.x_start, slice_obj.y_start), 
                         (slice_obj.x_end, slice_obj.y_end), 
                         UNIFORM_OVERLAY_COLOR, -1)
    
    # Apply transparent overlay for uniform regions
    vis_image = cv2.addWeighted(vis_image, 1 - UNIFORM_OVERLAY_ALPHA, overlay, UNIFORM_OVERLAY_ALPHA, 0)
    
    # Draw all slice boundaries with step-specific colors
    for slice_obj in all_slices:
        step = slice_obj.step_created
        
        if step == 1:
            color = STEP1_COLOR
            thickness = STEP1_THICKNESS
        else:  # All steps after step 1
            color = STEP2_PLUS_COLOR
            thickness = STEP2_PLUS_THICKNESS
        
        # Draw all four boundaries of each slice
        # Top horizontal line
        cv2.line(vis_image, (slice_obj.x_start, slice_obj.y_start), 
                (slice_obj.x_end, slice_obj.y_start), color, thickness)
        # Bottom horizontal line
        cv2.line(vis_image, (slice_obj.x_start, slice_obj.y_end), 
                (slice_obj.x_end, slice_obj.y_end), color, thickness)
        # Left vertical line
        cv2.line(vis_image, (slice_obj.x_start, slice_obj.y_start), 
                (slice_obj.x_start, slice_obj.y_end), color, thickness)
        # Right vertical line
        cv2.line(vis_image, (slice_obj.x_end, slice_obj.y_start), 
                (slice_obj.x_end, slice_obj.y_end), color, thickness)
    
    # Draw sampling lines if provided (thinner, in gray)
    if v_sample_positions is not None and len(v_sample_positions) > 0:
        for x in v_sample_positions:
            if 0 <= x < width:
                cv2.line(vis_image, (x, 0), (x, height), SAMPLING_LINES_COLOR, SAMPLING_LINES_THICKNESS)
    
    if h_sample_positions is not None and len(h_sample_positions) > 0:
        for y in h_sample_positions:
            if 0 <= y < height:
                cv2.line(vis_image, (0, y), (width, y), SAMPLING_LINES_COLOR, SAMPLING_LINES_THICKNESS)
    
    print(f"Marked {len(uniform_slices)} uniform regions with red overlay")
    return vis_image

def save_final_slices(original_image, gray_image, final_slices, output_prefix, output_folder):
    """Save individual slices as separate images with sampling lines, filtering out uniform color slices."""
    height, width = original_image.shape[:2]
    
    # Create output folder if it doesn't exist
    os.makedirs(output_folder, exist_ok=True)
    
    slice_count = 0
    uniform_count = 0
    
    for slice_obj in final_slices:
        # Check if slice has uniform color using grayscale image
        if slice_obj.is_uniform_color(gray_image):
            uniform_count += 1
            print(f"Skipped uniform slice: {slice_obj} (size: {slice_obj.width}x{slice_obj.height}px)")
            continue
        
        # Get slice image from original (color) image
        slice_img = slice_obj.get_image_slice(original_image)
        slice_height, slice_width = slice_img.shape[:2]
        
        # Save slice directly without sampling lines
        output_path = os.path.join(output_folder, f"{output_prefix}_slice_{slice_count:03d}.png")
        cv2.imwrite(output_path, slice_img)
        print(f"Saved slice {slice_count}: {output_path} (size: {slice_obj.width}x{slice_obj.height}px, step: {slice_obj.step_created})")
        slice_count += 1
    
    print(f"Filtering complete: {slice_count} slices saved, {uniform_count} uniform slices skipped")

def main():
    """Main processing function."""
    # Check if CUDA is available for GPU acceleration
    gpu_available = cv2.cuda.getCudaEnabledDeviceCount() > 0
    print(f"GPU acceleration available: {gpu_available}")
    
    # Remove output folder if it exists, then create it fresh
    if os.path.exists(OUTPUT_FOLDER):
        import shutil
        shutil.rmtree(OUTPUT_FOLDER)
        print(f"Removed existing folder: {OUTPUT_FOLDER}")
    
    os.makedirs(OUTPUT_FOLDER, exist_ok=True)
    print(f"Created output folder: {OUTPUT_FOLDER}")
    
    # Load image
    if not Path(INPUT_IMAGE).exists():
        print(f"Error: Input image '{INPUT_IMAGE}' not found!")
        return
    
    # Load original image
    original_image = cv2.imread(INPUT_IMAGE)
    if original_image is None:
        print(f"Error: Could not load image '{INPUT_IMAGE}'!")
        return
    
    print(f"Loaded image: {INPUT_IMAGE} ({original_image.shape[1]}x{original_image.shape[0]})")
    
    # Convert to grayscale and immediately convert to integers
    if gpu_available:
        # Use GPU acceleration
        gpu_img = cv2.cuda_GpuMat()
        gpu_img.upload(original_image)
        gpu_gray = cv2.cuda.cvtColor(gpu_img, cv2.COLOR_BGR2GRAY)
        gray_image = gpu_gray.download().astype(np.int32)
    else:
        # Use CPU
        gray_image = cv2.cvtColor(original_image, cv2.COLOR_BGR2GRAY).astype(np.int32)
    
    print("Converted to grayscale and integers")
    
    # Step 1: Get horizontal splits from first column color changes
    initial_h_splits = get_horizontal_splits_from_first_column(gray_image)
    print(f"Initial horizontal splits from first column: {len(initial_h_splits) - 1} slices")
    
    # Steps 2+: Iterative splitting alternating between horizontal and vertical
    final_slices, all_slices = iterative_splitting(gray_image, initial_h_splits)
    
    # Create visualization
    if DISPLAY_SPLITS:
        # Get sample positions for visualization
        height, width = gray_image.shape
        v_sample_positions = np.linspace(0, width - 1, NUM_VERTICAL_LINES, dtype=int)
        h_sample_positions = np.linspace(0, height - 1, NUM_HORIZONTAL_LINES, dtype=int)
        
        vis_image = create_split_visualization(
            original_image,
            gray_image,          # Grayscale image for uniform detection
            all_slices,          # All slices from all steps
            final_slices,        # Final slices for uniform region detection
            v_sample_positions,  # Vertical sampling lines (gray)
            h_sample_positions   # Horizontal sampling lines (gray)
        )
        
        # Save visualization
        vis_output = os.path.join(OUTPUT_FOLDER, f"{OUTPUT_PREFIX}_visualization.png")
        cv2.imwrite(vis_output, vis_image)
        print(f"Saved visualization: {vis_output}")
    
    # Save individual slices
    if SAVE_INDIVIDUAL_SLICES:
        save_final_slices(original_image, gray_image, final_slices, OUTPUT_PREFIX, OUTPUT_FOLDER)
    
    print(f"Processing complete! Created {len(final_slices)} final slices.")

if __name__ == "__main__":
    main()
