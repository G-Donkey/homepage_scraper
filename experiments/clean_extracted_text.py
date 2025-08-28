#!/usr/bin/env python3
"""
Clean Extracted Text
===================
Cleans the existing extracted text file by removing time stamps, 
trailing symbols, and short lines.
"""

import re
from pathlib import Path

def clean_text_line(text: str) -> str:
    """Enhanced text cleaning - normalize whitespace, remove time stamps, symbols, and short content."""
    if not text:
        return ""
    
    # Normalize whitespace
    text = re.sub(r'\s+', ' ', text.strip())
    
    # Remove time indications at the beginning of lines (e.g., "10:35", "08:40", "0/:45")
    text = re.sub(r'^\d{1,2}[:/]\d{2}\s*', '', text)
    
    # Remove leading symbols and patterns like "= 8", "+)", "+]", "e LIVE", etc.
    text = re.sub(r'^[=+\-|><\[\]{}():;#@&*%$!~`^\\/"\'.,?]*\s*', '', text)
    text = re.sub(r'^[a-z]\s+LIVE\s+', '', text, flags=re.IGNORECASE)
    
    # Remove trailing symbols and time patterns like "+)", "+]", "|", "35:42", "0:58", etc.
    text = re.sub(r'\s*[+=:;|><\[\]{}()#@&*%$!~`^\\/"\'.,?]*\s*$', '', text)
    text = re.sub(r'\s*\d{1,2}:\d{2}\s*$', '', text)  # Remove trailing timestamps
    
    # Remove lines that start with single symbols or short codes
    if re.match(r'^[=+\-|><\[\]{}():;#@&*%$!~`^\\/"\'.,?]\s*$', text):
        return ""
    
    # Remove lines that are too short (less than 30 characters)
    if len(text) < 30:
        return ""
    
    # Remove lines that are only punctuation/symbols
    if re.match(r'^[\W_\s]+$', text):
        return ""
    
    return text.strip()

def main():
    input_file = Path("extracted_homepage_text.txt")
    output_file = Path("extracted_homepage_text_clean.txt")
    
    if not input_file.exists():
        print(f"❌ Input file {input_file} not found!")
        return
    
    # Read the original file
    with open(input_file, 'r', encoding='utf-8') as f:
        lines = f.readlines()
    
    print(f"📄 Processing {len(lines)} lines...")
    
    # Clean each line
    cleaned_lines = []
    removed_count = 0
    
    for line in lines:
        cleaned = clean_text_line(line.strip())
        if cleaned:
            cleaned_lines.append(cleaned)
        else:
            removed_count += 1
    
    # Write cleaned lines to output file
    with open(output_file, 'w', encoding='utf-8') as f:
        for line in cleaned_lines:
            f.write(line + "\n")
    
    print(f"✅ Cleaning complete!")
    print(f"   • Original lines: {len(lines)}")
    print(f"   • Cleaned lines: {len(cleaned_lines)}")
    print(f"   • Removed lines: {removed_count}")
    print(f"   • Output saved to: {output_file}")

if __name__ == "__main__":
    main()
