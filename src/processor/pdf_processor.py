from src.logging.config_log import error_log,debug_log
import time
import pytesseract
import fitz
from PIL import Image
import re

# image handler
def process_image(image, request_id):
    try:
        debug_log("function started", "process_image", request_id)
        start_time = time.time()

        # pytesseract.pytesseract.tesseract_cmd = r'C:\Program Files\Tesseract-OCR\tesseract.exe'

        text = pytesseract.image_to_string(image, lang="eng")

        debug_log(f"ocr time taken: {str(time.time() - start_time)}", "process_image", request_id)
        return text
    except Exception as e:
        error_log(400, f"exception occurred: {str(e)}", "process_image", request_id)
        return ""

def merge_short_lines(text, threshold=30):
    lines = text.strip().splitlines()
    merged_lines = []
    i = 0
    while i < len(lines):
        line = lines[i].strip()
        if len(line) < threshold:
            # Try to merge with previous line if it's not too long
            if merged_lines and len(merged_lines[-1]) < 120:
                merged_lines[-1] = merged_lines[-1].rstrip() + " " + line
            elif i + 1 < len(lines):
                next_line = lines[i + 1].strip()
                line = line + " " + next_line
                merged_lines.append(line)
                i += 1  # Skip next line since we merged it
            else:
                merged_lines.append(line)
        else:
            merged_lines.append(line)
        i += 1
    return "\n".join(merged_lines)

# pdf handler
def process_pdf(pdf_data, request_id, projectid=None, companyid=None, blob_id=None):
    """Extract and process text from PDF documents"""
    try:
        debug_log("function_started", "process_pdf", request_id)
        file_content = " "

        doc = fitz.open(stream=pdf_data, filetype="pdf")
        number_of_pages = doc.page_count

        for i in range(number_of_pages):
            page = doc.load_page(i)
            debug_log(f"page{i}: {page}", "process_pdf", request_id)

            # --- Extract plain text directly ---
            text = page.get_text()

            # --- Fallback to OCR if the text is too short ---
            if len(text.strip()) < 200:
                pix = page.get_pixmap(dpi=300)
                img = Image.frombytes("RGB", (pix.width, pix.height), pix.samples)
                text = process_image(img, request_id)

            # --- Step 1: Clean up whitespace and excessive newlines ---
            text = re.sub(r'[ \t]+\n+', '\n', text.strip())
            text = re.sub(r'\n{3,}', '\n\n', text)

            # --- Step 2: Merge short lines ---
            text = merge_short_lines(text)

            file_content = file_content + "\n\n" + text

        doc.close()
        return file_content

    except Exception as e:
        error_log(400, f"Exception occurred: {str(e)}", "process_pdf", request_id)
        return ""


