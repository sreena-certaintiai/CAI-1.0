import os
import io
import uuid
import tempfile
from docx import Document  # python-docx for DOCX text extraction
from src.logging.config_log import error_log,debug_log
from src.llm.llm import request_mistral,log_llm_call,clean_dataframe_for_llm
import os
from dotenv import load_dotenv
import subprocess
import pdfplumber
import pandas as pd
from pdfplumber.utils import get_bbox_overlap, obj_to_bbox
import time
import pytesseract
import pdf2image
import numpy as np
from jinja2 import Environment, FileSystemLoader
import extract_msg
from pptx import Presentation
import fitz
from PIL import Image
import re


load_dotenv(override=True)


prompts_dir = os.getenv("PROMPTS")
env = Environment(loader=FileSystemLoader(prompts_dir))
prompt_table_summarization_template = env.get_template("table_summary.txt")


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
        error_log(400, f"exception occured: {str(e)}", "process_image", request_id)
        return ""


def find_dynamic_increase(spacings, request_id, multiplier=0.1):
    """
    Find the index where the line spacing increases suddenly based on dynamic threshold.

    Args:
        spacings (list): List of line spacing values.
        multiplier (float): Multiple of standard deviation to define the threshold.

    Returns:
        list: Indices where sudden increases occur.
    """
    try:
        debug_log(f"function started","find_dynamic_increase",request_id)
        if len(spacings) < 2:
            return []

        mean_spacing = np.mean(spacings)
        std_dev_spacing = np.std(spacings)

        # Dynamic threshold
        threshold = mean_spacing + (multiplier * std_dev_spacing)

        sudden_increases = []

        for i in range(1, len(spacings)):
            if spacings[i] - spacings[i - 1] > threshold:
                sudden_increases.append(i)

        return sudden_increases
    except Exception as e:
        error_log(400,f"exception occured: {str(e)}","find_dynamic_increase",request_id)

#txt handler
def extract_text_from_txt(blob_data,request_id):
    try:
        debug_log("function started","extract_text_from_txt",request_id)
        blob_data = blob_data.decode("utf-8")
        text = blob_data
        # debug_log(f"txt file returned {str(text)}","extract_text_from_txt",request_id)
        return text
    except Exception as e:
        error_log(400,f"exception occured: {str(e)}","extract_text_from_txt",request_id)
        return ""

# pdf handler
def process_pdf(pdf_data, request_id, projectid=None, companyid=None, blob_id=None):
    """Extract and process text from PDF documents"""
    try:
        debug_log("function_started", "process_pdf", request_id)
        file_content = " "

        with pdfplumber.open(io.BytesIO(pdf_data)) as pdf:
            number_of_images = len(pdf.pages)
            # debug_log(f"number_of_pages: {number_of_images}","process_pdf",request_id)
            pdf_images = pdf2image.convert_from_bytes(pdf_data, poppler_path=os.getenv('POPPLER_PATH'))
            for i in range(number_of_images):
                # debug_log(f"i: {i}","process_pdf",request_id)
                page = pdf.pages[i]
                table_markdown = []
                debug_log(f"page{i}: {page}", "process_pdf", request_id)
                filtered_page = page
                # debug_log(f"len(page.find_tables()): {len(page.find_tables())}","process_pdf",request_id)
                if len(page.find_tables()) > 0:
                    # results = []
                    for table in page.find_tables():
                        chars = page.chars
                        df = pd.DataFrame(table.extract())

                        df.columns = df.iloc[0]

                        def should_drop_column(column):
                            return (
                                    (column.name is None or column.name == '') and
                                    (column.dropna().apply(lambda x: x == '').all() or column.isna().all())
                            )

                        # Drop columns based on the condition
                        df = df.loc[:, ~df.apply(should_drop_column, axis=0)]

                        # calling preprocess dataframe
                        df = clean_dataframe_for_llm(df, request_id)

                        markdown = None
                        if not df.empty:
                            markdown = df.drop(0).to_markdown(index=False)

                        if markdown is None:
                            debug_log("skipping markdown because it is None", "procees_pdf", request_id)
                            continue

                        prompt_table_summarization = prompt_table_summarization_template.render({"markdown": markdown})
                        temperature = os.getenv("temperature")
                        max_new_tokens = os.getenv("max_seq_len")
                        data = {
                            "temperature": temperature,
                            "max_new_tokens": max_new_tokens,
                            "prompt": prompt_table_summarization
                        }
                        text, result, data, llm_response_status, llm_time_taken, other_time, model = request_mistral(
                            data, request_id)
                        status = log_llm_call("blob_table_summarization", blob_id, projectid, companyid, None,
                                              text, len(text) if text != None else None, model,
                                              prompt_table_summarization, temperature, max_new_tokens,
                                              len(prompt_table_summarization) if prompt_table_summarization != None else None,
                                              llm_response_status, llm_time_taken, other_time, request_id)
                        # debug_log(f"llm call saved status: {status}","process_pdf",request_id)

                        # get filtered_page object
                        filtered_page = filtered_page.filter(
                            lambda obj: get_bbox_overlap(obj_to_bbox(obj), table.bbox) is None)

                        # append table summaries
                        table_markdown.append(text)

                text_simple = filtered_page.extract_text_lines(extra_attrs=["fontname", "size", "doctop"])
                sentences = [text_simple[j] for j in range(len(text_simple))]

                # debug_log(f"sentences: {sentences}","process_pdf",request_id)
                sentences = sorted(sentences, key=lambda x: x.get("top"))

                paragraphs = []
                spaces_distances = [sentences[j]["top"] - sentences[j - 1]["bottom"] for j in range(1, len(sentences))]
                distances = find_dynamic_increase(spaces_distances, request_id)

                para = ""
                for j, sentence in enumerate(sentences):
                    if j in distances:
                        para = para + " " + sentence["text"]
                        para = para.strip()
                        if len(para) >= 1:
                            paragraphs.append(para)
                        para = ""
                    else:
                        para = para + " " + sentence["text"]
                        para = para.strip()
                if para:
                    para = para.strip()
                    if len(para) >= 1:
                        paragraphs.append(para)

                for mk in table_markdown:
                    paragraphs.append(mk)

                text = "\n\n".join(paragraphs)
                if len(text) < 200:
                    pil_image = pdf_images[i]
                    text = process_image(pil_image, request_id)
                file_content = file_content + "\n\n" + str(text)
        return file_content
    except Exception as e:
        error_log(400, f"Exception occured: {str(e)}", "process_pdf", request_id)
        return ""


# docx handler
def process_docx(blob_data, request_id, projectid=None, companyid=None, blob_id=None):
    """Extract and process text from DOCX documents"""
    try:
        debug_log("function started", "process_docx", request_id)
        text = ''
        # Use python-docx to extract text from DOCX
        temp_file = tempfile.NamedTemporaryFile(delete=False)
        temp_file.write(blob_data)
        temp_file.close()

        doc = Document(temp_file.name)
        # debug_log("created document object","process_docx",request_id)
        table_index = 0
        paragraph_index = 0
        for element in doc.element.body:
            # debug_log("inside for loop","process_docx",request_id)
            if element.tag.endswith('p'):  # Paragraph
                # debug_log("element is a paragraph","process_docx",request_id)
                paragraph = doc.paragraphs[paragraph_index]
                text = text + '\n\n' + paragraph.text
                paragraph_index = paragraph_index + 1
            elif element.tag.endswith('tbl'):  # Table
                # debug_log("element is a table","process_docx",request_id)
                table = doc.tables[table_index]
                table_index = table_index + 1
                # Convert table to DataFrame
                data = []
                for row in table.rows:
                    data.append([cell.text.strip() for cell in row.cells])

                df = pd.DataFrame(data[1:], columns=data[0])

                markdown = None

                # Preprocess DataFrame
                df = clean_dataframe_for_llm(df, request_id)

                if not df.empty:
                    # Convert DataFrame to Markdown
                    markdown = df.to_markdown(index=False)

                if markdown is None:
                    debug_log("skipping markdown because it is None", "process_docx", request_id)
                    continue

                prompt_table_summarization = prompt_table_summarization_template.render({"markdown": markdown})

                temperature = os.getenv("temperature")
                max_new_tokens = os.getenv("max_seq_len")
                data = {
                    "temperature": temperature,
                    "max_new_tokens": max_new_tokens,
                    "prompt": prompt_table_summarization
                }
                table_summary_text, result, data, llm_response_status, llm_time_taken, other_time, model = request_mistral(
                    data, request_id)
                status = log_llm_call("blob_table_summarization", blob_id, projectid, companyid, None,
                                      table_summary_text,
                                      len(table_summary_text) if table_summary_text != None else None, model,
                                      prompt_table_summarization, temperature, max_new_tokens,
                                      len(prompt_table_summarization) if prompt_table_summarization != None else None,
                                      llm_response_status, llm_time_taken, other_time, request_id)
                # debug_log(f"llm call saved status: {status}","process_docx",request_id)
                text = text + '\n\n' + table_summary_text

        # Clean up temporary file
        os.remove(temp_file.name)

        return text
    except Exception as e:
        error_log(400, f"exception occured: {str(e)}", "process_docx", request_id)
        return text


# doc handler
def process_doc(blob_data, request_id, projectid=None, companyid=None, blob_id=None):
    try:
        # Define the paths for temporary files
        debug_log(f"function started", "process_doc", request_id)
        filename = str(uuid.uuid1())
        directory = os.path.join('src', 'static')
        input_path = os.path.join('src', 'static', filename + ".doc")
        output_path = os.path.join('src', 'static', filename + ".docx")

        # Write the DOC bytes to a temporary file
        # debug_log(f"creating temperory doc file","process_doc",request_id)
        with open(input_path, 'wb') as f:
            f.write(blob_data)
        f.close()

        # Convert the DOC file to DOCX using LibreOffice in headless mode
        try:
            # debug_log(f"converting doc file to docx file","process_doc",request_id)
            result = subprocess.run(
                ['libreoffice', '--headless', '--convert-to', 'docx', '--outdir', directory, input_path],
                check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)

            # Read the DOCX file into memory
            # debug_log(f"reading docx file","process_doc",request_id)
            with open(output_path, 'rb') as f:
                docx_bytes = f.read()
            f.close()

            # debug_log(f"triggering another function for docx file","process_doc",request_id)
            try:
                result = os.remove(input_path)
            except Exception as e:
                debug_log(f"couldn't delete file: {input_path}", "process_doc", request_id)
                try:
                    os.remove(output_path)
                except Exception as e:
                    debug_log(f"couldn't delete file: {output_path}", "process_doc", request_id)
            return process_docx(docx_bytes, request_id, projectid=projectid, companyid=companyid, blob_id=blob_id)
        except Exception as e:
            error_log(400, f"exception occured: {str(e)}", "process_doc", request_id)
            try:
                os.remove(input_path)
            except Exception as e:
                debug_log(f"couldn't delete file: {input_path}", "process_doc", request_id)
                try:
                    os.remove(output_path)
                except Exception as e:
                    debug_log(f"couldn't delete file: {output_path}", "process_doc", request_id)
            return ""
    except Exception as e:
        error_log(400, f"exception occured: {str(e)}", "process_doc", request_id)
        try:
            os.remove(input_path)
        except Exception as e:
            debug_log(f"couldn't delete file: {input_path}", "process_doc", request_id)
            try:
                os.remove(output_path)
            except Exception as e:
                debug_log(f"couldn't delete file: {output_path}", "process_doc", request_id)
        return ""


# txt handler
def extract_text_from_txt(blob_data, request_id):
    try:
        debug_log("function started", "extract_text_from_txt", request_id)
        blob_data = blob_data.decode("utf-8")
        text = blob_data
        # debug_log(f"txt file returned {str(text)}","extract_text_from_txt",request_id)
        return text
    except Exception as e:
        error_log(400, f"exception occured: {str(e)}", "extract_text_from_txt", request_id)
        return ""


# msg file handler
def read_msg_file(file_bytes, request_id):
    try:
        debug_log("function started", "read_msg_file", request_id)

        # Load the .msg file
        msg = extract_msg.Message(io.BytesIO(file_bytes))

        # Extract data
        data = {
            "subject": msg.subject,
            "sender": msg.sender,
            "date": msg.date,
            "body": msg.body,
            "attachments": [attachment.longFilename for attachment in msg.attachments]
        }

        return data["body"]
    except Exception as e:
        error_log(400, f"exception occured: {str(e)}", "read_msg_file", request_id)
        return ""


# pptx file handler
def extract_pptx_text_from_memory(file_bytes, request_id):
    try:
        debug_log("function started", "extract_pptx_text_from_memory", request_id)

        # Load the presentation from memory
        presentation = Presentation(io.BytesIO(file_bytes))

        # Extract text from each slide
        slides_data = []
        for slide in presentation.slides:
            slide_text = []
            for shape in slide.shapes:
                if hasattr(shape, "text"):
                    slide_text.append(shape.text)
            slides_data.append("\n".join(slide_text))

        slides_text = "\n\n".join(slides_data)

        return slides_text
    except Exception as e:
        error_log(400, f"exception occured: {str(e)}", "extract_pptx_text_from_memory", request_id)
        return ""
