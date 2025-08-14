from src.logging.config_log import error_log, debug_log
import datetime
import os
from dotenv import load_dotenv
import pandas as pd
import spacy
from src.llm.llm import nltk_word_tokens

load_dotenv(override=True)

nlp = spacy.load('en_core_web_sm')


# Function to splitting of paragraph based on content length
def split_by_context_length(text, request_id):
    try:

        from src.utils.utils import fetch_ai_configuration
        debug_log("function started","split_by_context_length",request_id)
        debug_log(f"text: {text[:50]}","split_by_context_length",request_id)
        context_length = fetch_ai_configuration("embedding_model_context_length",cast_type="int",default=512)
        
        token_length = nltk_word_tokens(text,request_id)
        if token_length<=context_length:
            return [text]
        else:
            # split by sentences
            paragraphs = []
            current_paragraph = ""
            doc = nlp(text)
            sentences = list(doc.sents)
            for sentence in sentences:
                sentence = sentence.text
                debug_log(f"sentence: {sentence}", "split_by_context_length", request_id)
                temp_text = current_paragraph + " " + sentence
                temp_text_token_length = nltk_word_tokens(temp_text, request_id)
                if temp_text_token_length <= context_length:  # +1 for space or period
                    current_paragraph = temp_text
                else:
                    debug_log(f"len(current_paragraph): {len(current_paragraph)}", "split_by_context_length",
                              request_id)
                    paragraphs.append(current_paragraph)
                    current_paragraph = sentence
                debug_log(f"current_paragraph: {current_paragraph}", "split_by_context_length", request_id)

            debug_log(f"current_paragraph: {current_paragraph}", "split_by_context_length", request_id)
            if current_paragraph:
                debug_log(f"len(current_paragraph): {len(current_paragraph)}", "split_by_context_length", request_id)
                paragraphs.append(current_paragraph)
            debug_log(f"paragraphs: {paragraphs}", "split_by_context_length", request_id)
            debug_log(f"len(paragraphs): {len(paragraphs)}", "split_by_context_length", request_id)
            return paragraphs
    except Exception as e:
        error_log(400, f"exception occured: {str(e)}", "split_by_context_length", request_id)
        return [text]


# Function to do text chunking first by paragraph[using "\n\n" as a seperator] and then by sentences[using "\n" as a seperator]
def chunk_text(data, request_id):
    try:
        debug_log("function started", "chunk text", request_id)
        debug_log(f"data: {data[:100]}", "chunk text", request_id)

        if not isinstance(data, str):
            debug_log("data is not a string", "chunk_text", request_id)
            return []

        # creating empty list
        chunks = []

        para_chunk = ""
        from src.utils.utils import fetch_ai_configuration
        #get context length of embedding model
        #splitting data based of \n\n seperator
        context_length = fetch_ai_configuration("embedding_model_context_length",cast_type="int",default=512)
        
        data = data.split('\n\n')
        data = [s.strip() for s in data if s and s.strip()]

        # append paragraphs in chunks
        for i, para in enumerate(data):
            debug_log(f"i:{i}", "chunk_text", request_id)
            debug_log(f"para:{para}", "chunk_text", request_id)
            para_chunk = para
            para_chunk_tokens = nltk_word_tokens(para_chunk, request_id)
            if para_chunk_tokens <= context_length:
                chunks.append(para_chunk)
                para_chunk = ""
                continue

            # splitting paragraph into group of lines that comes under the context length of embedding model
            # debug_log(f"para_chunk: {para_chunk}","chunk_text",request_id)
            para_chunks = split_by_context_length(para_chunk, request_id)

            for j, para_chunk in enumerate(para_chunks):
                chunks.append(para_chunk)
            para_chunk = ""
            # debug_log(f"para_chunks: {para_chunks}","chunk_text",request_id)
            # debug_log(f"len(para_chunks): {len(para_chunks)}","chunk_text",request_id)

        # handling scenario where if there are still pending chunks of pargraphs left to be inserted in chunks[]
        if para_chunk:
            para_chunks = split_by_context_length(para_chunk, request_id)
            # debug_log(f"para_chunks: {para_chunks}","chunk_text",request_id)
            # debug_log(f"len(para_chunks): {len(para_chunks)}","chunk_text",request_id)
            for j, para_chunk in enumerate(para_chunks):
                chunks.append(para_chunk)
        # debug_log(f"chunks: {chunks}","chunk_text",request_id)
        # debug_log(f"len(chunks): {len(chunks)}","chunk_text",request_id)
        return chunks
    except Exception as e:
        error_log(400, f"exception occured: {str(e)}", "chunk_text", request_id)
        return []


# Temperory function to do table chunking [In Progress]
def chunk_table(data, request_id):
    try:
        debug_log("function started", "chunk_table", request_id)

        if not isinstance(data, pd.DataFrame):
            debug_log("data is not a dataframe", "chunk_table", request_id)
            return []

        # creating empty list
        chunks = []

        # append tables in chunks
        return chunks
    except Exception as e:
        error_log(400, f"exception occured: {str(e)}", "chunk_table", request_id)
        return chunks


# Temperory function to do json chunking [In Progress]
def chunk_json(data, request_id):
    try:
        debug_log("function started", "chunk_json", request_id)

        if not isinstance(data, dict):
            debug_log("data is not a dictionary", "chunk_json", request_id)
            return []

        # creating empty list
        chunks = []

        # if 
        return chunks
    except Exception as e:
        error_log(400, f"exception occured:{str(e)}", "chunk_json", request_id)
        return chunks