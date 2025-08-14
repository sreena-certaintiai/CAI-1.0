import json
import re
import string
import time
import uuid

import pandas as pd
import requests
from dotenv import load_dotenv
from jinja2 import Environment, FileSystemLoader

from src.db.connect_db import connect_with_sql, fetch_df, get_redis_engine
from src.logging.config_log import debug_log, error_log, success_log
from src.summarizer.summarizer import summarize

import nltk
from nltk.tokenize import word_tokenize
import spacy

from sentence_transformers import SentenceTransformer
import torch
import time
import random
from tenacity import retry, stop_after_attempt, wait_exponential, retry_if_exception_type
import requests.exceptions

# Load once globally (to avoid repeated loading)
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# Function to load model with retry logic and fallback options
def load_sentence_transformer_model(model_name, device, max_retries=2):
    try:
        from src.utils.utils import fetch_ai_configuration
        debug_log(f"Loading SentenceTransformer model: {model_name}", "load_sentence_transformer_model")

        # Define retry decorator for handling rate limiting
        @retry(
            stop=stop_after_attempt(max_retries),
            wait=wait_exponential(multiplier=1, min=4, max=10),
            retry=retry_if_exception_type((requests.exceptions.HTTPError, ConnectionError, OSError)),
            before_sleep=lambda retry_state: debug_log(
                f"Rate limit hit, retrying in {retry_state.next_action.sleep} seconds [Retry {retry_state.attempt_number}/{max_retries}]",
                "load_sentence_transformer_model"
            )
        )
        def load_with_retry(model_to_load):
            return SentenceTransformer(model_to_load, device=device)

        # Try to load the primary model
        try:
            return load_with_retry(model_name)
        except Exception as primary_error:
            error_log(400, f"Failed to load primary model {model_name}: {str(primary_error)}. Trying fallback models.", "load_sentence_transformer_model")

            # List of fallback models in order of preference
            fallback_models = [
                "all-MiniLM-L6-v2",  # Small, fast model that's widely used
                "paraphrase-MiniLM-L3-v2",  # Even smaller model
                "distiluse-base-multilingual-cased-v1"  # Multilingual fallback
            ]

            # Try each fallback model
            for fallback_model in fallback_models:
                try:
                    debug_log(f"Attempting to load fallback model: {fallback_model}", "load_sentence_transformer_model")
                    model = load_with_retry(fallback_model)
                    debug_log(f"Successfully loaded fallback model: {fallback_model}", "load_sentence_transformer_model")
                    return model
                except Exception as fallback_error:
                    error_log(400, f"Failed to load fallback model {fallback_model}: {str(fallback_error)}", "load_sentence_transformer_model")

            # If all fallbacks fail, try to load a local model if available
            try:
                # Check if a local model is configured
                local_model_path = fetch_ai_configuration("LOCAL_EMBEDDING_MODEL", cast_type="string", default=None)
                if local_model_path:
                    debug_log(f"Attempting to load local model from: {local_model_path}", "load_sentence_transformer_model")
                    model = SentenceTransformer(local_model_path, device=device)
                    debug_log(f"Successfully loaded local model", "load_sentence_transformer_model")
                    return model
            except Exception as local_error:
                error_log(400, f"Failed to load local model: {str(local_error)}", "load_sentence_transformer_model")

            # If all attempts fail, raise the original error
            raise primary_error

    except Exception as e:
        error_log(400, f"Failed to load any SentenceTransformer model after multiple attempts: {str(e)}", "load_sentence_transformer_model")
        # Return None to indicate failure, callers should handle this case
        return None

# Try to load the model with retry logic and fallbacks
MODEL = load_sentence_transformer_model("jinaai/jina-embedding-s-en-v1", DEVICE)

#Load spaCy English model
nlp = spacy.load("en_core_web_sm")
nltk.download('punkt_tab')

#loading environment variables
load_dotenv(override=True)

#getting redis engine connection engine
status,redis_engine = get_redis_engine()
debug_log(f"redis_db connection status: {status}","llm")

#getting sql db connection engine
sql_db_status,sql_db_engine = connect_with_sql()
debug_log(f"sql_db connection status: {sql_db_status}","llm")

#loading prompt templates
from src.utils.utils import fetch_ai_configuration
prompts_dir = fetch_ai_configuration("PROMPTS",cast_type="string",default="./src/prompts")
env = Environment(loader=FileSystemLoader(prompts_dir))
prompt_generate_summary_section_template = env.get_template("summary.txt")
prompt_assessment_qa_template = env.get_template("assessment.txt")
prompt_generate_interactions_template = env.get_template("interactions.txt")
prompt_recursive_summarize_template = env.get_template("recurssive_summarize.txt")
prompt_refine_summary_template = env.get_template("section_summarize_1.txt")


# Function to get potential type of information
def get_document_type():
    try:
        document_descriptions = ""
        document_descriptions_dict = {}

        #querying database for getting document types and descriptions
        query = "select document_type, document_type_description from certaintimaster.master_document_type_mapping;"
        document_types_status, document_types = fetch_df(query,sql_db_engine)

        #setting defult values for document descriptions        
        document_descriptions = """1. sow: these represents a legal binding document that caotures and defines all the work management aspects of a project.\n2. technical documents: "these relates to the application, purpose, creation or architecture of a product or services in the project\n3. project status reports: they represents the progress or analysis conclusions of project at a certain period of time.\n4. jira dumps: these a data exports from a Jira system which was involved in the project\n5. minutes of meetings (MOMs): these will be having all the decisions and actions taken during meeting that happened during the project"""

        #iterating and creating document descriptions on basis of there document type
        if document_types_status and isinstance(document_types,pd.DataFrame) and not document_types.empty:
            pot_document_descriptions = ""
            for index, row in document_types.iterrows():
                document_type = row["document_type"] 
                document_type_description = row["document_type_description"]
                document_descriptions_dict[document_type] = document_type_description
                pot_document_descriptions+=f"{index+1}. {document_type}: {document_type_description}\n"
            document_descriptions = pot_document_descriptions

        return document_descriptions,document_descriptions_dict
    except Exception as e:
        error_log("400",f"exception occured: {str(e)}","get_document_type","default")

        return document_descriptions,document_descriptions_dict

# Getting document descriptions for sending to llm [consists various documents types, alog with their descriptions]
document_descriptions,document_descriptions_dict = get_document_type()

def remove_stop_words(text,requestId):
  try:
    debug_log("function started","remove_stop_words",requestId)
    doc = nlp(text)
    filtered_words = [token.text for token in doc if not token.is_stop]
    clean_text = ' '.join(filtered_words)
    return clean_text
  except Exception as e:
    error_log(400,f"exception occured: {str(e)}","remove_stop_words",requestId)
    return text

def nltk_word_tokens(text,requestId):
    try:
        debug_log("function started", "embedding_token_count", requestId)

        # Check if MODEL is available
        if MODEL is None:
            debug_log("SentenceTransformer model not available, using fallback token counting method", "embedding_token_count", requestId)
            # Fallback to a simple word count as approximation
            tokens = word_tokenize(text)
            token_count = len(tokens)
            debug_log(f"Token count from fallback method: {token_count}", "embedding_token_count", requestId)
            return token_count

        # The model tokenizer handles internal splitting
        # Token count can be approximated using tokenizer
        tokenizer = MODEL.tokenizer
        inputs = tokenizer(text, return_tensors="pt", truncation=False)

        token_count = inputs['input_ids'].shape[1]
        debug_log(f"Token count from SentenceTransformer: {token_count}", "embedding_token_count", requestId)
        return token_count
    except Exception as e:
        error_log(400, f"exception occurred: {str(e)}", "embedding_token_count", requestId)
        # Fallback to a simple approximation
        try:
            tokens = word_tokenize(text)
            token_count = len(tokens)
            debug_log(f"Token count from fallback method after exception: {token_count}", "embedding_token_count", requestId)
            return token_count
        except:
            # If all else fails, use a very simple approximation
            word_count = len(text.split())
            debug_log(f"Using simple word count as fallback: {word_count}", "embedding_token_count", requestId)
            return word_count

# Function to log llm callHere I will be defining a log_llm_call 
def log_llm_call(service,service_id,projectid,companyid,projectcode,response_text,response_length,model,prompt,temperature,max_new_tokens,prompt_length,response_status,llm_time_taken,other_time,request_id):
    try:
        debug_log("function started","log_llm_call",request_id)

        #checking boolean response_status 
        if response_status:
            response_status = "success"
        else:
            response_status = "failed"

        #creating dataframe to insert into llm log 
        df = pd.DataFrame({ "id":[str(uuid.uuid1())],"llm_model":[str(model) if model!=None else ""],"projectId":[str(projectid) if projectid!=None else ""], 
                           "projectCode":[str(projectcode) if projectcode!=None else ""],"companyId":[str(companyid) if companyid!=None else ""], 
                           "service_id":[str(service_id) if service_id!=None else ""], "prompt":[str(prompt) if prompt!=None else ""],
                            "service":[str(service) if service!=None else ""], "temperature":[float(temperature) if temperature!=None else float(0)],
                           "max_tokens":[float(max_new_tokens) if max_new_tokens!=None else float(0)],"response_text":[str(response_text) if response_text!=None else ""],
                           "response_length":[float(response_length) if response_length!=None else float(0)],"prompt_length":[float(prompt_length) if prompt_length!=None else float(0)],
                           "response_status":[response_status if response_status!=None else None],"llm_time_taken":[float(llm_time_taken) if llm_time_taken!=None else float(0)],
                           "other_time":[float(other_time) if other_time!=None else float(0)],"createdby":["system"],"request_id":request_id}, 
                           columns=["id", "llm_model", "projectId", "projectCode", "companyId", "service_id", "prompt", "service", "temperature", "max_tokens", "response_text", 
                                    "response_length", "prompt_length", "response_status", "llm_time_taken", "other_time", "createdby", 'request_id'])

        #sql insertion
        inti = time.time()
        df.to_sql("master_ai_llm_logs", sql_db_engine, if_exists="append", index=False)
        debug_log(f"sql insert time taken: {str(time.time()-inti)}","log_llm_call",request_id)
        return True
    except Exception as e:
        error_log(400,f"exception occured: {str(e)}","log_llm_call",request_id)
        return False

# Function to get status of a llm call sent to our gpu server by qurying redis
def get_result_redis(task_id,request_id,retry=False):
    try:
        # debug_log(f"querying redis for task_id: {task_id}","get_result_redis",request_id)
        query = f"celery-task-meta-{task_id}"
        # debug_log(f"redis query: {query}","get_result_redis",request_id)
        result = redis_engine.get(query)
        if result is None:
            debug_log(f"No result for redis task: {task_id}","get_result_redis",request_id)
            return False, result
        else:
            result = json.loads(result)
            status = result.get("status")
            debug_log(f"status for redis task: {task_id} is: {status}","get_result_redis",request_id)
            if status == "SUCCESS":
                return True, result
            else:
                return False, result
            time.sleep(1)       #Added one second delay to avoid re-checking redis for result
    except Exception as e:
        error_log(400,f"exception occured in task: {task_id}: {str(e)}","get_result_redis",request_id)
        if not retry:
            result = get_result_redis(task_id,request_id,retry=True)
        return False, None

# Function to call llm for inference
def request_mistral(data,request_id,retry=False):
    try:
        result = {}

        #setting default values 
        llm_response_status=False
        llm_time_taken=None
        other_time=None

        #setting model params
        model = "llama3.2:1bIns"
        from src.utils.utils import fetch_ai_configuration
        mistral_call_timeout = fetch_ai_configuration("mistral_call_timeout", cast_type="int", default=360)
        mistral_retry_wait = fetch_ai_configuration("mistral_retry_wait", cast_type="int", default=6)
        api_endpoint = fetch_ai_configuration("api_endpoint", cast_type="string",default="https://rdc-stage-cognition-m1.certainti.ai/inference")

        #setting init_start
        init_start=time.time()

        #setting retry
        if retry:
            time.sleep(mistral_retry_wait)

        #setting response      
        response = requests.get(api_endpoint, data=json.dumps(data), headers={'Content-Type': 'application/json'}, timeout=mistral_call_timeout)
        result = response.json()

        #getting response from status_code as 200
        if response.status_code == 200:
            result = response.json()
            task_id = result.get('task_id', None)
            # debug_log(f"prompt is: {str(data)}","request_mistral", request_id)
            debug_log(f"response to request_mistral is: {str(task_id)}","request_mistral", request_id)
            # debug_log(f"function ending time taken: {str(time.time() - init_start)}","request_mistral", request_id)
            isproccessed=False
            while not isproccessed:
                isproccessed,result = get_result_redis(task_id,request_id)
                if isproccessed:
                    date = result.get("date_done")
                    task_id = result.get("task_id")
                    sub_result = result.get("result")
                    time_taken = sub_result.get("time")
                    debug_log(f"actual time_taken by llm: {time_taken}","request_mistral",request_id)
                    generated_text = sub_result.get("result") 
                    try:
                        delete_status = redis_engine.delete(f"celery-task-meta-{task_id}")
                        debug_log(f"delete status for redis task: {task_id} is: {delete_status}","request_mistral",request_id)
                    except Exception as e:
                        debug_log(f"exception occured: {str(e)} when deleting redis task: {task_id}","request_mistral",request_id)
                    llm_response_status = True
                    llm_time_taken = time_taken
                    # debug_log(f"time_taken: {time_taken}","request_mistral",request_id)
                    # debug_log(f"init_start: {init_start}","request_mistral",request_id)
                    if init_start is not None and time_taken is not None:
                        other_time = float(time.time() - init_start) - float(time_taken)
                    else:
                        other_time = 0

                    if not generated_text:
                        if retry == False:
                            return request_mistral(data,request_id,retry=True)

                    return generated_text,result,data,llm_response_status,llm_time_taken,other_time,model
                time.sleep(0.2)
        else:
            # debug_log(f"prompt is: {str(data)}","request_mistral", request_id)
            debug_log(f"Failed to generate text. Status code: {response.status_code}","request_mistral", request_id)
            debug_log(response.text,"request_mistral", request_id)
            # debug_log(f"function ending time taken: {str(time.time() - init_start)}","request_mistral", request_id)
            if retry==False:
                return request_mistral(data,request_id,retry=True)
            other_time = (time.time() - init_start)
            return None,result,data,llm_response_status,llm_time_taken,other_time,model
    except requests.exceptions.RequestException as e:
        debug_log(f"mistral request failed: {str(e)}","request_mistral", request_id)
        if retry==False:
            return request_mistral(data,request_id,retry=True)
        other_time = (time.time() - init_start)
        return None,result,data,llm_response_status,llm_time_taken,other_time,model
    except Exception as e:
        error_log(400,f"exception occured: {str(e)}","request_mistral", request_id)
        if retry==False:
            return request_mistral(data,request_id,retry=True)
        other_time = (time.time() - init_start)
        return None,result,data,llm_response_status,llm_time_taken,other_time,model

# Function to preprocess and clean a dataframe before sending it to llm for generating summaries [used in document ingestion]
def clean_dataframe_for_llm(df,request_id):
    try:
        debug_log("function started","clean_dataframe_for_llm",request_id)
        # Drop rows with all values as NaN or empty
        df = df.dropna(how='all')
        # debug_log("dropped null value rows","clean_dataframe_for_llm",request_id)

        # Strip whitespace from string columns
        for col in df.select_dtypes(include=['object']).columns:
            df[col] = df[col].str.strip()
        # debug_log("stripped extra whitespaces","clean_dataframe_for_llm",request_id)

        # Remove duplicate rows
        df = df.drop_duplicates()
        # debug_log("dropped duplicate rows","clean_dataframe_for_llm",request_id)

        # Remove punctuation and convert to lowercase for string columns
        for col in df.select_dtypes(include=['object']).columns:
            df[col] = df[col].apply(
                lambda x: x.translate(str.maketrans('', '', string.punctuation)).lower() 
                if isinstance(x, str) else x
            )
        # debug_log("punctuations removed","clean_dataframe_for_llm",request_id)

        # Reset index for cleaner output
        df = df.reset_index(drop=True)

        # debug_log(f"filtered df is: {df}","clean_dataframe_for_llm",request_id)
        return df
    except Exception as e:
        error_log(400,f"exception occured; {str(e)}","clean_dataframe_for_llm",request_id)
        return df

# Function to preprocess text before creating its embedding 
def preprocess_text(text,request_id):
    try:
        debug_log("function started","preprocess_text",request_id)
        new_preprocessed_text = text

        #make it lowercase
        text = text.lower().strip()

        #removing stop words
        text = remove_stop_words(text,request_id)

        #remove punctuation
        punctuationfree ="".join([i for i in text if i not in string.punctuation])

        #removing blank lines
        lines = [line for line in punctuationfree.splitlines() if line.strip()]
        filtered_text = "\n".join(lines)

        new_preprocessed_text = filtered_text
        debug_log(f"text to embed is: {new_preprocessed_text}","get_embedding",request_id)
        return new_preprocessed_text
    except Exception as e:
        error_log(400,f"exception occured: {str(e)}","preprocess_text",request_id)
        return new_preprocessed_text

# Function to get embedding of a piece of text      
def get_nltk_embedding(text, request_id):
    """
    Generate embeddings using NLTK's tokenizer.

    This function is used as a fallback when SentenceTransformer is not available
    or fails. It uses NLTK's word_tokenize to tokenize the text and creates a
    frequency-based embedding.

    Args:
        text (str): The text to generate embeddings for
        request_id (str): The request ID for logging

    Returns:
        tuple: (status, embedding) where status is a boolean indicating success
               and embedding is a list of floats
    """
    try:
        debug_log("function started", "get_nltk_embedding", request_id)
        init_time = time.time()

        if not isinstance(text, str):
            return False, None

        # Preprocess text using existing function
        text = preprocess_text(text, request_id)

        # Tokenize the text using NLTK
        tokens = word_tokenize(text.lower())
        debug_log(f"Tokenized text into {len(tokens)} tokens", "get_nltk_embedding", request_id)

        # Create a fixed-size embedding vector (same size as typical sentence embeddings)
        embedding_size = 384
        embedding = [0.0] * embedding_size

        # Use a simple hashing approach to map tokens to positions in the embedding
        import hashlib

        # Count token frequencies
        token_counts = {}
        for token in tokens:
            if token in token_counts:
                token_counts[token] += 1
            else:
                token_counts[token] = 1

        # Fill the embedding vector based on token frequencies
        for token, count in token_counts.items():
            # Hash the token to get a position in the embedding
            hash_obj = hashlib.md5(token.encode())
            hash_int = int.from_bytes(hash_obj.digest()[:4], byteorder='big')
            position = hash_int % embedding_size

            # Use token frequency as the value (normalized)
            embedding[position] += count / len(tokens)

        # Normalize the embedding to unit length (L2 norm)
        import math
        norm = math.sqrt(sum(x*x for x in embedding))
        if norm > 0:
            embedding = [x/norm for x in embedding]

        debug_log(f"NLTK embedding generation time: {time.time() - init_time}", "get_nltk_embedding", request_id)
        return True, embedding

    except Exception as e:
        error_log(400, f"Exception in get_nltk_embedding: {str(e)}", "get_nltk_embedding", request_id)
        return False, None

def get_embedding(text, request_id, retries=0):
    try:
        debug_log("function started", "get_embedding", request_id)
        init_time = time.time()

        if not isinstance(text, str):
            return False, None

        # Preprocessing text before creating embedding 
        text = preprocess_text(text, request_id)

        # Try to use the loaded model first if available
        if MODEL is not None:
            try:
                debug_log("Using local SentenceTransformer model for embedding", "get_embedding", request_id)
                embedding = MODEL.encode([text], convert_to_tensor=False)[0].tolist()
                debug_log(f"Local embedding time taken: {str(time.time() - init_time)}", "get_embedding", request_id)
                return True, embedding
            except Exception as model_error:
                error_log(400, f"Failed to use local model for embedding: {str(model_error)}", "get_embedding", request_id)
                # Continue to NLTK fallback

        # Fallback to NLTK tokenizer if SentenceTransformer model is not available or fails
        try:
            debug_log("Falling back to NLTK tokenizer for embedding", "get_embedding", request_id)
            nltk_status, nltk_embedding = get_nltk_embedding(text, request_id)
            if nltk_status:
                debug_log(f"NLTK embedding time taken: {str(time.time() - init_time)}", "get_embedding", request_id)
                return True, nltk_embedding
            else:
                error_log(400, "NLTK embedding failed, continuing to API fallback", "get_embedding", request_id)
        except Exception as nltk_error:
            error_log(400, f"NLTK embedding failed: {str(nltk_error)}", "get_embedding", request_id)
            # Continue to API fallback

        # Fallback to API if both local model and NLTK fail
        try:
            from src.utils.utils import fetch_ai_configuration
            debug_log("Falling back to embedding API", "get_embedding", request_id)
            # Getting embedding endpoint
            embedding_endpoint = fetch_ai_configuration("embedding_api_endpoint", cast_type="string", default="https://rdc-model-v1.certainti.ai/get_emb")

            # Calling and getting embedding with timeout
            response = requests.post(
                url=embedding_endpoint,
                json={"text": text},
                timeout=30  # Add timeout to prevent hanging requests
            )

            if response.status_code == 200:
                result = response.json()
                embedding = result["embedding"][0]
                debug_log(f"API embedding time taken: {str(time.time() - init_time)}", "get_embedding", request_id)
                return True, embedding
            else:
                error_log(400, f"Embedding API returned status code {response.status_code}", "get_embedding", request_id)
                raise Exception(f"API returned status code {response.status_code}")

        except Exception as api_error:
            error_log(400, f"API embedding failed: {str(api_error)}", "get_embedding", request_id)
            # Continue to retry logic

    except Exception as e:
        error_log(400, f"Exception occurred: {str(e)}", "get_embedding", request_id)

    # Retry logic
    retries = retries + 1

    embedding_retries = fetch_ai_configuration("embedding_retries", cast_type="int", default=3)

    if retries <= embedding_retries:
        # Calculate exponential backoff delay (1s, 2s, 4s, 8s, etc.)
        backoff_delay = min(2 ** (retries - 1), 60)  # Cap at 60 seconds
        debug_log(f"Rate limit hit, retrying embedding in {backoff_delay}s [Retry {retries}/{embedding_retries}]", 
                 "get_embedding", request_id)
        time.sleep(backoff_delay)
        return get_embedding(text, request_id, retries=retries)

    debug_log(f"Failed to get embedding after {embedding_retries} attempts", "get_embedding", request_id)

    # Last resort: generate a simple fallback embedding
    # This is not ideal but better than returning None
    try:
        debug_log("Generating fallback embedding", "get_embedding", request_id)
        # Create a simple hash-based embedding (not for production use)
        import hashlib
        import numpy as np

        # Generate a deterministic but simple embedding from the text hash
        hash_obj = hashlib.md5(text.encode())
        hash_bytes = hash_obj.digest()

        # Convert hash to a list of floats (normalized to range -1 to 1)
        simple_embedding = []
        for byte in hash_bytes:
            simple_embedding.append((byte / 128.0) - 1.0)

        # Pad or truncate to a standard embedding size (e.g., 384 dimensions)
        embedding_size = 384
        if len(simple_embedding) < embedding_size:
            simple_embedding.extend([0.0] * (embedding_size - len(simple_embedding)))
        else:
            simple_embedding = simple_embedding[:embedding_size]

        debug_log("Generated fallback embedding as last resort", "get_embedding", request_id)
        return True, simple_embedding
    except Exception as fallback_error:
        error_log(400, f"Failed to generate fallback embedding: {str(fallback_error)}", "get_embedding", request_id)
        return False, None

# Function that summarizes the large piece of text using a llm call    
def mistral_summarize(project_type, content,request_id,document_description=None):
    try:
        debug_log(f"function started","mistral_summarize",request_id)
        from src.utils.utils import fetch_ai_configuration
        #setting intital time for this function
        init_start = time.time()

        #setting variable with respective default values
        llm_response_status = False
        llm_time_taken = None
        other_time = None
        model = "llama3.2:1bIns"

        if document_description is None:
            document_description = document_descriptions

        #rendering reccursive prompt
        prompt = prompt_recursive_summarize_template.render({"document_descriptions":document_description, "project_type": project_type, "information": content})

        #setting parameters for calling llm
        temperature = fetch_ai_configuration("summarytemperature", cast_type="float", default=0.001)
        max_seq_len = fetch_ai_configuration("max_seq_len", cast_type="int", default=1500)

        data = {
            "temperature": temperature,
            "max_new_tokens": max_seq_len,
            "prompt": prompt
        }

        # debug_log(str(data),"mistral_summarize", request_id)
        generated_text,response,data,llm_response_status,llm_time_taken,other_time,model = request_mistral(data,request_id)

        return [generated_text,model,data,response,llm_response_status,llm_time_taken,other_time,prompt,temperature,max_seq_len]
    except Exception as e:
        error_log(400,f"exception occured: {str(e)}","mistral_summarize", request_id)

        other_time = str(time.time() - init_start)

        return [None,model,data,None,llm_response_status,llm_time_taken,other_time,prompt,temperature,max_seq_len]

# Function to validate the prompt fits in the context length kimit of our llm or not
def check_prompt_context(request_id,service="summary",**params):
    try:
        from src.utils.utils import fetch_ai_configuration
        debug_log("function started","check_prompt_context",request_id)
        prompt = ""
        if service=="summary":
            proj_title = params.get("proj_title")
            proj_type = params.get("proj_type")
            section = params.get("section")
            new_information = params.get("new_information")
            document_description = params.get("document_description")

            if document_description is None:
                document_description = document_descriptions

            old_info = params.get("old_info")
            tier1_description =  params.get("section_description")
            if old_info==None:
                prompt = prompt_generate_summary_section_template.render({"old_data": "false", "tier1_intents":section, "tier1_description":tier1_description, "document_descriptions":document_description, "proj_title" : proj_title, "proj_type" : proj_type, "qna_interactions":new_information, "old_project_description":""})
            else:
                prompt = prompt_generate_summary_section_template.render({"old_data": "true", "tier1_intents":section, "tier1_description":tier1_description, "document_descriptions":document_description, "proj_title" : proj_title, "proj_type" : proj_type, "qna_interactions":new_information, "old_project_description":old_info})
        elif service=="assessment":
            context = params.get("context")
            question = params.get("question")
            description = params.get("description")
            document_description = params.get("document_description")
            if document_description is None:
                document_description = document_descriptions
            prompt = prompt_assessment_qa_template.render({"document_descriptions": document_description, "context" : context, "question" : question, "description": description})
        elif service=="interaction":
            summary = params.get("summary")
            project_type = params.get("project_type")
            missing_questions = params.get("missing_questions")
            prompt = prompt_generate_interactions_template.render({"project_type":project_type,"summary":summary,"missing_questions":missing_questions})

        #find llm context
        llm_context_length = fetch_ai_configuration("llm_context_max_length",cast_type="int",default=2000)

        #check if prompt length in less than llm context length
        prompt_tokens = nltk_word_tokens(prompt,request_id)
        debug_log(f"length of prompt: {prompt_tokens} and length of llm_context_length is: {llm_context_length}","check_prompt_context",request_id)
        if prompt_tokens<llm_context_length:
            return True
        else:
            return False
    except Exception as e:
        error_log(400,f"exception occured: {str(e)}","check_prompt_context",request_id)
        return False

# Function used in mistral_inference for generating project summary usign available new and old information
def generate_project_summary(proj_title,proj_type,section,new_information,request_id,old_info,section_description,document_description=None):
    try:
        from src.utils.utils import fetch_ai_configuration
        debug_log("function started","generate_project_summary",request_id)
        init_start = time.time()

        summary_temperature = fetch_ai_configuration("summarytemperature", cast_type="float", default=0.001)
        max_seq_len = fetch_ai_configuration("max_seq_len", cast_type="int", default=1500)

        prompt = ""

        model = "llama3.2:1bIns"

        generate_data=None
        result=None
        data={"params": None}
        llm_response_status=False
        llm_time_taken=None
        other_time=None

        #if document_description
        if document_description is None:
            document_description = document_descriptions

        #deciding prompt on the basis if old information is available
        if old_info==None:
            prompt = prompt_generate_summary_section_template.render({"old_data": "false", "tier1_intents":section, "tier1_description":section_description, "document_descriptions":document_description, "proj_title" : proj_title, "proj_type" : proj_type, "qna_interactions":new_information, "old_project_description":""})
        else:
            prompt = prompt_generate_summary_section_template.render({"old_data": "true", "tier1_intents":section, "tier1_description":section_description, "document_descriptions":document_description, "proj_title" : proj_title, "proj_type" : proj_type, "qna_interactions":new_information, "old_project_description":old_info})

        #calling 
        if prompt!="":
            data = {
                "temperature": summary_temperature,
                "max_new_tokens": max_seq_len,
                "prompt": prompt
            }
            generate_data,result,data,llm_response_status,llm_time_taken,other_time,model = request_mistral(data, request_id)
            # debug_log(f"mistral llm call logged status: {status}","process_timesheet",request_id)
        return generate_data,model,data,result,llm_response_status,llm_time_taken,other_time
    except Exception as e:
        error_log(400,f"exception occured: {str(e)}","generate_project_summary",request_id)
        other_time = str(time.time() - init_start)
        return generate_data,model,data,result,llm_response_status,llm_time_taken,other_time

# Function used in clustering to generate summary for section based on available new and old information, it handles information if available in large context
def mistral_inference(summary_id, section_id, projectid, projectcode, companyid, proj_title, proj_type, new_informations, section, section_description, request_id, old_data=None):
    try:
        # Add the user's question to the prompt and display it
        debug_log("function started","mistral_inference", request_id)

        #check isinstance old_data and old_data["summary"]
        if isinstance(old_data,dict) and isinstance(old_data["summary"],str) and len(old_data["summary"])>1:
            old_project_summary = old_data["summary"]
            related_to="summary_section"
            related_to_id=old_data["sectionid"]
        else:
            old_project_summary = None
            related_to=None
            related_to_id=None

        new_project_summary = old_project_summary
        model = "llama3.2:1bIns"
        data = {"params": None}
        result = None
        old_info_summarized=False
        context_used = False
        context=""
        context_chunk_ids=[]
        sources = {"primary_vector_chunks": []}
        iteration = 1
        document_types = []
        document_description = ""

        for i,new_information in enumerate(new_informations): 
            chunk_id = new_information["id"]
            document = new_information["document"]
            document_id = new_information["document_id"]
            document_type = new_information["document_type"]
            document_type_lower = document_type.lower()
            if document_type not in document_types:
                if document_type_lower in document_descriptions_dict.keys():
                    document_description += document_type+":"+document_descriptions_dict[document_type_lower]+"\n"
                    document_types.append(document_type)


            content = new_information["data"]+" source: " +document_type
            if document not in sources.keys():
               sources[document] = [document_id]
            else:
                if document_id not in sources[document]:
                    sources[document].append(document_id)
            sources["primary_vector_chunks"].append(chunk_id)
            if (new_project_summary != None) and (old_info_summarized==False):
                summary_document_description = "section_summary: "+document_descriptions_dict["section_summary"]
                old_project_summary = summarize(summary_id,section_id,projectid,projectcode,companyid,proj_type,related_to,related_to_id,new_project_summary+" source: section_summary",request_id,iteration,document_description=summary_document_description)
                old_info_summarized=True
                iteration = iteration + 1


            pot_context = context+"\n"+content+"\n"
            if check_prompt_context(request_id,"summary",**{"proj_title":proj_title,"proj_type":proj_type,"section":section,"new_information":pot_context,"old_info":old_project_summary,"section_description":section_description,"document_description":document_description}):
                context = context + content + "\n"
                context_chunk_ids.append(chunk_id)
            else:
                # debug_log(f"content for project:{proj_title} is {content}","mistral_inference",request_id)
                #pass interactions and interactionsid as relatedto and relatedtoid
                if context!=None and len(context)>=1 and context_used==False:
                    new_project_summary,model,data,result,llm_response_status,llm_time_taken,other_time = generate_project_summary(proj_title,proj_type,section,context,request_id,old_project_summary,section_description,document_description=document_description)    
                    status = log_llm_call("summary",f"{summary_id}, {section_id}",projectid,companyid,projectcode,new_project_summary,len(new_project_summary) if new_project_summary!=None else None,
                                          model,data["prompt"] if isinstance(data,dict) else "",float(data["temperature"]) if isinstance(data,dict) else float(0),
                                          float(data["max_new_tokens"]) if isinstance(data,dict) else float(0),len(data["prompt"]) if isinstance(data,dict) else None,
                                          llm_response_status,llm_time_taken,other_time,request_id)
                    # debug_log(f"llm call saved status: {status}","mistral_inference",request_id)
                    old_info_summarized = False
                    context_used = True
                    related_to=f"summary_section"
                    related_to_id=None

                context_used = False
                context = content
                document_type_lower = document_type.lower()
                if document_type_lower in document_descriptions_dict.keys():
                    document_description = document_type+":"+document_descriptions_dict[document_type_lower]+"\n"
                    document_types = [document_type]
                context_chunk_ids = [chunk_id]

        if len(context)>1 and context_used==False:
            # debug_log(f"context for project:{proj_title} is {context}","mistral_inference",request_id)    
            if not check_prompt_context(request_id,service="summary",**{"proj_title":proj_title,"proj_type":proj_type,"section":section,"new_information":context,"old_info":old_project_summary,"section_description":section_description,"document_description":document_description}):
                if (new_project_summary != None) and (old_info_summarized==False):
                    #pass related_to and related_to_id as relatedto and relatedtoid here
                    related_to=f"summary_section"
                    related_to_id=None
                    summary_document_description = "section_summary: "+document_descriptions_dict["section_summary"]
                    old_project_summary = summarize(summary_id,section_id,projectid,projectcode,companyid,proj_type,related_to,related_to_id,new_project_summary+" source: section_summary",request_id,iteration,document_description=summary_document_description)
                    iteration = iteration + 1
                    old_info_summarized=True
                else:
                    related_to=f"primary_vector_chunks"
                    related_to_id=context_chunk_ids
                    context = summarize(summary_id,section_id,projectid,projectcode,companyid,proj_type,related_to,related_to_id,context,request_id,iteration,document_description=document_description)
                    iteration = iteration + 1
            if context!=None and len(context)>=1:
                new_project_summary,model,data,result,llm_response_status,llm_time_taken,other_time = generate_project_summary(proj_title,proj_type,section,context,request_id,old_project_summary,section_description,document_description=document_description)    
                status = log_llm_call("summary",f"{summary_id}, {section_id}",projectid,companyid,projectcode,new_project_summary,len(new_project_summary) if new_project_summary!=None else None,
                                          model,data["prompt"] if isinstance(data,dict) else "",float(data["temperature"]) if isinstance(data,dict) else float(0),
                                          float(data["max_new_tokens"]) if isinstance(data,dict) else float(0),len(data["prompt"]) if isinstance(data,dict) else None,
                                          llm_response_status,llm_time_taken,other_time,request_id)
                # debug_log(f"llm call saved status: {status}","mistral_inference",request_id)
                old_info_summarized = False
                context_used = True
                related_to="summary"
                related_to_id=None

        return new_project_summary,model,data,result,sources
    except Exception as e:
        error_log(400,f"exception occured: {str(e)}, for project: {str(proj_title)}","mistral_inference", request_id)
        return new_project_summary,model,data,result,sources

# Function to call lllm for assessment question and answering
def assessment_qa(project_id,company_id,project_code,assessment_id,question,description,assessment_qa_id,answer,request_id,document_description=None):
    try:
        from src.utils.utils import fetch_ai_configuration
        debug_log(f"function started","assessment_qa",request_id)
        model = "llama3.2:1bIns"

        temperature = fetch_ai_configuration("temperature", cast_type="float", default=0.6)
        max_seq_len = 200

        if document_description is None:
            document_description = document_descriptions
        prompt = prompt_assessment_qa_template.render({"document_descriptions": document_description, "context" : answer, "question" : question, "description": description})

        data = {
        "temperature": temperature,
        "max_new_tokens": max_seq_len,
        "prompt": prompt
        }

        generated_text,response,data,llm_response_status,llm_time_taken,other_time,model = request_mistral(data,request_id)

        status = log_llm_call("assessment", f"{assessment_id}, {assessment_qa_id}", project_id, company_id, project_code, generated_text, len(generated_text) if isinstance(generated_text,str) else None,model, prompt, temperature, max_seq_len, len(prompt) if isinstance(prompt,str) else None,llm_response_status,llm_time_taken,other_time,request_id)

        # debug_log(f"llm log updated for assessmentid: {assessment_id} with status:{status}","assessment_qa",request_id)

        return True,generated_text
    except Exception as e:
        error_log(400,f"exception occured: {str(e)}","assessment_qa",request_id)
        return False,""

# Function to parse json from a text 
def get_response_json(text, request_id, retry=False):
    try:
        debug_log(f"function started","get_response_json",request_id)
        json_object = {}
        text = str(text)
        pattern = re.compile(r'\s*(\{.*?\})\s*', re.DOTALL)
        match = pattern.search(text)
        if match:
            text = match.group(1)
            json_object = json.loads(str(text))
            return json_object
        else:
            if not retry:
                text = text + "}"
                debug_log(f"improper json detected, attempting again","get_response_json",request_id)
                json_object = get_response_json(text, request_id, retry=True)
            return json_object
    except Exception as e:
        error_log(400,f"exception occured: {str(e)}","get_response_json",request_id)
        return json_object

# Function to parse interactions json from llm response text
def get_interaction_response_json(interaction_text, request_id, retry=False):
    try:
        debug_log(f"function started","get_interaction_response_json",request_id)
        interactions = []
        json_object = get_response_json(interaction_text, request_id)
        interactions = json_object.values()
        # debug_log(f"interactions are {str(interactions)}","get_interaction_response_json",request_id)
        return interactions
    except Exception as e:
        error_log(400,f"exception occured: {str(e)}","get_interaction_response_json",request_id)
        return interactions

# Function to generate interactions using llm call 
def llm_generate_interactions(project_id,company_id,project_code,assessment_id,summary,missing_questions,project_type,request_id):
    try:
        debug_log(f"function started","llm_generate_interactions",request_id)

        #setting variable with default values 
        interactions = []
        llm_prompt_interaction = ""
        llm_response_interaction = ""

        #checking is prompt is out of context
        if not check_prompt_context(request_id,service="interaction",**{"project_type":project_type,"summary":summary,"missing_questions":missing_questions}):
            document_description = "summary: represents summary of the project"
            summary,model,data,response,llm_response_status,llm_time_taken,other_time,prompt,temperature,max_seq_len = mistral_summarize(project_type, summary,request_id,document_description=document_description)
            status = log_llm_call("interaction", assessment_id, project_id, company_id, project_code, summary, len(summary) if isinstance(summary,str) else None, model, prompt, temperature, max_seq_len,
                                  len(prompt) if isinstance(prompt,str) else None, llm_response_status, llm_time_taken, other_time, request_id)

        #rendering interaciton prompt 
        prompt = prompt_generate_interactions_template.render({"project_type":project_type,"summary":summary,"missing_questions":missing_questions})
        temperature = fetch_ai_configuration("interactions_temperature", cast_type="float", default=0.6)
        max_seq_len = fetch_ai_configuration("interactions_max_seq_len", cast_type="int", default=600)

        data = {
            "temperature": temperature,
            "max_new_tokens": max_seq_len,
            "prompt": prompt
        }
        llm_prompt_interaction = data

        #calling llm        
        generated_text,response,data,llm_response_status,llm_time_taken,other_time,model = request_mistral(data,request_id)
        status = log_llm_call("interactions", assessment_id, project_id, company_id, project_code, generated_text, len(generated_text) if isinstance(generated_text,str) else None,model, prompt, 
                              temperature, max_seq_len, len(prompt) if isinstance(prompt,str) else None,llm_response_status,llm_time_taken,other_time,request_id)

        # debug_log(f"interactions llm log saved with status: {status}","llm_generate_interactions",request_id)
        if generated_text == None:
            generated_text=""

        llm_response_interaction = response

        #getting interactions as a list of interactions
        interactions = get_interaction_response_json(generated_text,request_id)

        return interactions,llm_prompt_interaction,llm_response_interaction
    except Exception as e:
        error_log(400,f"exception occured: {str(e)}","llm_generate_interactions",request_id)
        return interactions,llm_prompt_interaction,llm_response_interaction

def llm_refine_summary(project_type, summary_id, summary_section_id, summary, section, section_description, project_id, company_id, project_code, request_id):
    try:
        refine_summary_data = {
            "section": section,
            "project_type": project_type,
            "section_description": section_description,
            "information": summary
        }
        prompt = prompt_refine_summary_template.render(refine_summary_data)
        temperature = fetch_ai_configuration("summarytemperature", cast_type="float", default=0.001)
        max_seq_len = fetch_ai_configuration("max_seq_len", cast_type="int", default=1500)

        data = {
            "temperature": temperature,
            "max_new_tokens": max_seq_len,
            "prompt": prompt
        }

        #calling llm        
        generated_text,response,data,llm_response_status,llm_time_taken,other_time,model = request_mistral(data,request_id)
        status = log_llm_call("refine_summary", f"{summary_id}, {summary_section_id}", project_id, company_id, project_code, generated_text, len(generated_text) if isinstance(generated_text,str) else None,model, prompt, 
                              temperature, max_seq_len, len(prompt) if isinstance(prompt,str) else None,llm_response_status,llm_time_taken,other_time,request_id)

        # debug_log(f"interactions llm log saved with status: {status}","llm_generate_interactions",request_id)
        if generated_text == None:
            generated_text=""

        return generated_text
    except Exception as e:
        error_log(400,f"exception occured: {str(e)}","llm_refine_summary",request_id)
        return ""
