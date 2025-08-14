from src.logging.config_log import error_log,debug_log
import datetime
import chromadb
from chromadb.config import Settings
import json
from datetime import datetime
import time


# Global variables for singleton pattern
_vector_db_client = None
_vector_db_client_status = False

# Function to get chroma db client with fallback to local mode
def get_vector_db_client():
    """
    Get a ChromaDB client with retry logic and fallback to local mode.

    This function implements a singleton pattern to ensure only one client
    instance is created and shared across the application.

    Returns:
        tuple: (status, client) where status is a boolean indicating success
               and client is the ChromaDB client instance
    """
    global _vector_db_client, _vector_db_client_status

    # If client is already initialized and valid, return it
    if _vector_db_client_status and _vector_db_client is not None:
        return _vector_db_client_status, _vector_db_client

    from src.utils.utils import fetch_ai_configuration
    debug_log("function started","get_vector_db_client")
    vector_db_host = fetch_ai_configuration("CHROMA_HOST", cast_type="string", default="localhost")  # Default to 'localhost' if not set

    # HTTP client connection with retry logic
    max_retries = 5
    base_delay = 1  # Start with 1 second delay
    max_delay = 30  # Maximum delay between retries in seconds

    for attempt in range(1, max_retries + 1):
        try:
            debug_log(f"Attempting to connect to ChromaDB at {vector_db_host}:8000 (Attempt {attempt}/{max_retries})","get_vector_db_client")
            client = chromadb.HttpClient(
                host=vector_db_host, 
                port=8000, 
                settings=Settings(allow_reset=True, anonymized_telemetry=False)
            )
            # Test the connection by making a simple request
            try:
                client.heartbeat()
                debug_log("Successfully connected to ChromaDB HTTP server","get_vector_db_client")
                # Store in global variables
                _vector_db_client = client
                _vector_db_client_status = True
                return True, _vector_db_client
            except Exception as conn_test_error:
                error_log(400, f"Connection test failed: {str(conn_test_error)}","get_vector_db_client")
                raise conn_test_error

        except Exception as e:
            # Calculate delay with exponential backoff
            delay = min(base_delay * (2 ** (attempt - 1)), max_delay)

            # Check if this is the last attempt
            if attempt == max_retries:
                error_log(400, f"Failed to connect to ChromaDB HTTP server after {max_retries} attempts: {str(e)}. Falling back to local mode.","get_vector_db_client")
                break

            # Log the retry attempt
            error_log(400, f"Failed to connect to ChromaDB HTTP server (Attempt {attempt}/{max_retries}): {str(e)}. Retrying in {delay}s.","get_vector_db_client")
            time.sleep(delay)

    # Fallback to local in-memory client
    try:
        debug_log("Attempting to create local in-memory ChromaDB client","get_vector_db_client")
        client = chromadb.Client(Settings(allow_reset=True, anonymized_telemetry=False))
        debug_log("Successfully created local in-memory ChromaDB client","get_vector_db_client")
        # Store in global variables
        _vector_db_client = client
        _vector_db_client_status = True
        return True, _vector_db_client
    except Exception as e2:
        error_log(400, f"Failed to create local ChromaDB client: {str(e2)}","get_vector_db_client")
        _vector_db_client = None
        _vector_db_client_status = False
        return False, None

# Function to get or initialize the vector_db_client (kept for backward compatibility)
def get_or_initialize_vector_db_client():
    """
    Get or initialize the vector database client.

    This function is kept for backward compatibility and now simply calls
    get_vector_db_client() which implements the singleton pattern.

    Returns:
        tuple: (status, client) where status is a boolean indicating success
               and client is the ChromaDB client instance
    """
    return get_vector_db_client()

#create collection in vector db
def get_or_create_collection(collectionName):
    try:
        debug_log("function started","get_or_create_collection")
        debug_log(f"connecting to {collectionName}","get_or_create_collection")

        # Get the vector db client using the singleton pattern
        client_status, client = get_vector_db_client()
        if not client_status or client is None:
            error_log(400, "Vector database client is not available", "get_or_create_collection")
            return None

        collection = client.get_or_create_collection(name=collectionName, metadata={"hnsw:space": "cosine"})
        debug_log("returning vector db connection object","get_or_create_collection")
        return collection
    except Exception as e:
        error_log(400,f"exception occured in get_or_create_collection method as {(e)}","get_or_create_collection")
        return None

def insert(collection, id, emb, metadata, request_id):
    try:
        debug_log("function started","add_chunk_row_chromadb",request_id)
        ct = datetime.datetime.now()
        metadata["createdat"] = str(ct)
        metadata["updatedat"] = str(ct)
        collection.add(
          embeddings=emb,
          metadatas=[metadata],
          ids=[id]
        )
        debug_log("inserted record","insert",request_id)
    except Exception as e:
        error_log(400,f"Exception in storing chunk embedding in chroma DB: {str(e)}","insert",request_id)

def add_para_row_chromadb(collection, doc_name, emb, para, para_no, id):
    try:
        debug_log("before storing chunk embedding","add_para_row_chromadb")
        ct = datetime.datetime.now()
        collection.add(
          embeddings=emb,
          metadatas=[{"category" : "paragraph", "doc_name" : doc_name, "text": para, "para_no": para_no, "createdAt": str(ct), "updatedAt": str(ct)}],
          ids=[id]
        )
        debug_log("after storing chunk embedding","add_para_row_chromadb")
    except Exception as e:
        error_log(400,f"Exception in storing chunk embedding in chroma DB: {str(e)}","add_para_row_chromadb")

def query_chromadb(query_embed, category, doc_name, dist, request_id, collection=None):
    try:
        if collection==None:
            collection = get_or_create_collection()
        inti = time.time()
        results = collection.query(
            query_embeddings=query_embed,
            where={"$and": [{"doc_name": {"$eq": doc_name}}, {"category": {"$eq": category}}]},
        )
        debug_log(f"chroma query time taken: {str(time.time() - inti)}","query_chromadb",request_id)
        filtered_results = []
        # i = 0
        # debug_log("","query_chromadb", request_id)
        debug_log(f"len(results['distances']): {len(results['distances'])}","query_chromadb", request_id)
        # debug_log("","query_chromadb", request_id)
        # debug_log(f"results['distances']: {results['distances']}","query_chromadb", request_id)
        # debug_log("","query_chromadb", request_id)
        for j in range(len(results["distances"])):
            debug_log(f"len(results['distances'][j]): {str(len(results['distances'][j]))}","query_chromadb", request_id)
            for i,result in enumerate(results["distances"][j]):
                if result <= dist:
                    filtered_results.append(results["metadatas"][j][i])
                    # i = i+1
        debug_log(f"Filtered results are: {str(filtered_results)}","query_chromadb", request_id)
        return filtered_results
    except Exception as e:
        error_log(400,f"exception occured: {str(e)}","query_chromadb", request_id)

def get_primary_vector_db_metadata(request_id):
    try:
        debug_log("function started","get_primary_vector_db_metadata",request_id)
        file_path = "./src/templates/primary_metadata.json"
        with open(file_path, 'r') as file:
            data = json.load(file)
            return data
    except Exception as e:
        error_log(400,f"exception occured: {str(e)}","get_primary_vector_db_metadata",request_id)

def get_json(file_path,request_id):
    try:
        debug_log("function started","get_json",request_id)
        with open(file_path, 'r') as file:
            data = json.load(file)
            return data
    except Exception as e:
        error_log(400,f"exception occured: {str(e)}","get_json",request_id)

def get_current_datetime_string(request_id):
    try:
        # Get the current date and time
        now = datetime.now()

        # Format the date and time as a string
        datetime_string = now.strftime("%Y-%m-%d %H:%M:%S")

        return datetime_string
    except Exception as e:
        error_log(400,f"exception occured: {str(e)}","get_current_datetime_string",request_id)

def get_summary_from_html(summary,request_id):
    try:
        debug_log("generating summary from html","get_summary_from_html",request_id)
        plain_summary = summary
        if plain_summary is not None:
            plain_summary = plain_summary.replace("<h3>","")
            plain_summary = plain_summary.replace("</h3>","")
            plain_summary = plain_summary.replace("<h2>","")
            plain_summary = plain_summary.replace("</h2>","")
            plain_summary = plain_summary.replace("<p>","")
            plain_summary = plain_summary.replace("</p>","")
        return plain_summary
    except Exception as e:
        error_log(400,f"exception occured: {str(e)}","get_summary_from_html",request_id)
        return plain_summary
