# Database configuration and connection setup
import os
from dotenv import load_dotenv
import urllib.parse
import pandas as pd
from sqlalchemy import create_engine, text
from src.logging.config_log import success_log, debug_log, error_log
import redis
import chromadb
from chromadb.config import Settings
import json
import time
import pandas as pd

load_dotenv(override = True)

# sql database variables
sql_username = os.getenv('sql_username')
sql_password = os.getenv('sql_password')
sql_ip = os.getenv('sql_ip')
sql_port = os.getenv('sql_port')
sql_database = os.getenv('sql_database')




# Function to get sql db connection object
def connect_with_sql():
    """Establishes connection to SQL database"""
    try:
        connect_query = "mysql+pymysql://" + sql_username + ":" + urllib.parse.quote(
            sql_password) + "@" + sql_ip + ":" + sql_port + "/" + sql_database
        engine = create_engine(connect_query, pool_recycle=1000, pool_pre_ping=True)
        return (True, engine)
    except Exception as e:
        error_log(400, f"exception occured: {str(e)}", "connect_with_sql")
        return (False, "Failed to connect")

    # Function to run a query on a sql db using sql db object


def run_query(query, engine):
    """Executes SQL query"""
    try:
        with engine.begin() as conn:
            conn.execute(text(query))
        return (True, "Sql Updated")
    except Exception as e:
        error_log(400, f"exception occured: {str(e)}", "run_query")
        return (False, "not able to run sql query.")


# Function to fetch information from the sql database returns a dataframe
def fetch_df(query, engine):
    try:
        data = pd.read_sql(query, engine)
        return (True, data)
    except Exception as e:
        error_log(400, f"exception occured: {str(e)}", "fetch_df")
        return (False, "No info fetched")


# Function to get reddis db engine object
def get_redis_engine():
    try:
        from src.utils.utils import fetch_ai_configuration
        # redis database variables
        redis_password = fetch_ai_configuration("redis_password", cast_type="string")
        redis_host = fetch_ai_configuration("redis_host", cast_type="string")
        redis_port = fetch_ai_configuration("redis_port", cast_type="int")
        debug_log("function started", "get_reddis_engine")
        pool = redis.ConnectionPool(host=redis_host, port=redis_port, password=redis_password, decode_responses=True,
                                    health_check_interval=10, socket_timeout=5, socket_keepalive=True,
                                    retry_on_timeout=True)
        redis_engine = redis.Redis(connection_pool=pool)
        return (True, redis_engine)
    except Exception as e:
        error_log(400, f"exception occured: {str(e)}", "get_reddis_engine")
        return (False, "Failed to connect")

    # Function to get chroma db client


def connect_with_vector_db():
    """Establishes connection to vector database with retry logic and fallback"""
    try:
        from src.utils.db.utils import get_vector_db_client
        debug_log("function started", "connect_with_vector_db")

        # Use the robust get_vector_db_client function that includes retry logic and fallback
        vector_db_client_status, vector_db_client = get_vector_db_client()

        if vector_db_client_status:
            debug_log("connected with vector db", "connect_with_vector_db")
        else:
            error_log(400, "Failed to connect to vector database after retries and fallback", "connect_with_vector_db")

        return vector_db_client_status, vector_db_client
    except Exception as e:
        error_log(400, f"exception occured: {str(e)}", "connect_with_vector_db")
        return False, None


# Function to get chroma collection object using chroma db client
def get_or_create_collection(vector_db_client, collectionName):
    try:
        debug_log("function started", "get_or_create_collection")
        vector_db_collection = vector_db_client.get_or_create_collection(name=collectionName,
                                                                         metadata={"hnsw:space": "cosine"})
        return True, vector_db_collection
    except Exception as e:
        error_log(400, f"exception occured: {str(e)}", "get_or_create_collection")
        return False, None


# Returns metadata for primary vector db [Not In Use. TO BE DELETED]
def get_primary_vector_db_metadata(request_id):
    try:
        debug_log("function started", "get_primary_vector_db_metadata", request_id)
        file_path = "./src/templates/primary_metadata.json"
        with open(file_path, 'r') as file:
            data = json.load(file)
            return data
    except Exception as e:
        error_log(400, f"exception occured: {str(e)}", "get_primary_vector_db_metadata", request_id)


# SQL db engine
sql_engine_status, sql_engine = connect_with_sql()
debug_log(f"sql_engine_status: {sql_engine_status}", "conect_db")

# Chroma DB CLient
vector_db_client_status, vector_db_client = connect_with_vector_db()

# Chroma Collection [Contains Embeddings of intents and Project Information]
ai_knowledge_base_status, ai_knowledge_base = get_or_create_collection(vector_db_client, "ai_knowledge_base")


# Function that queries on bases of embeddings if provided and else returns data on the bases of query
def query_vector_db(request_id, query, query_embedding=None):
    """Queries vector database with optional embedding"""
    try:
        debug_log("function started", "query_vector_db", request_id)
        query_response = {"ids": [], "embeddings": [], "metadatas": [], "documents": [], "distances": []}

        # get embedding ids based on collection and query from sql
        embedding_status, embeddings_data = fetch_df(query, sql_engine)

        embedding_ids = embeddings_data['embedding_id'].dropna().unique().tolist()

        # handling scenario where no embedding_ids found
        if not embedding_ids:
            debug_log(f"no embeddings for query: {query}", "query_vector_db", request_id)
            return query_response

        # create empty variables
        vector_knowledge_base_records_ids = []
        vector_knowledge_base_records_distances = []
        vector_knowledge_base_records_embeddings = []
        vector_knowledge_base_records_documents = []

        if query_embedding:
            # query the vector db based on the ids and query embedding in dicresing order
            vector_knowledge_base_records = ai_knowledge_base.query(
                query_embeddings=query_embedding,
                where={"id": {"$in": embedding_ids}},
                include=["documents", "distances", "embeddings"]
            )

            vector_knowledge_base_records_ids = vector_knowledge_base_records["ids"][0]
            vector_knowledge_base_records_distances = vector_knowledge_base_records["distances"][0]
            vector_knowledge_base_records_embeddings = vector_knowledge_base_records["embeddings"][0]
            vector_knowledge_base_records_documents = vector_knowledge_base_records["documents"][0]
        else:
            # no call to chromadb instead copy paste the embedding ids itself
            vector_knowledge_base_records = ai_knowledge_base.get(
                ids=embedding_ids,
                include=["documents", "embeddings"]
            )

            vector_knowledge_base_records_ids = vector_knowledge_base_records["ids"]
            vector_knowledge_base_records_distances = []
            vector_knowledge_base_records_embeddings = vector_knowledge_base_records["embeddings"]
            vector_knowledge_base_records_documents = vector_knowledge_base_records["documents"]

        # iterate over returned embedding_ids from chromadb
        for i in range(len(vector_knowledge_base_records_ids)):
            # prepare the result in same way as we have in chroma query
            query_response["ids"].append(vector_knowledge_base_records_ids[i])
            query_response["embeddings"].append(vector_knowledge_base_records_embeddings[i])
            query_response["documents"].append(vector_knowledge_base_records_documents[i])

            metadatas = \
            embeddings_data[embeddings_data['embedding_id'] == vector_knowledge_base_records_ids[i]].to_dict('records')[
                0]
            query_response["metadatas"].append(metadatas)

            if i < len(vector_knowledge_base_records_distances):
                query_response["distances"].append(vector_knowledge_base_records_distances[i])

        debug_log(f"returning final response in query_vector_db", "query_vector_db", request_id)

        return query_response
    except Exception as e:
        error_log(400, f"exception occured: {str(e)}", "query_vector_db", request_id)
        return query_response


# Function that adds the embeddings to vector db and metadata to sql database
def add_vector_db(ids, embeddings, metadatas, documents, collection, request_id):
    try:
        debug_log("function started", "add_vector_db", request_id)

        if not (len(ids) == len(embeddings) == len(metadatas)):
            debug_log(f"invalid insertion to vector database", "add_vector_db", request_id)
            return False

        # inserting into vector db
        for i in range(len(ids)):
            metadatas[i]["id"] = ids[i]

        ai_knowledge_base.add(ids=ids, embeddings=embeddings, documents=documents, metadatas=metadatas)
        debug_log("added to vector db", "add_vector_db", request_id)

        # inserting metadatas into sql db
        df = pd.DataFrame(metadatas)
        inti = time.time()
        df.to_sql("master_ai_knowledge_base", sql_engine, if_exists="append", index=False)
        debug_log(f"sql insert time taken: {str(time.time() - inti)}", "add_vector_db", request_id)

        return True
    except Exception as e:
        error_log(400, f"exception occured: {str(e)}", "add_vector_db", request_id)
        return False
