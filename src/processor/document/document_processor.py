# Document processing setup
import os
import io
import uuid
from azure.storage.blob import BlobServiceClient
from src.logging.config_log import error_log,debug_log
import src.db.connect_db as db
from src.llm.llm import request_mistral,get_embedding,log_llm_call,clean_dataframe_for_llm
from src.tagging.tagger import tag_category
from src.chunking.chunking import chunk_text
from src.utils.db.utils import get_json

from datetime import datetime
import os
from dotenv import load_dotenv
import pandas as pd
import time
from src.processor.data.data_processor import dataframe_preprocess
import copy
from jinja2 import Environment, FileSystemLoader
import extract_msg
from src.processor.file_processor import process_docx,process_doc,read_msg_file, extract_text_from_txt, extract_pptx_text_from_memory
from src.processor.pdf_processor import process_pdf
load_dotenv(override=True)


prompts_dir = os.getenv("PROMPTS","./src/prompts")
env = Environment(loader=FileSystemLoader(prompts_dir))
prompt_timesheet_summarization_template = env.get_template("timesheet_summary.txt")

#establish a sql connection 
sql_connect_status, sql_db_engine = db.connect_with_sql()

#get vector db client
vector_db_status, vector_db = db.connect_with_vector_db()

#get vector db collection
primary_collection_vector_db_status, primary_collection_vector_db = db.get_or_create_collection(vector_db,"primary")

# Document batch processing
def process_blob_batch(projectid,companyid,data,request_id):
    """Process a batch of document blobs"""
    try:
        debug_log("function started","process_blob_batch",request_id)

        #exception handling
        if not isinstance(data,pd.DataFrame):
            debug_log("data not a dataframe","process_blob_batch",request_id)
            return False

        #preprocess dataframe
        data_frame = dataframe_preprocess(data,request_id)

        #iterate over df and create a json
        for index,row in data_frame.iterrows():
            file_name = row["documentname"]
            file_id = row["documentid"]
            createdtime = row["createdtime"]
            file_type = row["documenttype"].lower()
            status = process_blob(projectid,companyid,file_name,file_id,file_type,createdtime,request_id)

        return True
    except Exception as e:
        error_log(400,f"exception occured: {str(e)}","process_blob_batch",request_id)
        return False

def process_blob(projectid,companyid,blob_name,blob_id,blob_type,blobcreatedtime,request_id):
    try:
        debug_log("function started","process_blob",request_id)
        from src.utils.utils import fetch_ai_configuration
        # get storage account details from blob
        connection_string=fetch_ai_configuration("azure_storage_connection_string")
        container_name=fetch_ai_configuration("azure_storage_container_name")
        primary_vector_db_metadata = fetch_ai_configuration("primary_vector_collection_metadata")

        # Parse the blob URL to get container name and blob name
        text = ''

        # Initialize BlobServiceClient using connection_string
        blob_service_client = BlobServiceClient.from_connection_string(connection_string)

        # Get the BlobClient for the specified blob
        blob_client = blob_service_client.get_blob_client(container_name, blob_name)

        # Blob name
        debug_log(f"file has blob_name: {str(blob_name)}","process_blob",request_id)

        # Determine the file type based on the extension of the blob name
        _, file_extension = os.path.splitext(blob_name.lower())
        debug_log(f"file has extension: {str(file_extension)}","process_blob",request_id)
        if file_extension == '.pdf':
            # Download the blob data into memory
            blob_data = blob_client.download_blob().readall()

            # Extract text from PDF
            text = process_pdf(blob_data,request_id,projectid=projectid,companyid=companyid,blob_id=blob_id)
            debug_log(f"pdf file returned text of length: {len(str(text))}","process_blob",request_id)
        elif file_extension == '.docx':
            # Download the blob data into memory
            blob_data = blob_client.download_blob().readall()

            # Extract text from DOCX
            text = process_docx(blob_data,request_id,projectid=projectid,companyid=companyid,blob_id=blob_id)
            debug_log(f"docx file returned {str(text)}","process_blob",request_id)
        elif file_extension == '.doc':
            # Download the blob data into memory
            blob_data = blob_client.download_blob().readall()

            # Extract text from DOCX
            text = process_doc(blob_data,request_id,projectid=projectid,companyid=companyid,blob_id=blob_id)
            debug_log(f"doc file returned {str(text)}","process_blob",request_id)
        elif file_extension == '.txt':
            # Download the blob data into memory
            blob_data = blob_client.download_blob().readall().decode("utf-8")
            text = blob_data
            debug_log(f"txt file returned {str(text)}","process_blob",request_id)
        elif file_extension == '.msg':
            # Download the blob data into memory
            blob_data = blob_client.download_blob().readall()

            # Extract text from MSG
            text = read_msg_file(blob_data,request_id)
            debug_log(f"msg file returned {str(text)}","process_blob",request_id)
        elif file_extension == '.pptx':
            # Download the blob data into memory
            blob_data = blob_client.download_blob().readall()

            # Extract text from MSG
            text = extract_pptx_text_from_memory(blob_data,request_id)
            debug_log(f"pptx file returned {str(text)}","process_blob",request_id)

        # getting metadata from primary collection of vector db 
        primary_vector_db_metadata_path = fetch_ai_configuration("primary_vector_collection_metadata")
        primary_vector_db_metadata = get_json(primary_vector_db_metadata_path,request_id)

        if text:
            # chunking extracted text
            chunks = chunk_text(text,request_id)

            # handling scenario if len(chunks) is less than 1
            if len(chunks)<1:
                debug_log(f"length of chunks is less than 1","process_blob",request_id)
                return True

            # iterating over each chunk and storing in the sql and vector collection
            for i,text in enumerate(chunks):
                documents = []
                ids = []
                metadatas = []
                embeddings = []

                # get embeddings
                embedding_status,embedding = get_embedding(text,request_id)

                if embedding is None:
                    debug_log(f"skipping embedding because it is NONE","process_blob",request_id)
                    continue

                # find summary tag
                tags = tag_category(embedding,"primary",request_id,companyid)
                summary_tags = tags["summary_tags"]
                assessment_tags = tags["assessment_tags"]

                #Get the current datetime
                now = datetime.now()

                # Define the format you want for the datetime string
                datetime_format = '%Y-%m-%d %H:%M:%S'

                # Format the current datetime as a string
                current_datetime_string = now.strftime(datetime_format)

                #creating id
                id = str(uuid.uuid1()) 

                #create metadata
                metadata = copy.deepcopy(primary_vector_db_metadata)
                metadata.update({"id":id,"projectId" : projectid,"companyId" : companyid,"document" : "blob","document_type": ",".join(blob_type) if isinstance(blob_type,list) else str(blob_type), "document_id" : ",".join(blob_id) if isinstance(blob_id,list) else str(blob_id),"index" : i,"data" : text,
                                 "createdat" : current_datetime_string,"updatedat" : current_datetime_string,"summary_tags" : ",".join(summary_tags) if isinstance(summary_tags,list) else summary_tags,"assessment_tags" : ",".join(assessment_tags) if isinstance(assessment_tags,list) else assessment_tags,
                                 "document_uploaded_date" : ",".join(blobcreatedtime) if isinstance(blobcreatedtime,list) else str(blobcreatedtime),"character_length" : len(text),"embedding_id": id})

                # add to documents, metadatas, ids
                documents.append(text)
                ids.append(id)
                metadatas.append(metadata)
                embeddings.append(embedding)

                #replace with chroma db insert embedding and metadata in sql
                status = db.add_vector_db(ids,embeddings,metadatas,documents,"primary",request_id)
                # primary_collection_vector_db.add(ids=ids,embeddings=embeddings,documents=documents,metadatas=metadatas)
                debug_log(f"added to vector db with status: {status}","process_blob",request_id)
            return True
        return False
    except Exception as e:
        error_log(400,f"exception occured: {str(e)}","process_blob",request_id)
        return False        



#timesheet handler
def process_timesheet(projectid,companyid,data,request_id):
    try:
        from src.utils.utils import fetch_ai_configuration
        debug_log("function started","process_timesheet",request_id)

        #creating empty json
        timesheet_json = {}

        if not isinstance(data,pd.DataFrame):
            debug_log("data not a dataframe","process_timesheet",request_id)
            return False

        #preprocess dataframe
        data_frame = dataframe_preprocess(data,request_id)
        copy_data_frame = copy.deepcopy(data_frame)

        # Convert 'createdat' column to datetime
        copy_data_frame['createdtime'] = pd.to_datetime(copy_data_frame['createdtime'])

        # Group by 'timesheetid' and get the max 'createdat' date for each 'timesheetid'
        result = copy_data_frame.groupby('timesheetid')['createdtime'].max().reset_index()

        # Convert 'createdat' column to strings
        result['createdtime'] = result['createdtime'].astype(str)

        # Extract 'timesheetid' and 'createdat' into separate lists
        timesheet_ids = result['timesheetid'].tolist()
        created_at_dates = result['createdtime'].tolist()

        timesheetid = timesheet_ids
        createdtime = created_at_dates

        #deleting copied dataframe
        del copy_data_frame

        #create a pivot table
        pivot_table = pd.pivot_table(data_frame, values="taskeffort", index="taskdescription", aggfunc='sum')
        timesheet_json = pivot_table.to_json()

        #chunk the json here (:AVOIDING AS OF NOW BASED ON ASSUMPTION KI JSON IS ALREADY UNDER CONTEXT LENGHTH)

        prompt_timesheet_summarization = prompt_timesheet_summarization_template.render({"timesheet_json": timesheet_json})

        #fetch projectCode from projects table
        projectcode = None
        querry = """select projectCode from certaintimaster.projects where projectId='{}' and companyId='{}'""".format(projectid,companyid)
        inti = time.time()
        project_code_status, project_code_df = db.fetch_df(querry,sql_db_engine)
        debug_log(f"sql fetch time taken: {str(time.time()-inti)}","process_timesheet",request_id)

        if project_code_status and isinstance(project_code_df,pd.DataFrame) and (not project_code_df.empty):
            projectcode = project_code_df["projectCode"].values[0]

        temperature = fetch_ai_configuration("temperature")
        max_new_tokens = fetch_ai_configuration("max_seq_len", "int")

        data = {
            "temperature": temperature,
            "max_new_tokens": max_new_tokens,
            "prompt": prompt_timesheet_summarization
        }
        text,result,data,llm_response_status,llm_time_taken,other_time,model = request_mistral(data,request_id)
        status = log_llm_call("timesheet_processing",timesheetid,projectid,companyid,projectcode,text,len(text) if text!=None else None,model,prompt_timesheet_summarization,temperature,max_new_tokens,len(prompt_timesheet_summarization) if prompt_timesheet_summarization!=None else None,llm_response_status,llm_time_taken,other_time,request_id)
        # debug_log(f"llm call saved status: {status}","process_timesheet",request_id)

        #chunk text
        chunks = chunk_text(text,request_id)

        primary_vector_db_metadata_path = fetch_ai_configuration("primary_vector_collection_metadata")
        primary_vector_db_metadata = get_json(primary_vector_db_metadata_path,request_id)

        for i,text in enumerate(chunks):
            documents = []
            ids = []
            metadatas = []
            embeddings = []

            #get embeddings
            embedding_status,embedding = get_embedding(text,request_id)

            if embedding is None:
                debug_log(f"skipping embedding because it is NONE","process_timesheet",request_id)
                continue

            #find summary tag
            tags = tag_category(embedding,"primary",request_id,companyid)
            summary_tags = tags["summary_tags"]
            assessment_tags = tags["assessment_tags"]

            ## Get the current datetime
            now = datetime.now()

            # Define the format you want for the datetime string
            datetime_format = '%Y-%m-%d %H:%M:%S'

            # Format the current datetime as a string
            current_datetime_string = now.strftime(datetime_format)

            # creating id
            id = str(uuid.uuid1())

            #create metadata
            metadata = metadata = copy.deepcopy(primary_vector_db_metadata)
            metadata.update({"id":id, "projectId" : projectid,"companyId" : companyid,"document" : "timesheet","document_type":"timesheet","document_id" : ",".join(timesheetid) if isinstance(timesheetid,list) else timesheetid,"index" : i,"data" : text,
                             "createdat" : current_datetime_string,"updatedat" : current_datetime_string,"summary_tags" : ",".join(summary_tags) if isinstance(summary_tags,list) else str(summary_tags),"assessment_tags" : ",".join(assessment_tags) if isinstance(assessment_tags,list) else str(assessment_tags),
                             "document_uploaded_date" : ",".join(createdtime) if isinstance(createdtime,list) else str(createdtime),"character_length" : len(text), "embedding_id": id})

            # add to documents, metadatas, ids
            documents.append(text)
            ids.append(id)
            metadatas.append(metadata)
            embeddings.append(embedding)

            #replace with chroma db insert embedding and metadata in sql
            status = db.add_vector_db(ids,embeddings,metadatas,documents,"primary",request_id)
            # primary_collection_vector_db.add(ids=ids,embeddings=embeddings,documents=documents,metadatas=metadatas)
            # debug_log(f"added to vector db with status: {status}","process_timesheet",request_id)

        return True
    except Exception as e:
        error_log(400,f"exception occured: {str(e)}","process_timesheet",request_id)
        return False

#interactions handler
def process_interactions(projectid,companyid,data,request_id):
    try:
        from src.utils.utils import fetch_ai_configuration
        debug_log("function started","process_interactions",request_id)

        #creating empty json
        interactions_json = {}

        if not isinstance(data,pd.DataFrame):
            debug_log("data not a dataframe","process_interactions",request_id)
            return False
        data_frame = dataframe_preprocess(data,request_id)

        #iterate over df and create a json
        for index,row in data_frame.iterrows():
            if row["answer"] is None or (isinstance(row["answer"],str) and len(row["answer"])<1):
                continue
            question = row["question"]
            answer = row["answer"]
            interaction_id = row["interactionsid"]
            createdtime = row["createdtime"]
            interactions_json[interaction_id] = (question, answer)

            text = f"Q){question}?\nAns){answer}"

            #chunking text
            chunks = chunk_text(text,request_id)

            #loading primary metadata from specified primary_vector_collection
            primary_vector_db_metadata_path = fetch_ai_configuration("primary_vector_collection_metadata")
            primary_vector_db_metadata = get_json(primary_vector_db_metadata_path,request_id)

            #iterating over text chunks and saving it to vector database
            for i,text in enumerate(chunks):
                documents = []
                ids = []
                metadatas = []
                embeddings = []

                #get embeddings
                embedding_status,embedding = get_embedding(text,request_id)

                if embedding is None:
                    debug_log(f"skipping embedding because it is NONE","process_interactions",request_id)
                    continue

                #find summary tag
                tags = tag_category(embedding,"primary",request_id,companyid)
                summary_tags = tags["summary_tags"]
                assessment_tags = tags["assessment_tags"]

                ## Get the current datetime
                now = datetime.now()

                # Define the format you want for the datetime string
                datetime_format = '%Y-%m-%d %H:%M:%S'

                # Format the current datetime as a string
                current_datetime_string = now.strftime(datetime_format)

                # creating id
                id = str(uuid.uuid1())

                #create metadata
                metadata = copy.deepcopy(primary_vector_db_metadata)
                metadata.update({"id":id, "projectId" : projectid,"companyId" : companyid,"document" : "interaction","document_type":"interactions","document_id" : ",".join(interaction_id) if isinstance(interaction_id,list) else interaction_id,"index" : i,"data" : text,
                                 "createdat" : current_datetime_string,"updatedat" : current_datetime_string,"summary_tags" : ",".join(summary_tags) if isinstance(summary_tags,list) else str(summary_tags),"assessment_tags" : ",".join(assessment_tags) if isinstance(assessment_tags,list) else str(assessment_tags),
                                 "document_uploaded_date" : ",".join(createdtime) if isinstance(createdtime,list) else str(createdtime),"character_length" : len(text), "embedding_id": id})

                # add to documents, metadatas, ids
                documents.append(text)
                ids.append(id)
                metadatas.append(metadata)
                embeddings.append(embedding)

                #replace with chroma db insert embedding and metadata in sql
                status = db.add_vector_db(ids,embeddings,metadatas,documents,"primary",request_id)
                # primary_collection_vector_db.add(ids=ids,embeddings=embeddings,documents=documents,metadatas=metadatas)
                debug_log(f"added to vector db with status: {status}","process_interactions",request_id)

        return True
    except Exception as e:
        error_log(400,f"exception occured: {str(e)}","process_interactions",request_id)
        return False

#survey handler    
def process_survey(projectid,companyid,data,request_id):
    try:
        from src.utils.utils import fetch_ai_configuration
        debug_log("function started","process_survey",request_id)

        #creating empty json
        suveys_json = {}

        if not isinstance(data,pd.DataFrame):
            debug_log("data not a dataframe","process_survey",request_id)
            return False
        data_frame = dataframe_preprocess(data,request_id)

        primary_vector_db_metadata_path = fetch_ai_configuration("primary_vector_collection_metadata")
        primary_vector_db_metadata = get_json(primary_vector_db_metadata_path,request_id)
        #iterate over df and create a json
        for index,row in data_frame.iterrows():
            if row["answer"] is None or len(row["answer"])<1:
                continue
            question = row["question"]
            answer = row["answer"]
            survey_id = row["id"]
            createdtime = row["modifiedtime"]
            suveys_json[survey_id] = (question, answer)

            text = f"Q){question}?\nAns){answer}"

            #getting chunks of text
            chunks = chunk_text(text,request_id)

            for i,text in enumerate(chunks):
                documents = []
                ids = []
                metadatas = []
                embeddings = []

                #get embeddings
                embedding_status,embedding = get_embedding(text,request_id)

                if embedding is None:
                    debug_log(f"skipping embedding because it is NONE","process_survey",request_id)
                    continue

                #find summary tag
                tags = tag_category(embedding,"primary",request_id,companyid)
                summary_tags = tags["summary_tags"]
                assessment_tags = tags["assessment_tags"]

                ## Get the current datetime
                now = datetime.now()

                # Define the format you want for the datetime string
                datetime_format = '%Y-%m-%d %H:%M:%S'

                # Format the current datetime as a string
                current_datetime_string = now.strftime(datetime_format)

                # creating id
                id = str(uuid.uuid1())

                #create metadata
                metadata = copy.deepcopy(primary_vector_db_metadata)
                metadata.update({"id":id, "projectId" : projectid, "companyId" : companyid, "document" : "survey", "document_type":"survey", "document_id" : ",".join(survey_id) if isinstance(survey_id,list) else survey_id, "index" : i, "data" : text,
                                 "createdat" : current_datetime_string, "updatedat" : current_datetime_string, "summary_tags" : ",".join(summary_tags) if isinstance(summary_tags,list) else str(summary_tags), "assessment_tags" : ",".join(assessment_tags) if isinstance(assessment_tags,list) else str(assessment_tags),
                                 "document_uploaded_date" : ",".join(createdtime) if isinstance(createdtime,list) else str(createdtime), "character_length" : len(text), "embedding_id": id})

                # add to documents, metadatas, ids
                documents.append(text)
                ids.append(id)
                metadatas.append(metadata)
                embeddings.append(embedding)

                #replace with chroma db insert embedding and metadata in sql
                status = db.add_vector_db(ids,embeddings,metadatas,documents,"primary",request_id)
                # primary_collection_vector_db.add(ids=ids,embeddings=embeddings,documents=documents,metadatas=metadatas)
                debug_log(f"added to vector db with status: {status}","process_survey",request_id)

        return True
    except Exception as e:
        error_log(400,f"exception occured: {str(e)}","process_survey",request_id)
        return False

#msg file handler
def read_msg_file(file_bytes,request_id):
    try:
        debug_log("function started","read_msg_file",request_id)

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
        error_log(400, f"exception occured: {str(e)}","read_msg_file",request_id)
        return ""
