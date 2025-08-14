import os
from flask import Flask, request
from src.main import ingest_project_information, ingest_company_information
from src.clustering.clustering import clustering
from src.assessment.assessment import assess_project
from flask_cors import CORS
from waitress import serve
from src.logging.config_log import success_log,debug_log,error_log
from src.tagging.tagger import intialize_tags_in_vector_db
import time 
import threading
import uuid
app = Flask(__name__,static_url_path='/static')
CORS(app)

@app.route('/ai/v1/generate_project_summary', methods=["POST"])
def generate_project_summary():
    try:
        request_id = str(uuid.uuid1())
        debug_log(f"request started with id: {request_id}","generate_project_summary",request_id)
        data = request.get_json()
        debug_log(f"data in /generate_project_summary: {str(data)}","generate_project_summary", request_id)
        projectId = data.get("projectId")
        companyId = data.get("companyId")
        if projectId is None and companyId is None:
            return {"status": f"Need companyId atleast."}
        elif projectId is None:
            debug_log(f"starting rag ingestion thread for company:{companyId}","generate_project_summary", request_id)
            processing_thread = threading.Thread(target=ingest_company_information,args=(companyId,request_id))
            processing_thread.start()
        else:
            debug_log(f"starting rag ingestion thread for project:{projectId} and company:{companyId}","generate_project_summary", request_id)
            processing_thread = threading.Thread(target=ingest_project_information,args=(projectId,companyId,request_id))
            processing_thread.start()
        return {"status": f"thread started with id: {str(request_id)}"}
    except Exception as e:
        error_log(400,f"exception occured in generate_project_summary: {str(e)}","generate_project_summary", request_id)

@app.route('/ai/v1/rag_ingest', methods=["POST"])
def rag_ingest():
    try:
        request_id = str(uuid.uuid1())
        debug_log(f"request started with id: {request_id}","rag_ingest",request_id)
        data = request.get_json()
        debug_log(f"data in /rag_ingest: {str(data)}","rag_ingest", request_id)
        projectId = data.get("projectId")
        companyId = data.get("companyId")
        if projectId is None or companyId is None:
            return {"status": f"Need a projectId and companyId atleast."}
        debug_log(f"starting rag ingestion thread for project:{projectId} and company:{companyId}","rag_ingest", request_id)
        processing_thread = threading.Thread(target=ingest_project_information,args=(projectId,companyId,request_id))
        processing_thread.start()
        return {"status": f"thread started with id: {str(request_id)}"}
    except Exception as e:
        error_log(400,f"exception occured in rag_ingest: {str(e)}","rag_ingest", request_id)

@app.route('/ai/v1/summarize', methods=["POST"])
def summarize():
    try:
        request_id = str(uuid.uuid1())
        debug_log(f"request started with id: {request_id}","summarize",request_id)
        data = request.get_json()
        debug_log(f"data in /summarize: {str(data)}","summarize", request_id)
        projectId = data.get("projectId")
        companyId = data.get("companyId")
        if projectId is None or companyId is None:
            debug_log(f"Need projectId or a companyId","summarize",request_id)
            return {"status": f"Need projectId or a companyId"}
        debug_log(f"starting clustering thread for project:{projectId} and company:{companyId}","summarize", request_id)
        processing_thread = threading.Thread(target=clustering,args=(projectId,companyId,request_id))
        processing_thread.start()
        return {"status": f"process started with id: {str(request_id)}"}
    except Exception as e:
        error_log(400,f"exception occured in summarize: {str(e)}","summarize")

@app.route('/ai/v1/intialize_vector_db', methods=["POST"])
def intialize_vector_db():
    try:
        request_id = str(uuid.uuid1())
        debug_log(f"request started with id: {request_id}","intialize_vector_db",request_id)
        data = request.get_json()
        debug_log(f"data in /intialize_vector_db: {str(data)}","intialize_vector_db", request_id)
        project_type = data.get("project_type")
        companyId = data.get("companyId")
        if project_type is None:
            debug_log(f"Need atleast project_type","intialize_vector_db",request_id)
            return {"status": f"Need projectId or a companyId"}
        debug_log(f"starting clustering thread for project_type:{project_type} and company:{companyId}","intialize_vector_db", request_id)
        status = intialize_tags_in_vector_db(request_id,project_type)
        if status:
            return {"status": f"success"}
        else:
            return {"status": f"failure"}
    except Exception as e:
        error_log(400,f"exception occured in intialize_vector_db: {str(e)}","intialize_vector_db")

@app.route('/ai/v1/assessment', methods=["POST"])
def assessment():
    try:
        request_id = str(uuid.uuid1())
        # project_id,company_id,request_id
        debug_log(f"request started with id: {request_id}","assessment",request_id)
        data = request.get_json()
        debug_log(f"data in /assessment: {str(data)}","assessment", request_id)
        projectId = data.get("projectId")
        companyId = data.get("companyId")
        if projectId is None or companyId is None:
            debug_log(f"Need projectId or a companyId","assessment",request_id)
            return {"status": f"Need projectId or a companyId"}
        debug_log(f"starting assessment thread for project:{projectId} and company:{companyId}","assessment", request_id)
        processing_thread = threading.Thread(target=assess_project,args=(projectId,companyId,request_id))
        processing_thread.start()
        return {"status": f"process started with id: {str(request_id)}"}
    except Exception as e:
        error_log(400,f"exception occured in assessment: {str(e)}","assessment")

if __name__ == '__main__':
    folder_name = "logs"
    if not os.path.exists(folder_name):
        # Create the folder
        os.makedirs(folder_name)
        debug_log(f"Folder '{folder_name}' created successfully.","__main__")
    else:
        debug_log(f"Folder '{folder_name}' already exists.","__main__")
    success_log(200,"RAG API Started","__main__")
    print("api is live")
    serve(app, host='0.0.0.0', port=5004, threads=13, channel_timeout=10000)
