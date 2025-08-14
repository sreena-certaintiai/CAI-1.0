import os
import uuid
from typing import Optional, Union
import time
import uvicorn
from dotenv import load_dotenv
from fastapi import BackgroundTasks, FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.openapi.utils import get_openapi
from fastapi.responses import JSONResponse
import pandas as pd
from pydantic import BaseModel
import json
from faststream.rabbit.fastapi import RabbitRouter
from faststream.rabbit import RabbitMessage
from faststream.security import BaseSecurity
from faststream.security import SASLPlaintext
from src.logging.config_log import debug_log, error_log, success_log
from src.tagging.tagger import initialize_tags_in_vector_db,retag_information, update_old_information
import src.db.connect_db as db
from src.db.connect_db import fetch_df
from sqlalchemy import text

load_dotenv(override=True)
# app = FastAPI(docs_url="/docs", root_path="/ai")

from src.utils.utils import fetch_ai_configuration

RABBITMQ_HOST = fetch_ai_configuration("RABBITMQ_HOST")
RABBITMQ_PORT = fetch_ai_configuration("RABBITMQ_PORT", "int")
RABBITMQ_USER = fetch_ai_configuration("RABBITMQ_USER")
RABBITMQ_PASS = fetch_ai_configuration("RABBITMQ_PASS")
QUEUE_NAME = fetch_ai_configuration("QUEUE_NAME")

status, engine = db.connect_with_sql()

rabbit_security = SASLPlaintext(
    username=RABBITMQ_USER,
    password=RABBITMQ_PASS,
)
router = RabbitRouter(host=RABBITMQ_HOST, port=RABBITMQ_PORT, security=rabbit_security)
publisher = router.publisher(queue=QUEUE_NAME)

app = FastAPI(docs_url="/docs")

openapi_schema_url = fetch_ai_configuration("openapi_schema_url","string")


def custom_openapi():
    if app.openapi_schema:
        return app.openapi_schema
    openapi_schema = get_openapi(
        title="AI API Documentation",
        version="1.0.0",
        description="This API is responsible for project information ingestion into vector DB, summary generation, assessment, rnd score caulculation",
        routes=app.routes
    )
    openapi_schema["servers"] = [{"url": f"{openapi_schema_url}"}]
    app.openapi_schema = openapi_schema
    return app.openapi_schema


app.openapi = custom_openapi


# Pydantic models for request validation
class RequestData(BaseModel):
    companyId: Union[str, int]
    projectId: Optional[Union[str, int]] = None


class RagIngestRequestData(BaseModel):
    companyId: Union[str, int]
    projectId: Union[str, int]


class SummarizeRequestData(BaseModel):
    companyId: Union[str, int]
    projectId: Union[str, int]


# class InitializeVectorDbData(BaseModel):
#     project_type: Optional[Union[str, int]] = "software development"
#     companyId: Optional[Union[str, int]] = "DEFAULT"

# This class is deprecated and has been replaced by RndCalculateData and GenerateInteractionsData
# class AssessmentData(BaseModel):
#     companyId: Union[str, int]
#     projectId: Union[str, int]


class UpdateOldDataData(BaseModel):
    projectId: Union[str, int]
    companyId: Optional[Union[str, int]] = None


class RndCalculateData(BaseModel):
    companyId: Union[str, int]
    projectId: Union[str, int]


class RetagInfoData(BaseModel):
    project_type: Optional[Union[str, int]] = "software development"
    companyId: Union[str, int]
    used_flag: Optional[Union[str, int]] = False
    projectId: Optional[Union[str, int]] = None
    regenerate_embedding: Optional[Union[str, int]] = False


class GenerateInteractionsData(BaseModel):
    companyId: Union[str, int]
    projectId: Union[str, int]


# API endpoints
@app.post("/generate_project_summary")
async def generate_project_summary(data: RequestData, request: Request, background_task: BackgroundTasks):
    """Main endpoint to generate project summaries"""
    try:
        request_id = str(uuid.uuid1())
        debug_log(f"request started with id: {request_id}", "generate_project_summary", request_id)
        # data = request.get_json()
        debug_log(f"data in /generate_project_summary: {str(data)}", "generate_project_summary", request_id)
        projectId = data.projectId
        companyId = data.companyId

        if projectId is None and companyId is None:
            return JSONResponse(content={"status": f"Need companyId atleast."}, status_code=401)
        else:
            debug_log(f"starting rag ingestion thread for project:{projectId} and company:{companyId}",
                      "generate_project_summary", request_id)

            # Get projectCode from the database
            projectCode = None
            try:
                if projectId:
                    query = f"SELECT projectCode FROM certaintimaster.projects WHERE projectId = '{projectId}' AND companyId = '{companyId}'"
                    inti = time.time()
                    project_status, project_df = fetch_df(query, engine)
                    debug_log(f"sql fetch time taken: {str(time.time() - inti)}", "generate_project_summary", request_id)

                    if project_status and isinstance(project_df, pd.DataFrame) and not project_df.empty:
                        projectCode = project_df["projectCode"].values[0]
                        debug_log(f"Retrieved projectCode: {projectCode}", "generate_project_summary", request_id)
            except Exception as e:
                error_log(400, f"Error retrieving projectCode: {str(e)}", "generate_project_summary", request_id)

            message = {
                "request_id": request_id,
                "projectId": projectId,
                "companyId": companyId,
                "service": "generate_project_summary",
                "projectCode": projectCode
            }
            create_entry_for_queue_request(companyId=companyId, request_id=request_id, projectId=projectId, service="generate_project_summary", projectCode=projectCode)
            await publisher.publish(
                queue=QUEUE_NAME,
                message=json.dumps(message)
            )

        return JSONResponse(content={"status": f"thread started with id: {str(request_id)}"}, status_code=200)
    except Exception as e:
        error_log(400, f"exception occurred in generate_project_summary: {str(e)}", "generate_project_summary",
                  request_id)
        return JSONResponse(content={f"error": f"{str(e)}"}, status_code=500)


@app.post("/rag_ingest")
async def rag_ingest(data: RagIngestRequestData, request: Request, background_task: BackgroundTasks):
    """Endpoint to ingest project documents into RAG system"""
    try:
        request_id = str(uuid.uuid1())
        debug_log(f"request started with id: {request_id}", "rag_ingest", request_id)
        debug_log(f"data in /rag_ingest: {str(data)}", "rag_ingest", request_id)
        projectId = data.projectId
        companyId = data.companyId
        if projectId is None or companyId is None:
            return JSONResponse(content={"status": f"Need both projectId and companyId"}, status_code=401)
        debug_log(f"starting rag ingestion thread for project:{projectId} and company:{companyId}", "rag_ingest",
                  request_id)

        # Get projectCode from the database
        projectCode = None
        try:
            query = f"SELECT projectCode FROM certaintimaster.projects WHERE projectId = '{projectId}' AND companyId = '{companyId}'"
            inti = time.time()
            project_status, project_df = fetch_df(query, engine)
            debug_log(f"sql fetch time taken: {str(time.time() - inti)}", "rag_ingest", request_id)

            if project_status and isinstance(project_df, pd.DataFrame) and not project_df.empty:
                projectCode = project_df["projectCode"].values[0]
                debug_log(f"Retrieved projectCode: {projectCode}", "rag_ingest", request_id)
        except Exception as e:
            error_log(400, f"Error retrieving projectCode: {str(e)}", "rag_ingest", request_id)

        message = {
            "request_id": request_id,
            "projectId": projectId,
            "companyId": companyId,
            "service": "rag_ingest",
            "projectCode": projectCode
        }
        create_entry_for_queue_request(companyId=companyId, request_id=request_id, projectId=projectId, service="rag_ingest", projectCode=projectCode)
        await publisher.publish(
            queue=QUEUE_NAME,
            message=json.dumps(message)
        )
        return JSONResponse(content={"status": f"thread started with id: {str(request_id)}"}, status_code=200)
    except Exception as e:
        error_log(400, f"exception occurred in rag_ingest: {str(e)}", "rag_ingest", request_id)
        return JSONResponse(content={"error": f"{str(e)}"}, status_code=500)


@app.post("/summarize")
async def summarize(data: SummarizeRequestData, request: Request, background_task: BackgroundTasks):
    try:
        request_id = str(uuid.uuid1())
        debug_log(f"request started with id: {request_id}", "summarize", request_id)
        debug_log(f"data in /summarize: {str(data)}", "summarize", request_id)
        projectId = data.projectId
        companyId = data.companyId
        if projectId is None or companyId is None:
            debug_log(f"Need both projectId and companyId", "summarize", request_id)
            return JSONResponse(content={"status": f"Need projectId or a companyId"}, status_code=401)
        debug_log(f"starting clustering thread for project:{projectId} and company:{companyId}", "summarize",
                  request_id)

        # Get projectCode from the database
        projectCode = None
        try:
            query = f"SELECT projectCode FROM certaintimaster.projects WHERE projectId = '{projectId}' AND companyId = '{companyId}'"
            inti = time.time()
            project_status, project_df = fetch_df(query, engine)
            debug_log(f"sql fetch time taken: {str(time.time() - inti)}", "summarize", request_id)

            if project_status and isinstance(project_df, pd.DataFrame) and not project_df.empty:
                projectCode = project_df["projectCode"].values[0]
                debug_log(f"Retrieved projectCode: {projectCode}", "summarize", request_id)
        except Exception as e:
            error_log(400, f"Error retrieving projectCode: {str(e)}", "summarize", request_id)

        # Create a message for RabbitMQ
        message = {
            "request_id": request_id,
            "projectId": projectId,
            "companyId": companyId,
            "service": "summarize",
            "projectCode": projectCode
        }

        # Create an entry in the database for tracking
        create_entry_for_queue_request(companyId=companyId, request_id=request_id, projectId=projectId, service="summarize", projectCode=projectCode)

        # Publish the message to RabbitMQ
        await publisher.publish(
            queue=QUEUE_NAME,
            message=json.dumps(message)
        )

        return JSONResponse(content={"status": f"process started with id: {str(request_id)}"}, status_code=200)
    except Exception as e:
        error_log(400, f"exception occurred in summarize: {str(e)}", "summarize", request_id)
        return JSONResponse(content={"error": f"{str(e)}"}, status_code=500)


@app.post("/initialize_vector_db")
def initialize_vector_db(request: Request, background_task: BackgroundTasks):
    try:
        request_id = str(uuid.uuid1())
        debug_log(f"request started with id: {request_id}", "initialize_vector_db", request_id)

        # Try to initialize framework tags with multiple retries
        max_retries = 3
        status = False

        for attempt in range(1, max_retries + 1):
            try:
                debug_log(f"Attempt {attempt}/{max_retries} to initialize framework tags", "initialize_vector_db", request_id)
                status = initialize_tags_in_vector_db(request_id)
                if status:
                    debug_log(f"Framework tags initialized successfully on attempt {attempt}", "initialize_vector_db", request_id)
                    break
                else:
                    debug_log(f"Failed to initialize framework tags on attempt {attempt}", "initialize_vector_db", request_id)
                    if attempt < max_retries:
                        debug_log(f"Waiting 5 seconds before retry...", "initialize_vector_db", request_id)
                        time.sleep(5)
            except Exception as inner_e:
                debug_log(f"Error during initialization attempt {attempt}: {str(inner_e)}", "initialize_vector_db", request_id)
                if attempt < max_retries:
                    debug_log(f"Waiting 5 seconds before retry...", "initialize_vector_db", request_id)
                    time.sleep(5)

        if status:
            return JSONResponse(content={"status": "success", "message": "Framework tags initialized successfully"}, status_code=200)
        else:
            error_log(400, "Failed to initialize framework tags after multiple attempts", "initialize_vector_db", request_id)
            return JSONResponse(content={"status": "failure", "message": "Failed to initialize framework tags after multiple attempts"}, status_code=400)
    except Exception as e:
        error_log(400, f"Exception occurred in initialize_vector_db: {str(e)}", "initialize_vector_db", request_id)
        return JSONResponse(content={"status": "error", "message": f"An unexpected error occurred: {str(e)}"}, status_code=500)


@app.post("/rnd_calculate")
async def rnd_calculate(data: RndCalculateData, request: Request, background_task: BackgroundTasks):
    try:
        request_id = str(uuid.uuid1())
        # project_id,company_id,request_id
        debug_log(f"request started with id: {request_id}", "rnd_calculate", request_id)
        debug_log(f"data in /rnd_calculate: {str(data)}", "rnd_calculate", request_id)
        projectId = data.projectId
        companyId = data.companyId
        if projectId is None or companyId is None:
            debug_log(f"Need both projectId and companyId", "rnd_calculate", request_id)
            return JSONResponse(content={"status": f"Need projectId or a companyId"}, status_code=401)
        debug_log(f"starting rnd_calculate thread for project:{projectId} and company:{companyId}", "rnd_calculate",
                  request_id)

        # Get projectCode from the database
        projectCode = None
        try:
            query = f"SELECT projectCode FROM certaintimaster.projects WHERE projectId = '{projectId}' AND companyId = '{companyId}'"
            inti = time.time()
            project_status, project_df = fetch_df(query, engine)
            debug_log(f"sql fetch time taken: {str(time.time() - inti)}", "rnd_calculate", request_id)

            if project_status and isinstance(project_df, pd.DataFrame) and not project_df.empty:
                projectCode = project_df["projectCode"].values[0]
                debug_log(f"Retrieved projectCode: {projectCode}", "rnd_calculate", request_id)
        except Exception as e:
            error_log(400, f"Error retrieving projectCode: {str(e)}", "rnd_calculate", request_id)

        # Create a message for RabbitMQ
        message = {
            "request_id": request_id,
            "projectId": projectId,
            "companyId": companyId,
            "service": "rnd_calculate",
            "projectCode": projectCode
        }

        # Create an entry in the database for tracking
        create_entry_for_queue_request(companyId=companyId, request_id=request_id, projectId=projectId, service="rnd_calculate", projectCode=projectCode)

        # Publish the message to RabbitMQ
        await publisher.publish(
            queue=QUEUE_NAME,
            message=json.dumps(message)
        )

        return JSONResponse(content={"status": f"process started with id: {str(request_id)}"}, status_code=200)
    except Exception as e:
        error_log(400, f"exception occurred in rnd_calculate: {str(e)}", "rnd_calculate", request_id)
        return JSONResponse(content={"status": f"process started with id: {str(request_id)}"}, status_code=500)


@app.post("/update_old_data")
def update_old_data(data: UpdateOldDataData, request: Request, background_task: BackgroundTasks):
    try:
        request_id = str(uuid.uuid1())
        debug_log(
            f"request started with id: {request_id}", "update_old_data", request_id
        )
        debug_log(
            f"data in /update_old_data: {str(data)}", "update_old_data", request_id
        )
        projectId = data.projectId
        companyId = data.companyId
        if companyId is None:
            debug_log(f"Need atleast companyId", "update_old_data", request_id)
            return JSONResponse(content={"status": f"Need projectId or a companyId"}, status_code=401)
        status = update_old_information(companyId, request_id, projectId=projectId)
        if status:
            return JSONResponse(content={"status": f"success"}, status_code=200)
        else:
            return JSONResponse(content={"status": f"failure"}, status_code=401)
    except Exception as e:
        error_log(400, f"exception occured in update_old_data: {str(e)}", "update_old_data")
        return JSONResponse(content={"status": f"failure"}, status_code=500)


@app.post("/retag_info")
async def retag_info(data: RetagInfoData, request: Request, background_task: BackgroundTasks):
    try:
        request_id = str(uuid.uuid1())
        debug_log(f"request started with id: {request_id}", "retag_info", request_id)
        debug_log(f"data in /retag_info: {str(data)}", "retag_info", request_id)
        project_type = data.project_type
        companyId = data.companyId
        used_flag = data.used_flag
        projectId = data.projectId
        embedding_create = data.regenerate_embedding
        if project_type is None or companyId is None:
            debug_log(f"project_type and companyId can not be empty or None", "retag_info", request_id)
            return JSONResponse(content={"status": f"Need project_type or a companyId"}, status_code=401)

        # Get projectCode from the database if projectId is provided
        projectCode = None
        if projectId:
            try:
                query = f"SELECT projectCode FROM certaintimaster.projects WHERE projectId = '{projectId}' AND companyId = '{companyId}'"
                inti = time.time()
                project_status, project_df = fetch_df(query, engine)
                debug_log(f"sql fetch time taken: {str(time.time() - inti)}", "retag_info", request_id)

                if project_status and isinstance(project_df, pd.DataFrame) and not project_df.empty:
                    projectCode = project_df["projectCode"].values[0]
                    debug_log(f"Retrieved projectCode: {projectCode}", "retag_info", request_id)
            except Exception as e:
                error_log(400, f"Error retrieving projectCode: {str(e)}", "retag_info", request_id)

        # Create a message for RabbitMQ
        message = {
            "request_id": request_id,
            "projectId": projectId,
            "companyId": companyId,
            "service": "retag_info",
            "projectCode": projectCode,
            "project_type": project_type,
            "used_flag": used_flag,
            "embedding_create": embedding_create
        }

        # Create an entry in the database for tracking
        create_entry_for_queue_request(companyId=companyId, request_id=request_id, projectId=projectId, service="retag_info", projectCode=projectCode)

        # Publish the message to RabbitMQ
        await publisher.publish(
            queue=QUEUE_NAME,
            message=json.dumps(message)
        )

        return JSONResponse(content={"status": f"process started with id: {str(request_id)}"}, status_code=200)
    except Exception as e:
        error_log(400, f"exception occured in retag_info: {str(e)}", "retag_info")
        return JSONResponse(content={"error": f"{str(e)}"}, status_code=500)


@app.post("/generate_interactions")
async def generate_interactions_endpoint(data: GenerateInteractionsData, request: Request, background_task: BackgroundTasks):
    try:
        request_id = str(uuid.uuid1())
        debug_log(f"request started with id: {request_id}", "generate_interactions_endpoint", request_id)
        debug_log(f"data in /generate_interactions: {str(data)}", "generate_interactions_endpoint", request_id)
        projectId = data.projectId
        companyId = data.companyId
        if projectId is None or companyId is None:
            debug_log(f"Need both projectId and companyId", "generate_interactions_endpoint", request_id)
            return JSONResponse(content={"status": f"Need projectId or a companyId"}, status_code=401)
        debug_log(f"starting generate_interactions thread for project:{projectId} and company:{companyId}", 
                  "generate_interactions_endpoint", request_id)

        # Get projectCode from the database
        projectCode = None
        try:
            query = f"SELECT projectCode FROM certaintimaster.projects WHERE projectId = '{projectId}' AND companyId = '{companyId}'"
            inti = time.time()
            project_status, project_df = fetch_df(query, engine)
            debug_log(f"sql fetch time taken: {str(time.time() - inti)}", "generate_interactions_endpoint", request_id)

            if project_status and isinstance(project_df, pd.DataFrame) and not project_df.empty:
                projectCode = project_df["projectCode"].values[0]
                debug_log(f"Retrieved projectCode: {projectCode}", "generate_interactions_endpoint", request_id)
        except Exception as e:
            error_log(400, f"Error retrieving projectCode: {str(e)}", "generate_interactions_endpoint", request_id)

        # Get the latest assessment_id for the project
        assessment_id = None
        try:
            query = f"SELECT id FROM certaintimaster.master_project_ai_assessment WHERE projectId = '{projectId}' AND companyId = '{companyId}' AND status = 'active' ORDER BY createdtime DESC LIMIT 1"
            inti = time.time()
            assessment_status, assessment_df = fetch_df(query, engine)
            debug_log(f"sql fetch time taken: {str(time.time() - inti)}", "generate_interactions_endpoint", request_id)

            if assessment_status and isinstance(assessment_df, pd.DataFrame) and not assessment_df.empty:
                assessment_id = assessment_df["id"].values[0]
                debug_log(f"Retrieved assessment_id: {assessment_id}", "generate_interactions_endpoint", request_id)
            else:
                debug_log(f"No assessment found for project:{projectId}", "generate_interactions_endpoint", request_id)
                return JSONResponse(content={"status": "failure", "message": "No assessment found for the project"}, status_code=400)
        except Exception as e:
            error_log(400, f"Error retrieving assessment_id: {str(e)}", "generate_interactions_endpoint", request_id)
            return JSONResponse(content={"status": "error", "message": f"Error retrieving assessment_id: {str(e)}"}, status_code=500)

        # Create a message for RabbitMQ
        message = {
            "request_id": request_id,
            "projectId": projectId,
            "companyId": companyId,
            "service": "generate_interactions",
            "projectCode": projectCode,
            "assessment_id": assessment_id
        }

        # Create an entry in the database for tracking
        create_entry_for_queue_request(companyId=companyId, request_id=request_id, projectId=projectId, service="generate_interactions", projectCode=projectCode)

        # Publish the message to RabbitMQ
        await publisher.publish(
            queue=QUEUE_NAME,
            message=json.dumps(message)
        )

        return JSONResponse(content={"status": f"process started with id: {str(request_id)}"}, status_code=200)
    except Exception as e:
        error_log(400, f"exception occurred in generate_interactions_endpoint: {str(e)}", "generate_interactions_endpoint", request_id)
        return JSONResponse(content={"error": f"{str(e)}"}, status_code=500)


@app.get("/live")
def live():
    try:
        return JSONResponse(content={"status": True}, status_code=200)
    except Exception as e:
        error_log(400, f"exception occured in live: {str(e)}", "live")
        return JSONResponse(content={"status": False}, status_code=500)



def create_entry_for_queue_request(request_id, companyId, projectId='all', service='queue', projectCode=None):
    debug_log("adding record in master_ai_request", "create_entry_for_queue_request", request_id)
    df = pd.DataFrame(
        {"id": [str(uuid.uuid1())], "service": [service], "requestId": [request_id], "companyId": [companyId],
         "projectId": [projectId], "projectCode": [projectCode], "status": ['queued'], "createdby": ['system']},
        columns=["id", "service", "requestId", "companyId", "projectId", "projectCode", "status", "createdby"])
    inti = time.time()
    df.to_sql("master_ai_request", engine, if_exists="append", index=False)
    debug_log(f"sql insert time taken: {str(time.time() - inti)}", "create_entry_for_queue_request", request_id)


app.include_router(router)

# Main execution
if __name__ == "__main__":
    # Initialize logging
    folder_name = "logs"
    if not os.path.exists(folder_name):
        # Create the folder
        os.makedirs(folder_name)
        debug_log(f"Folder '{folder_name}' created successfully.", "__main__")
    else:
        debug_log(f"Folder '{folder_name}' already exists.", "__main__")
    success_log(200, "RAG API Started", "__main__")

    print("initializing framework tags into vector db")
    initialize_tags_in_vector_db_status = False

    # Try to initialize framework tags with multiple retries
    max_retries = 3
    for attempt in range(1, max_retries + 1):
        try:
            print(f"Attempt {attempt}/{max_retries} to initialize framework tags")
            initialize_tags_in_vector_db_status = initialize_tags_in_vector_db('init')
            if initialize_tags_in_vector_db_status:
                print(f"Framework tags initialized successfully on attempt {attempt}")
                break
            else:
                print(f"Failed to initialize framework tags on attempt {attempt}")
                if attempt < max_retries:
                    print(f"Waiting 5 seconds before retry...")
                    time.sleep(5)
        except Exception as e:
            print(f"Error during initialization attempt {attempt}: {str(e)}")
            if attempt < max_retries:
                print(f"Waiting 5 seconds before retry...")
                time.sleep(5)

    print(f"initialize_tags_in_vector_db: {initialize_tags_in_vector_db_status}")

    # Start the API regardless of initialization status
    print("Starting API...")
    if not initialize_tags_in_vector_db_status:
        print("WARNING: Framework tags were not initialized. Some functionality may be limited.")
        error_log(400, "API started without framework tags initialization. Some functionality may be limited.", "__main__")
    else:
        print("API is Live with framework tags initialized!")

    uvicorn.run("app:app", host="0.0.0.0", port=5004, workers=1)


# This endpoint is deprecated and has been replaced by /rnd_calculation and /generate_interactions
# @app.post("/assessment")
# async def assessment(data: AssessmentData, request: Request, background_task: BackgroundTasks):
#     try:
#         request_id = str(uuid.uuid1())
#         # project_id,company_id,request_id
#         debug_log(f"request started with id: {request_id}", "assessment", request_id)
#         debug_log(f"data in /assessment: {str(data)}", "assessment", request_id)
#         projectId = data.projectId
#         companyId = data.companyId
#         if projectId is None or companyId is None:
#             debug_log(f"Need both projectId and companyId", "assessment", request_id)
#             return JSONResponse(content={"status": f"Need projectId or a companyId"}, status_code=401)
#         debug_log(f"starting assessment thread for project:{projectId} and company:{companyId}", "assessment",
#                   request_id)
#
#         # Get projectCode from the database
#         projectCode = None
#         try:
#             query = f"SELECT projectCode FROM certaintimaster.projects WHERE projectId = '{projectId}' AND companyId = '{companyId}'"
#             inti = time.time()
#             project_status, project_df = fetch_df(query, engine)
#             debug_log(f"sql fetch time taken: {str(time.time() - inti)}", "assessment", request_id)
#
#             if project_status and isinstance(project_df, pd.DataFrame) and not project_df.empty:
#                 projectCode = project_df["projectCode"].values[0]
#                 debug_log(f"Retrieved projectCode: {projectCode}", "assessment", request_id)
#         except Exception as e:
#             error_log(400, f"Error retrieving projectCode: {str(e)}", "assessment", request_id)
#
#         # Create a message for RabbitMQ
#         message = {
#             "request_id": request_id,
#             "projectId": projectId,
#             "companyId": companyId,
#             "service": "assessment",
#             "projectCode": projectCode
#         }
#
#         # Create an entry in the database for tracking
#         create_entry_for_queue_request(companyId=companyId, request_id=request_id, projectId=projectId, service="assessment", projectCode=projectCode)
#
#         # Publish the message to RabbitMQ
#         await publisher.publish(
#             queue=QUEUE_NAME,
#             message=json.dumps(message)
#         )
#
#         return JSONResponse(content={"status": f"process started with id: {str(request_id)}"}, status_code=200)
#     except Exception as e:
#         error_log(400, f"exception occurred in assessment: {str(e)}", "assessment", request_id)
#         return JSONResponse(content={"error": f"{str(e)}"}, status_code=500)
