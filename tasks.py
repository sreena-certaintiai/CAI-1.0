import json
import time
from src.main import ingest_project_information, generate_project_summary_main, generate_company_summary
from src.clustering.clustering import clustering
from src.assessment.assessment import calculate_rnd_potential_FZC, generate_interactions
from src.tagging.tagger import retag_information
from faststream import FastStream
from faststream.rabbit import RabbitBroker
from faststream.rabbit import RabbitMessage
from faststream.rabbit import RabbitQueue
from faststream.security import BaseSecurity
from faststream.security import SASLPlaintext
from uuid import uuid4
import src.db.connect_db as db
import json
from src.logging.config_log import debug_log, error_log
import asyncio
from sqlalchemy import text
from src.utils.utils import fetch_ai_configuration

RABBITMQ_HOST = fetch_ai_configuration("RABBITMQ_HOST")
RABBITMQ_PORT = fetch_ai_configuration("RABBITMQ_PORT", "int")
RABBITMQ_USER = fetch_ai_configuration("RABBITMQ_USER")
RABBITMQ_PASS = fetch_ai_configuration("RABBITMQ_PASS")
QUEUE_NAME = fetch_ai_configuration("QUEUE_NAME")

status, engine = db.connect_with_sql()

rabbit_security = SASLPlaintext(
    username=RABBITMQ_USER,
    password=RABBITMQ_PASS
)

broker = RabbitBroker(
    host=RABBITMQ_HOST,
    port=RABBITMQ_PORT,
    security=rabbit_security,
    max_consumers=1  # Increased from 1 to 5 to allow processing multiple messages concurrently
)

task_queue = RabbitQueue(
    name=QUEUE_NAME,
)

app = FastStream(broker)


@broker.subscriber(queue=task_queue, retry=True)
async def handle_msg(msg: RabbitMessage):
    try:
        data = json.loads(msg.body.decode('utf-8'))
        project_id = data.get("projectId")
        company_id = data.get("companyId")
        request_id = data.get("request_id")
        service = data.get("service", "queue")  # Default to 'queue' for backward compatibility
        project_code = data.get("projectCode")

        # Check for existing processing requests
        # If project_id is provided, check for requests with the same project_id and service
        # If project_id is None or 'all', check for requests with the same company_id and service
        if project_id and project_id != 'all':
            querry = f"SELECT * FROM certaintimaster.master_ai_request WHERE projectId = '{project_id}' AND service = '{service}' AND status = 'processing' ORDER BY createdtime DESC"
        else:
            querry = f"SELECT * FROM certaintimaster.master_ai_request WHERE companyId = '{company_id}' AND service = '{service}' AND status = 'processing' ORDER BY createdtime DESC"

        with engine.begin() as conn:
            res = conn.execute(text(querry)).fetchall()

        if res:
            # Instead of republishing the message, just acknowledge it
            # This prevents message multiplication when there are already processing requests
            debug_log(
                f"Skipping duplicate request for project:{project_id}, company:{company_id}, service:{service} as it's already being processed",
                "handle_msg", request_id)
            await msg.ack()
        else:
            print(f"Processing message: {json.dumps(data, indent=1)}")

            debug_log(
                f"updating status field to processing for {request_id} {str(project_id)} of company {str(company_id)} from certaintimaster.master_ai_request",
                "processing_by_worker")
            querry = f"UPDATE certaintimaster.master_ai_request SET status = 'processing' WHERE requestId = '{request_id}' AND service = '{service}'"
            inti = time.time()
            status, td2 = db.run_query(querry, engine)
            debug_log(f"sql run time taken: {str(time.time() - inti)}", "processing_by_worker", request_id)

            # Start timing the processing
            process_start_time = time.time()

            # Process based on service type
            if service == "rag_ingest":
                # For rag_ingest, always call ingest_project_information
                if project_id and company_id:
                    await asyncio.to_thread(ingest_project_information, project_id, company_id, request_id)
                else:
                    print(f"Invalid data for rag_ingest task {request_id}: {data}")
            elif service == "generate_project_summary":
                # For generate_project_summary, call the new generate_project_summary function
                if project_id and company_id:
                    await asyncio.to_thread(generate_project_summary_main, project_id, company_id, request_id)
                elif company_id:
                    # For company-wide processing, use generate_company_summary
                    # This will call generate_project_summary for each project in the company
                    await asyncio.to_thread(generate_company_summary, company_id, request_id)
                else:
                    print(f"Invalid data for generate_project_summary task {request_id}: {data}")
            elif service == "summarize":
                # For summarize, call clustering
                if project_id and company_id:
                    await asyncio.to_thread(clustering, project_id, company_id, request_id)
                else:
                    print(f"Invalid data for summarize task {request_id}: {data}")
            # elif service == "assessment":
            #     # For assessment, call assess_project
            #     if project_id and company_id:
            #         await asyncio.to_thread(assess_project, project_id, company_id, request_id)
            #     else:
            #         print(f"Invalid data for assessment task {request_id}: {data}")
            elif service == "rnd_calculate":
                # For rnd_calculate, call calculate_rnd_potential_hybrid
                if project_id and company_id:
                    await asyncio.to_thread(calculate_rnd_potential_FZC, project_id, company_id, request_id,project_code=project_code)
                else:
                    print(f"Invalid data for rnd_calculate task {request_id}: {data}")
            elif service == "generate_interactions":
                # For generate_interactions, call generate_interactions
                if project_id and company_id:
                    assessment_id = data.get("assessment_id")
                    project_code = data.get("projectCode")
                    if assessment_id and project_code:
                        await asyncio.to_thread(generate_interactions, company_id, project_id, request_id, assessment_id, project_code=project_code)
                    else:
                        print(f"Missing assessment_id or projectCode for generate_interactions task {request_id}: {data}")
                else:
                    print(f"Invalid data for generate_interactions task {request_id}: {data}")
            elif service == "retag_info":
                # For retag_info, call retag_information
                if company_id:
                    project_type = data.get("project_type", "software development")
                    used_flag = data.get("used_flag", False)
                    embedding_create = data.get("embedding_create", False)
                    await asyncio.to_thread(retag_information, company_id, project_type, request_id, 
                                           used_flag=used_flag, projectId=project_id, 
                                           embedding_create=embedding_create, force=True)
                else:
                    print(f"Invalid data for retag_info task {request_id}: {data}")
            else:
                print(f"Invalid data for task {request_id}: {data}")

            # Calculate the time taken for processing
            process_time_taken = time.time() - process_start_time
            debug_log(f"Process time taken: {process_time_taken}", "processing_by_worker", request_id)

            await msg.ack()

            debug_log(
                f"updating status field to processed for {request_id} {str(project_id)} of company {str(company_id)} from certaintimaster.master_ai_request",
                "processed_by_worker")
            querry = f"UPDATE certaintimaster.master_ai_request SET status = 'processed', timetaken = {float(process_time_taken)} WHERE requestId = '{request_id}' AND service = '{service}'"
            inti = time.time()
            status, td2 = db.run_query(querry, engine)
            debug_log(f"sql run time taken: {str(time.time() - inti)}", "processed_by_worker", request_id)
    except Exception as e:
        req_id_safe = locals().get("request_id", "unknown")
        error_log(400, f"exception occurred: {str(e)}", "consumer-exception", req_id_safe)
        await msg.nack(requeue=True)


# Optional: Add lifecycle hooks (as before) if needed
@app.on_startup
async def on_startup():
    debug_log("Worker starting up.", "lifecycle")
    # Check DB connection?


@app.on_shutdown
async def on_shutdown():
    debug_log("Worker shutting down.", "lifecycle")
    if engine:
        await asyncio.to_thread(engine.dispose)
        debug_log("Database engine disposed.", "lifecycle")
