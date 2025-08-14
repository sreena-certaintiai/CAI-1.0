from src.logging.config_log import error_log,debug_log
import src.db.connect_db as db
import datetime
import pandas as pd
from dotenv import load_dotenv
import uuid
import time
import copy
import requests
import json
from src.processor.document.document_processor import process_interactions, process_timesheet, process_survey, process_blob_batch

load_dotenv(override=True)

#Sql Db Object Creation
status, engine = db.connect_with_sql()

# Main ingestion function
def check_old_information_exists(projectId, companyId, request_id):
    """
    Check if old information exists for the project in the master_ai_knowledge_base table.
    Any ingested information gets saved in this table, making it the single source of truth.

    Returns True if any old information exists, False otherwise.
    """
    try:
        debug_log("Checking if old information exists for the project", "check_old_information_exists", request_id)

        # Check master_ai_knowledge_base
        debug_log(f"Checking master_ai_knowledge_base for project {str(projectId)} of company {str(companyId)}", 
                 "check_old_information_exists", request_id)
        query = "SELECT COUNT(*) as count FROM certaintimaster.master_ai_knowledge_base WHERE projectId = '{}' and companyId = '{}'".format(projectId, companyId)
        status, result = db.fetch_df(query, engine)
        if status and isinstance(result, pd.DataFrame) and not result.empty and result["count"].values[0] > 0:
            debug_log(f"Found old information in master_ai_knowledge_base", "check_old_information_exists", request_id)
            return True

        debug_log(f"No old information found for project {str(projectId)} of company {str(companyId)}", 
                 "check_old_information_exists", request_id)
        return False
    except Exception as e:
        error_log(400, f"Exception occurred while checking for old information: {str(e)}", 
                 "check_old_information_exists", request_id)
        # If there's an error, assume old information exists to be safe
        return True

def generate_project_summary_main(projectId, companyId, request_id):
    """
    Main function to orchestrate the entire project processing pipeline:
    1. Retagging (only if old information is available)
    2. Ingestion
    3. Summarization
    4. RND Calculation
    5. Generate Interactions
    """
    try:
        from src.utils.utils import fetch_ai_configuration
        debug_log("function started", "generate_project_summary", request_id)
        init_time = time.time()

        # Get project information from projects
        debug_log(f"querying certaintimaster.projects for project {str(projectId)} project of company {str(companyId)}.", 
                 "generate_project_summary", request_id)
        query = "SELECT projectCode, projectName FROM certaintimaster.projects WHERE projectId = '{}' and companyId = '{}'".format(projectId, companyId)
        inti = time.time()
        project_status, project_df = db.fetch_df(query, engine)
        debug_log(f"sql fetch time taken: {str(time.time()-inti)}", "generate_project_summary", request_id)

        project_code = None
        project_name = None
        if project_status and isinstance(project_df, pd.DataFrame) and (not project_df.empty):
            project_code = project_df["projectCode"].values[0]
            project_name = project_df["projectName"].values[0]

        # Check if old information exists for the project
        old_information_exists = check_old_information_exists(projectId, companyId, request_id)
        debug_log(f"Old information exists: {old_information_exists}", "generate_project_summary", request_id)

        # Initialize retagging status
        retag_information_status = False
        createdby = "system"

        # Only perform retagging if old information exists
        if old_information_exists:
            # 1. Call the /retag_info API endpoint
            debug_log("Step 1: Starting retagging process", "generate_project_summary", request_id)
            retagging_request_id = str(uuid.uuid1())

            # Call the /retag_info API endpoint
            retag_init_time = time.time()
            project_type = "software development"
            try:
                debug_log(f"Calling /retag_info API endpoint for project:{projectId} and company:{companyId}", 
                         "generate_project_summary", request_id)
                openapi_schema_url = fetch_ai_configuration("openapi_schema_url", "string")
                retag_url = f"{openapi_schema_url}/retag_info"
                retag_payload = {
                    "project_type": project_type,
                    "companyId": companyId,
                    "used_flag": False,
                    "projectId": projectId,
                    "regenerate_embedding": False
                }
                retag_response = requests.post(retag_url, json=retag_payload)
                if retag_response.status_code == 200:
                    response_data = retag_response.json()
                    retag_information_status = response_data.get("status") == "success"
                    debug_log(f"retag_information_status: {retag_information_status}", "generate_project_summary", request_id)

                    # Extract request_id from the status message if available
                    retagging_tracking_id = ""
                    if "status" in response_data:
                        status_message = response_data.get("status")
                        # The status message format is "process started with id: <request_id>"
                        if "with id:" in status_message:
                            retagging_tracking_id = status_message.split("with id:")[-1].strip()
                            debug_log(f"Extracted retagging_tracking_id: {retagging_tracking_id}", "generate_project_summary", request_id)

                    # Wait for the retagging process to complete
                    if retagging_tracking_id:
                        max_retries = 30  # Maximum number of retries
                        retry_interval = 10  # Seconds between retries
                        retagging_completed = False

                        debug_log(f"Waiting for retagging process to complete", "generate_project_summary", request_id)
                        for attempt in range(max_retries):
                            # Query the database to check the status of the retagging request
                            query = f"SELECT status FROM certaintimaster.master_ai_request WHERE requestId = '{retagging_tracking_id}' AND service = 'retag_info'"
                            status_check, status_result = db.fetch_df(query, engine)

                            if status_check and isinstance(status_result, pd.DataFrame) and not status_result.empty:
                                current_status = status_result["status"].values[0]
                                debug_log(f"Current status of retagging process: {current_status} (Attempt {attempt+1}/{max_retries})", 
                                         "generate_project_summary", request_id)

                                if current_status == 'processed':
                                    retagging_completed = True
                                    debug_log(f"Retagging process completed successfully", "generate_project_summary", request_id)
                                    break
                                elif current_status == 'exception':
                                    debug_log(f"Retagging process failed with exception", "generate_project_summary", request_id)
                                    break

                            # Wait before checking again
                            debug_log(f"Waiting {retry_interval} seconds before checking retagging status again", 
                                     "generate_project_summary", request_id)
                            time.sleep(retry_interval)

                        retag_information_status = retagging_completed
                    else:
                        # If we can't track the process, we'll check the database for the most recent retagging request
                        debug_log(f"No tracking ID found, checking most recent retagging status", "generate_project_summary", request_id)
                        query = f"SELECT status FROM certaintimaster.master_ai_request WHERE companyId = '{companyId}' AND projectId = '{projectId}' AND service = 'retag_info' ORDER BY createdtime DESC LIMIT 1"
                        status_check, status_result = db.fetch_df(query, engine)

                        if status_check and isinstance(status_result, pd.DataFrame) and not status_result.empty:
                            current_status = status_result["status"].values[0]
                            debug_log(f"Most recent retagging status: {current_status}", "generate_project_summary", request_id)
                            retag_information_status = (current_status == 'processed')
                else:
                    error_log(400, f"Failed to call /retag_info API endpoint: {retag_response.text}", 
                             "generate_project_summary", request_id)
                    retag_information_status = False
            except Exception as e:
                error_log(400, f"Exception occurred while calling /retag_info API endpoint: {str(e)}", 
                         "generate_project_summary", request_id)
                retag_information_status = False

            # Removed master_ai_request table update as it's handled by create_entry_for_queue_request in app.py
            retag_final_time = time.time() - retag_init_time
            debug_log(f"Skipping master_ai_request update for retagging status as it's handled by app.py", "generate_project_summary", request_id)
            debug_log(f"retag_final_time: {retag_final_time}", "generate_project_summary", request_id)

            # Check if retagging was successful before proceeding to ingestion
            if not retag_information_status:
                debug_log("Retagging process failed or timed out. Skipping remaining steps.", "generate_project_summary", request_id)
                return {
                    'status': False, 
                    'retagging': False, 
                    'old_information_exists': old_information_exists,
                    'ingestion': False, 
                    'summarization': False, 
                    'rnd_calculate': False,
                    'generate_interactions': False,
                    'reason': "Retagging process failed or timed out"
                }
        else:
            debug_log("No old information found. Skipping retagging process.", "generate_project_summary", request_id)

        # 2. Call the /rag_ingest API endpoint
        debug_log("Step 2: Starting ingestion process", "generate_project_summary", request_id)
        ingest_init_time = time.time()
        try:
            debug_log(f"Calling /rag_ingest API endpoint for project:{projectId} and company:{companyId}", 
                     "generate_project_summary", request_id)
            openapi_schema_url = fetch_ai_configuration("openapi_schema_url", "string")
            ingest_url = f"{openapi_schema_url}/rag_ingest"
            ingest_payload = {
                "projectId": projectId,
                "companyId": companyId,
                "request_id": request_id
            }
            ingest_response = requests.post(ingest_url, json=ingest_payload)

            if ingest_response.status_code == 200:
                ingest_response_data = ingest_response.json()
                ingest_status = True
                debug_log(f"ingest_status: {ingest_response_data}", "generate_project_summary", request_id)

                # Wait for the ingestion process to complete
                max_retries = 30  # Maximum number of retries
                retry_interval = 10  # Seconds between retries
                ingestion_completed = False

                for attempt in range(max_retries):
                    # Query the database to check the status of the ingestion request
                    query = f"SELECT status FROM certaintimaster.master_ai_request WHERE companyId = '{companyId}' AND projectId = '{projectId}' AND service = 'rag_ingest' ORDER BY createdtime DESC LIMIT 1"
                    status_check, status_result = db.fetch_df(query, engine)

                    if status_check and isinstance(status_result, pd.DataFrame) and not status_result.empty:
                        current_status = status_result["status"].values[0]
                        debug_log(f"Current status of ingestion process: {current_status} (Attempt {attempt+1}/{max_retries})", 
                                 "generate_project_summary", request_id)

                        if current_status == 'processed':
                            ingestion_completed = True
                            debug_log(f"Ingestion process completed successfully", "generate_project_summary", request_id)
                            break
                        elif current_status == 'exception':
                            debug_log(f"Ingestion process failed with exception", "generate_project_summary", request_id)
                            break

                    # Wait before checking again
                    debug_log(f"Waiting {retry_interval} seconds before checking ingestion status again", 
                             "generate_project_summary", request_id)
                    time.sleep(retry_interval)

                ingest_status = ingestion_completed

                # Check if ingestion was successful before proceeding to summarization
                if not ingestion_completed:
                    debug_log("Ingestion process failed or timed out. Skipping remaining steps.", "generate_project_summary", request_id)
                    # Prepare the retagging status
                    retagging_status = retag_information_status if old_information_exists else None

                    return {
                        'status': False, 
                        'retagging': retagging_status, 
                        'old_information_exists': old_information_exists,
                        'ingestion': False, 
                        'summarization': False, 
                        'rnd_calculate': False,
                        'generate_interactions': False,
                        'reason': "Ingestion process failed or timed out"
                    }
            else:
                error_log(400, f"Failed to call /rag_ingest API endpoint: {ingest_response.text}", 
                         "generate_project_summary", request_id)
                ingest_status = False

                # Skip remaining steps if ingestion API call failed
                # Prepare the retagging status
                retagging_status = retag_information_status if old_information_exists else None

                return {
                    'status': False, 
                    'retagging': retagging_status, 
                    'old_information_exists': old_information_exists,
                    'ingestion': False, 
                    'summarization': False, 
                    'rnd_calculate': False,
                    'generate_interactions': False,
                    'reason': "Failed to call ingestion API"
                }
        except Exception as e:
            error_log(400, f"Exception occurred while calling /rag_ingest API endpoint: {str(e)}", 
                     "generate_project_summary", request_id)
            ingest_status = False

            # Skip remaining steps if ingestion API call threw an exception
            # Prepare the retagging status
            retagging_status = retag_information_status if old_information_exists else None

            return {
                'status': False, 
                'retagging': retagging_status, 
                'old_information_exists': old_information_exists,
                'ingestion': False, 
                'summarization': False, 
                'rnd_calculate': False,
                'generate_interactions': False,
                'reason': f"Exception in ingestion: {str(e)}"
            }

        # 3. Call the /summarize API endpoint
        debug_log("Step 3: Starting summarization process", "generate_project_summary", request_id)
        summarize_init_time = time.time()
        summarize_request_id = str(uuid.uuid1())

        # Removed master_ai_request table update as it's handled by create_entry_for_queue_request in app.py
        debug_log("Skipping master_ai_request update for summarization as it's handled by app.py", "generate_project_summary", request_id)

        # Call the /summarize API endpoint
        try:
            debug_log(f"Calling /summarize API endpoint for project:{projectId} and company:{companyId}", 
                     "generate_project_summary", request_id)
            openapi_schema_url = fetch_ai_configuration("openapi_schema_url", "string")
            summarize_url = f"{openapi_schema_url}/summarize"
            summarize_payload = {
                "projectId": projectId,
                "companyId": companyId
            }
            summarize_response = requests.post(summarize_url, json=summarize_payload)

            if summarize_response.status_code == 200:
                summarize_response_data = summarize_response.json()
                summary_status = True
                debug_log(f"summary_status: {summarize_response_data}", "generate_project_summary", request_id)

                # Extract request_id from the status message if available
                summarize_tracking_id = ""
                if "status" in summarize_response_data:
                    status_message = summarize_response_data.get("status")
                    # The status message format is "process started with id: <request_id>"
                    if "with id:" in status_message:
                        summarize_tracking_id = status_message.split("with id:")[-1].strip()
                        debug_log(f"Extracted summarize_tracking_id: {summarize_tracking_id}", "generate_project_summary", request_id)

                # Wait for the summarize process to complete
                # Increased max_retries from 30 to 60 to allow more time for summarization (10 minutes instead of 5)
                max_retries = 20  # Maximum number of retries (10 minutes total wait time)
                retry_interval = 30  # Seconds between retries
                summarize_completed = False
                debug_log(f"Waiting up to {max_retries * retry_interval} seconds for summarization to complete", "generate_project_summary", request_id)

                for attempt in range(max_retries):
                    # Query the database to check the status of the summarize request
                    if summarize_tracking_id:
                        query = f"SELECT status FROM certaintimaster.master_ai_request WHERE requestId = '{summarize_tracking_id}' AND service = 'summarize'"
                    else:
                        query = f"SELECT status FROM certaintimaster.master_ai_request WHERE id = '{summarize_request_id}' AND service = 'summarize'"
                    status_check, status_result = db.fetch_df(query, engine)

                    if status_check and isinstance(status_result, pd.DataFrame) and not status_result.empty:
                        current_status = status_result["status"].values[0]
                        debug_log(f"Current status of summarize process: {current_status} (Attempt {attempt+1}/{max_retries})", 
                                 "generate_project_summary", request_id)

                        if current_status == 'processed':
                            summarize_completed = True
                            debug_log(f"Summarize process completed successfully", "generate_project_summary", request_id)
                            break
                        elif current_status == 'exception':
                            debug_log(f"Summarize process failed with exception", "generate_project_summary", request_id)
                            break

                    # Wait before checking again
                    debug_log(f"Waiting {retry_interval} seconds before checking summarize status again", 
                             "generate_project_summary", request_id)
                    time.sleep(retry_interval)

                # Removed master_ai_request table update as it's handled by create_entry_for_queue_request in app.py
                summarize_final_time = time.time() - summarize_init_time
                debug_log(f"Skipping master_ai_request update for summarization status as it's handled by app.py", "generate_project_summary", request_id)
                debug_log(f"summarize_final_time: {summarize_final_time}", "generate_project_summary", request_id)

                # Check if summarization was successful before proceeding to RND calculation and generate interactions
                if not summarize_completed:
                    debug_log("Summarization process failed or timed out. Skipping RND calculation and generate interactions steps.", "generate_project_summary", request_id)
                    # Prepare the retagging status
                    retagging_status = retag_information_status if old_information_exists else None

                    return {
                        'status': False, 
                        'retagging': retagging_status, 
                        'old_information_exists': old_information_exists,
                        'ingestion': ingest_status, 
                        'summarization': False, 
                        'rnd_calculate': False,
                        'generate_interactions': False,
                        'reason': "Summarization process failed or timed out"
                    }

            else:
                error_log(400, f"Failed to call /summarize API endpoint: {summarize_response.text}", 
                         "generate_project_summary", request_id)
                summary_status = False
                summarize_completed = False

                # Skip RND calculation and generate interactions if summarization API call failed
                # Prepare the retagging status
                retagging_status = retag_information_status if old_information_exists else None

                return {
                    'status': False, 
                    'retagging': retagging_status, 
                    'old_information_exists': old_information_exists,
                    'ingestion': ingest_status, 
                    'summarization': False, 
                    'rnd_calculate': False,
                    'generate_interactions': False,
                    'reason': "Failed to call summarization API"
                }
        except Exception as e:
            error_log(400, f"Exception occurred while calling /summarize API endpoint: {str(e)}", 
                     "generate_project_summary", request_id)
            summary_status = False
            summarize_completed = False

            # Skip RND calculation and generate interactions if summarization API call threw an exception
            # Prepare the retagging status
            retagging_status = retag_information_status if old_information_exists else None

            return {
                'status': False, 
                'retagging': retagging_status, 
                'old_information_exists': old_information_exists,
                'ingestion': ingest_status, 
                'summarization': False, 
                'rnd_calculate': False,
                'generate_interactions': False,
                'reason': f"Exception in summarization: {str(e)}"
            }

        # 4. Call the /rnd_calculate API endpoint
        debug_log("Step 4: Starting RND calculation process", "generate_project_summary", request_id)
        rnd_calculate_init_time = time.time()
        rnd_calculate_request_id = str(uuid.uuid1())

        # Call the /rnd_calculate API endpoint
        try:
            debug_log(f"Calling /rnd_calculate API endpoint for project:{projectId} and company:{companyId}", 
                     "generate_project_summary", request_id)
            if 'openapi_schema_url' not in locals():
                openapi_schema_url = fetch_ai_configuration("openapi_schema_url", "string")
            rnd_calculate_url = f"{openapi_schema_url}/rnd_calculate"
            rnd_calculate_payload = {
                "projectId": projectId,
                "companyId": companyId
            }
            rnd_calculate_response = requests.post(rnd_calculate_url, json=rnd_calculate_payload)
            if rnd_calculate_response.status_code == 200:
                response_data = rnd_calculate_response.json()
                rnd_calculate_status = True
                debug_log(f"rnd_calculate_status: {response_data}", "generate_project_summary", request_id)

                # Extract request_id from the status message if available
                rnd_calculate_tracking_id = ""
                if "status" in response_data:
                    status_message = response_data.get("status")
                    # The status message format is "process started with id: <request_id>"
                    if "with id:" in status_message:
                        rnd_calculate_tracking_id = status_message.split("with id:")[-1].strip()
                        debug_log(f"Extracted rnd_calculate_tracking_id: {rnd_calculate_tracking_id}", "generate_project_summary", request_id)

                # Wait for the rnd_calculate process to complete
                if rnd_calculate_tracking_id:
                    max_retries = 20  # Maximum number of retries
                    retry_interval = 10  # Seconds between retries
                    rnd_calculate_completed = False

                    debug_log(f"Waiting for rnd_calculate process to complete", "generate_project_summary", request_id)
                    for attempt in range(max_retries):
                        # Query the database to check the status of the rnd_calculate request
                        query = f"SELECT status FROM certaintimaster.master_ai_request WHERE requestId = '{rnd_calculate_tracking_id}' AND service = 'rnd_calculate'"
                        status_check, status_result = db.fetch_df(query, engine)

                        if status_check and isinstance(status_result, pd.DataFrame) and not status_result.empty:
                            current_status = status_result["status"].values[0]
                            debug_log(f"Current status of rnd_calculate process: {current_status} (Attempt {attempt+1}/{max_retries})", 
                                     "generate_project_summary", request_id)

                            if current_status == 'processed':
                                rnd_calculate_completed = True
                                debug_log(f"RND calculation process completed successfully", "generate_project_summary", request_id)
                                break
                            elif current_status == 'exception':
                                debug_log(f"RND calculation process failed with exception", "generate_project_summary", request_id)
                                break

                        # Wait before checking again
                        debug_log(f"Waiting {retry_interval} seconds before checking rnd_calculate status again", 
                                 "generate_project_summary", request_id)
                        time.sleep(retry_interval)

                    rnd_calculate_status = rnd_calculate_completed
                else:
                    # If we can't track the process, we'll check the database for the most recent rnd_calculate request
                    debug_log(f"No tracking ID found, checking most recent rnd_calculate status", "generate_project_summary", request_id)
                    query = f"SELECT status FROM certaintimaster.master_ai_request WHERE id = '{rnd_calculate_request_id}' AND service = 'rnd_calculate'"
                    status_check, status_result = db.fetch_df(query, engine)

                    if status_check and isinstance(status_result, pd.DataFrame) and not status_result.empty:
                        current_status = status_result["status"].values[0]
                        debug_log(f"Current rnd_calculate status: {current_status}", "generate_project_summary", request_id)
                        rnd_calculate_status = (current_status == 'processed')
            else:
                error_log(400, f"Failed to call /rnd_calculate API endpoint: {rnd_calculate_response.text}", 
                         "generate_project_summary", request_id)
                rnd_calculate_status = False
        except Exception as e:
            error_log(400, f"Exception occurred while calling /rnd_calculate API endpoint: {str(e)}", 
                     "generate_project_summary", request_id)
            rnd_calculate_status = False

        # Removed master_ai_request table update as it's handled by create_entry_for_queue_request in app.py
        rnd_calculate_final_time = time.time() - rnd_calculate_init_time
        debug_log(f"Skipping master_ai_request update for rnd_calculate status as it's handled by app.py", "generate_project_summary", request_id)
        debug_log(f"rnd_calculate_final_time: {rnd_calculate_final_time}", "generate_project_summary", request_id)

        # 5. Call the /generate_interactions API endpoint
        debug_log("Step 5: Starting generate interactions process", "generate_project_summary", request_id)
        generate_interactions_init_time = time.time()
        generate_interactions_request_id = str(uuid.uuid1())

        # Removed master_ai_request table update as it's handled by create_entry_for_queue_request in app.py
        debug_log("Skipping master_ai_request update for generate_interactions as it's handled by app.py", "generate_project_summary", request_id)

        # Call the /generate_interactions API endpoint
        try:
            debug_log(f"Calling /generate_interactions API endpoint for project:{projectId} and company:{companyId}", 
                     "generate_project_summary", request_id)
            if 'openapi_schema_url' not in locals():
                openapi_schema_url = fetch_ai_configuration("openapi_schema_url", "string")
            generate_interactions_url = f"{openapi_schema_url}/generate_interactions"
            generate_interactions_payload = {
                "projectId": projectId,
                "companyId": companyId
            }
            generate_interactions_response = requests.post(generate_interactions_url, json=generate_interactions_payload)
            if generate_interactions_response.status_code == 200:
                response_data = generate_interactions_response.json()
                generate_interactions_status = True
                debug_log(f"generate_interactions_status: {response_data}", "generate_project_summary", request_id)

                # Extract request_id from the status message if available
                generate_interactions_tracking_id = ""
                if "status" in response_data:
                    status_message = response_data.get("status")
                    # The status message format is "process started with id: <request_id>"
                    if "with id:" in status_message:
                        generate_interactions_tracking_id = status_message.split("with id:")[-1].strip()
                        debug_log(f"Extracted generate_interactions_tracking_id: {generate_interactions_tracking_id}", "generate_project_summary", request_id)

                # Wait for the generate_interactions process to complete
                if generate_interactions_tracking_id:
                    max_retries = 15  # Maximum number of retries
                    retry_interval = 20  # Seconds between retries
                    generate_interactions_completed = False

                    debug_log(f"Waiting for generate_interactions process to complete", "generate_project_summary", request_id)
                    for attempt in range(max_retries):
                        # Query the database to check the status of the generate_interactions request
                        query = f"SELECT status FROM certaintimaster.master_ai_request WHERE requestId = '{generate_interactions_tracking_id}' AND service = 'generate_interactions'"
                        status_check, status_result = db.fetch_df(query, engine)

                        if status_check and isinstance(status_result, pd.DataFrame) and not status_result.empty:
                            current_status = status_result["status"].values[0]
                            debug_log(f"Current status of generate_interactions process: {current_status} (Attempt {attempt+1}/{max_retries})", 
                                     "generate_project_summary", request_id)

                            if current_status == 'processed':
                                generate_interactions_completed = True
                                debug_log(f"Generate interactions process completed successfully", "generate_project_summary", request_id)
                                break
                            elif current_status == 'exception':
                                debug_log(f"Generate interactions process failed with exception", "generate_project_summary", request_id)
                                break

                        # Wait before checking again
                        debug_log(f"Waiting {retry_interval} seconds before checking generate_interactions status again", 
                                 "generate_project_summary", request_id)
                        time.sleep(retry_interval)

                    generate_interactions_status = generate_interactions_completed
                else:
                    # If we can't track the process, we'll check the database for the most recent generate_interactions request
                    debug_log(f"No tracking ID found, checking most recent generate_interactions status", "generate_project_summary", request_id)
                    query = f"SELECT status FROM certaintimaster.master_ai_request WHERE id = '{generate_interactions_request_id}' AND service = 'generate_interactions'"
                    status_check, status_result = db.fetch_df(query, engine)

                    if status_check and isinstance(status_result, pd.DataFrame) and not status_result.empty:
                        current_status = status_result["status"].values[0]
                        debug_log(f"Current generate_interactions status: {current_status}", "generate_project_summary", request_id)
                        generate_interactions_status = (current_status == 'processed')
            else:
                error_log(400, f"Failed to call /generate_interactions API endpoint: {generate_interactions_response.text}", 
                         "generate_project_summary", request_id)
                generate_interactions_status = False
        except Exception as e:
            error_log(400, f"Exception occurred while calling /generate_interactions API endpoint: {str(e)}", 
                     "generate_project_summary", request_id)
            generate_interactions_status = False

        # Removed master_ai_request table update as it's handled by create_entry_for_queue_request in app.py
        generate_interactions_final_time = time.time() - generate_interactions_init_time
        debug_log(f"Skipping master_ai_request update for generate_interactions status as it's handled by app.py", "generate_project_summary", request_id)
        debug_log(f"generate_interactions_final_time: {generate_interactions_final_time}", "generate_project_summary", request_id)

        # Log completion of the entire process
        final_time = time.time() - init_time
        debug_log(f"generate_project_summary completed for project:{projectId} of company:{companyId} in {final_time} seconds", 
                 "generate_project_summary", request_id)

        # Prepare the return value
        # If old_information_exists is False, set retagging status to None to indicate it was skipped
        retagging_status = retag_information_status if old_information_exists else None

        return {
            'status': True, 
            'retagging': retagging_status, 
            'old_information_exists': old_information_exists,  # Include whether old information existed
            'ingestion': ingest_status, 
            'summarization': summary_status, 
            'rnd_calculate': rnd_calculate_status,
            'generate_interactions': generate_interactions_status
        }
    except Exception as e:
        error_log(400, f"Exception occurred in generate_project_summary: {str(e)}", "generate_project_summary", request_id)
        # Include old_information_exists in the error response if it was set
        if 'old_information_exists' in locals():
            return {
                'status': False, 
                'old_information_exists': old_information_exists,
                'reason': str(e)
            }
        else:
            return {'status': False, "reason": str(e)}

def ingest_project_information(projectId, companyId, request_id):
    """Function to ingest project information"""
    try:
        from src.utils.utils import fetch_ai_configuration
        # Initialize ingestion
        debug_log("function started","ingest_project_information",request_id)
        init_time=time.time()
        sources = {}
        status = None
        tdl = None
        notimesheetdata=False
        nointeractiondata=False
        nodocumentsdata=False
        nosurveysdata=False

        #get project information from projects
        debug_log(f"querying certaintimaster.projects for project {str(projectId)} project of company {str(companyId)}.","ingest_project_information", request_id)
        querry = "SELECT projectCode, projectName FROM certaintimaster.projects WHERE projectId = '{}' and companyId = '{}'".format(projectId,companyId)
        inti = time.time()
        project_status, project_df = db.fetch_df(querry, engine)
        debug_log(f"sql fetch time taken: {str(time.time()-inti)}","ingest_project_information",request_id)
        project_code=None
        project_name = None
        createdby = "system"
        if project_status and isinstance(project_df,pd.DataFrame) and (not project_df.empty):
            project_code = project_df["projectCode"].values[0]
            project_name = project_df["projectName"].values[0]


        #getting project data for a particular company from certaintimaster.timesheettasks
        debug_log(f"processing project: {str(projectId)} for company {str(companyId)}","ingest_project_information", request_id)
        debug_log(f"getting all records for project {str(projectId)} of company {str(companyId)} from certaintimaster.timesheettasks","ingest_project_information", request_id)
        querry = "SELECT * FROM certaintimaster.timesheettasks where projectId = '{}' and companyId = '{}' and aistatus = '{}'".format(projectId,companyId,"unprocessed")
        inti = time.time()
        status, tdl = db.fetch_df(querry, engine)
        debug_log(f"sql fetch time taken: {str(time.time()-inti)}","ingest_project_information",request_id)

        debug_log(f"tdl from query result: {str(tdl)}","ingest_project_information", request_id)
        #updating aistatus of timesheettasks records to processing
        if status and isinstance(tdl,pd.DataFrame) and (len(tdl["taskId"].values)>0):
            debug_log(f"updating aistatus field to processing for all fetched records for project {str(projectId)} of company {str(companyId)} from certaintimaster.timesheettasks","ingest_project_information", request_id)
            if len(tdl["taskId"].values)>1:
                querry = "UPDATE certaintimaster.timesheettasks SET aistatus = 'processing' WHERE taskId in {}".format(tuple(tdl["taskId"].values))
            elif len(tdl["taskId"].values)==1:
                querry = "UPDATE certaintimaster.timesheettasks SET aistatus = 'processing' WHERE taskId = '{}'".format(tdl["taskId"].values[0])
            else:
                querry = "UPDATE certaintimaster.timesheettasks SET aistatus = 'processing' WHERE taskId in {}".format(tuple(tdl["taskid"].values))
            inti = time.time()
            status, td2 = db.run_query(querry, engine)
            debug_log(f"sql run time taken: {str(time.time()-inti)}","ingest_project_information",request_id)

            distinct_timesheets = []
            timsheetids = tdl["timesheetId"].values
            for timesheetid in timsheetids:
                if timesheetid not in distinct_timesheets:
                    distinct_timesheets.append(timesheetid)
                    sources["timesheet"] = distinct_timesheets
        else:
            notimesheetdata=True
        #will add a query to get all data from interactions
        debug_log(f"getting all records for project {str(projectId)} of company {str(companyId)} from certaintimaster.master_interactions_qa","ingest_project_information", request_id)
        querry = "SELECT * FROM certaintimaster.master_interactions_qa where projectidentifier = '{}' and companyid ='{}' and aistatus = '{}' and answer IS NOT NULL".format(projectId,companyId,"unprocessed")
        inti = time.time()
        project_interactions_df_status, project_interactions_df = db.fetch_df(querry, engine)
        debug_log(f"sql fetch time taken: {str(time.time()-inti)}","ingest_project_information",request_id)

        #updating aistatus of master_interactions_qa records to processing
        if project_interactions_df_status and (len(project_interactions_df["id"].values)>0):
            debug_log(f"updating aistatus field to processing for all fetched records for project {str(projectId)} of company {str(companyId)} from certaintimaster.master_interactions_qa","ingest_project_information", request_id)
            if len(tuple(project_interactions_df["id"].values))>1:
                querry = "UPDATE certaintimaster.master_interactions_qa SET aistatus = 'processing' WHERE id in {}".format(tuple(project_interactions_df["id"].values))
            elif len(tuple(project_interactions_df["id"].values))==1:
                querry = "UPDATE certaintimaster.master_interactions_qa SET aistatus = 'processing' WHERE id = '{}'".format(project_interactions_df["id"].values[0])
            else:
                querry = "UPDATE certaintimaster.master_interactions_qa SET aistatus = 'processing' WHERE id in {}".format(tuple(project_interactions_df["id"].values))
            inti = time.time()
            status, td2 = db.run_query(querry, engine)
            debug_log(f"sql run time taken: {str(time.time()-inti)}","ingest_project_information",request_id)
            distinct_interactions = []
            interactionids = project_interactions_df["interactionsid"].values
            for interactionid in interactionids:
                if interactionid not in distinct_interactions:
                    distinct_interactions.append(interactionid)
                    sources["interaction"] = distinct_interactions
        else:
            nointeractiondata=True

        #getting project data for a particular project from certaintimaster.documents
        debug_log(f"processing project: {str(projectId)} for company {str(companyId)}","ingest_project_information", request_id)
        debug_log(f"getting all records for project {str(projectId)} of company {str(companyId)} from certaintimaster.documents","ingest_project_information", request_id)
        querry = "SELECT * FROM certaintimaster.documents where relatedTo = '{}' and relationId = '{}' and companyId = '{}' and aistatus = '{}'".format("projects",projectId,companyId,"unprocessed")
        inti = time.time()
        documents_dataframe_status, documents_dataframe = db.fetch_df(querry, engine)
        debug_log(f"sql fetch time taken: {str(time.time()-inti)}","ingest_project_information",request_id)
        debug_log(f"documents_dataframe from query result: {str(documents_dataframe)}","ingest_project_information", request_id)

        #updating aistatus of documents records to processing
        if documents_dataframe_status and isinstance(documents_dataframe,pd.DataFrame) and (len(documents_dataframe["documentId"].values)>0):
            debug_log(f"updating aistatus field to processing for all fetched records for project {str(projectId)} of company {str(companyId)} from certaintimaster.documents","ingest_project_information", request_id)
            if len(documents_dataframe["documentId"].values)>1:
                querry = "UPDATE certaintimaster.documents SET aistatus = 'processing' WHERE documentId in {}".format(tuple(documents_dataframe["documentId"].values))
            elif len(documents_dataframe["documentId"].values)==1:
                querry = "UPDATE certaintimaster.documents SET aistatus = 'processing' WHERE documentId = '{}'".format(documents_dataframe["documentId"].values[0])
            else:
                querry = "UPDATE certaintimaster.documents SET aistatus = 'processing' WHERE documentId in {}".format(tuple(documents_dataframe["documentId"].values))
            inti = time.time()
            status, td2 = db.run_query(querry, engine)
            debug_log(f"sql run time taken: {str(time.time()-inti)}","ingest_project_information",request_id)
            distinct_documents = []
            documentids = documents_dataframe["documentId"].values
            for documentid in documentids:
                if documentid not in distinct_documents:
                    distinct_documents.append(documentid)
                    sources["document"] = distinct_documents
        else:
            nodocumentsdata=True

        #getting project data for a particular project from certaintimaster.master_survey, certaintimaster.master_survey_answer and certaintimaster.system_survey_question
        debug_log(f"processing project: {str(projectId)} for company {str(companyId)}","ingest_project_information", request_id)
        debug_log(f"getting all records for project {str(projectId)} of company {str(companyId)} from certaintimaster.master_survey, certaintimaster.master_survey_answer and certaintimaster.system_survey_question","ingest_project_information", request_id)
        querry = "SELECT t1.id, t1.projectid, t1.companyid, t1.aistatus, t2.answer, t2.modifiedtime, t3.question FROM certaintimaster.master_survey t1 JOIN certaintimaster.master_survey_answer t2 ON t1.id = t2.surveyid JOIN certaintimaster.system_survey_question t3 ON t2.surveyquestionsid = t3.id where t1.projectid = '{}' and t1.companyid = '{}' and t1.aistatus = '{}';".format(projectId,companyId,"unprocessed")
        inti = time.time()
        survey_dataframe_status, survey_dataframe = db.fetch_df(querry, engine)
        debug_log(f"sql fetch time taken: {str(time.time()-inti)}","ingest_project_information",request_id)
        debug_log(f"survey_dataframe from query result: {str(survey_dataframe)}","ingest_project_information", request_id)

        #updating aistatus of survey records to processing
        if survey_dataframe_status and isinstance(survey_dataframe,pd.DataFrame) and (len(survey_dataframe["id"].values)>0):
            debug_log(f"updating aistatus field to processing for all fetched records for project {str(projectId)} of company {str(companyId)} from certaintimaster.master_survey, certaintimaster.master_survey_answer and certaintimaster.system_survey_question","ingest_project_information", request_id)
            if len(survey_dataframe["id"].values)>1:
                querry = "UPDATE certaintimaster.master_survey SET aistatus = 'processing' WHERE id in {}".format(tuple(survey_dataframe["id"].values))
            elif len(survey_dataframe["id"].values)==1:
                querry = "UPDATE certaintimaster.master_survey SET aistatus = 'processing' WHERE id = '{}'".format(survey_dataframe["id"].values[0])
            else:
                querry = "UPDATE certaintimaster.master_survey SET aistatus = 'processing' WHERE id in {}".format(tuple(survey_dataframe["id"].values))
            inti = time.time()
            status, td2 = db.run_query(querry, engine)
            debug_log(f"sql run time taken: {str(time.time()-inti)}","ingest_project_information",request_id)
            distinct_surveys = []
            surveyids = survey_dataframe["id"].values
            for surveyid in surveyids:
                if surveyid not in distinct_surveys:
                    distinct_surveys.append(surveyid)
                    sources["survey"] = distinct_surveys
        else:
            nosurveysdata=True

        timesheet_process_status = False
        interactions_process_status = False
        documents_process_status = False
        surveys_process_status = False

        if not notimesheetdata:
            timesheet_process_status = process_timesheet(projectId, companyId, copy.deepcopy(tdl), request_id)
        if not nointeractiondata:
            interactions_process_status = process_interactions(projectId, companyId, copy.deepcopy(project_interactions_df), request_id)
        if not nodocumentsdata:
            documents_process_status = process_blob_batch(projectId, companyId, copy.deepcopy(documents_dataframe), request_id)
        if not nosurveysdata:
            surveys_process_status = process_survey(projectId, companyId, copy.deepcopy(survey_dataframe), request_id)

        # timesheet status update to processed or inactive
        if status and isinstance(tdl,pd.DataFrame) and (len(tdl["taskId"].values)>0):
            debug_log(f"updating aistatus field to processing for all fetched records for project {str(projectId)} of company {str(companyId)} from certaintimaster.timesheettasks","ingest_project_information", request_id)
            if len(tdl["taskId"].values)>1:
                querry = "UPDATE certaintimaster.timesheettasks SET aistatus = '{}' WHERE taskId in {}".format("processed" if timesheet_process_status else "unprocessed",tuple(tdl["taskId"].values))
            elif len(tdl["taskId"].values)==1:
                querry = "UPDATE certaintimaster.timesheettasks SET aistatus = '{}' WHERE taskId = '{}'".format("processed" if timesheet_process_status else "unprocessed",tdl["taskId"].values[0])
            else:
                querry = "UPDATE certaintimaster.timesheettasks SET aistatus = '{}' WHERE taskId in {}".format("processed" if timesheet_process_status else "unprocessed",tuple(tdl["taskId"].values))
            inti = time.time()
            status, td2 = db.run_query(querry, engine)
            debug_log(f"sql run time taken: {str(time.time()-inti)}","ingest_project_information",request_id)
            if status:
                debug_log(f"updated timesheettasks for project:{projectId} with {timesheet_process_status} status.","ingest_project_information",request_id)
            else:
                debug_log(f"Unable to update timesheettasks for project:{projectId} with {timesheet_process_status} status.","ingest_project_information",request_id)

        # interactions status update to processed or inactive
        if project_interactions_df_status and (len(project_interactions_df["id"].values)>0):
            debug_log(f"updating aistatus field to processing for all fetched records for project {str(projectId)} of company {str(companyId)} from certaintimaster.master_interactions_qa","ingest_project_information", request_id)
            if len(tuple(project_interactions_df["id"].values))>1:
                querry = "UPDATE certaintimaster.master_interactions_qa SET aistatus = '{}' WHERE id in {}".format("processed" if interactions_process_status else "unprocessed",tuple(project_interactions_df["id"].values))
            elif len(tuple(project_interactions_df["id"].values))==1:
                querry = "UPDATE certaintimaster.master_interactions_qa SET aistatus = '{}' WHERE id = '{}'".format("processed" if interactions_process_status else "unprocessed",project_interactions_df["id"].values[0])
            else:
                querry = "UPDATE certaintimaster.master_interactions_qa SET aistatus = '{}' WHERE id in {}".format("processed" if interactions_process_status else "unprocessed",tuple(project_interactions_df["id"].values))
            inti = time.time()
            status, td2 = db.run_query(querry, engine)
            debug_log(f"sql run time taken: {str(time.time()-inti)}","ingest_project_information",request_id)

            if status:
                debug_log(f"updated master_interactions_qa for project:{projectId} with {interactions_process_status} status.","ingest_project_information",request_id)
            else:
                debug_log(f"Unable to update master_interactions_qa for project:{projectId} with {interactions_process_status} status.","ingest_project_information",request_id)

        # documents status update to processed or inactive
        if documents_dataframe_status and isinstance(documents_dataframe,pd.DataFrame) and (len(documents_dataframe["documentId"].values)>0):
            debug_log(f"updating aistatus field to processing for all fetched records for project {str(projectId)} of company {str(companyId)} from certaintimaster.documents","ingest_project_information", request_id)
            if len(documents_dataframe["documentId"].values)>1:
                querry = "UPDATE certaintimaster.documents SET aistatus = '{}' WHERE documentId in {}".format("processed" if documents_process_status else "unprocessed",tuple(documents_dataframe["documentId"].values))
            elif len(documents_dataframe["documentId"].values)==1:
                querry = "UPDATE certaintimaster.documents SET aistatus = '{}' WHERE documentId = '{}'".format("processed" if documents_process_status else "unprocessed",documents_dataframe["documentId"].values[0])
            else:
                querry = "UPDATE certaintimaster.documents SET aistatus = '{}' WHERE documentId in {}".format("processed" if documents_process_status else "unprocessed",tuple(documents_dataframe["documentId"].values))
            inti = time.time()
            status, td2 = db.run_query(querry, engine)
            debug_log(f"sql run time taken: {str(time.time()-inti)}","ingest_project_information",request_id)

            if status:
                debug_log(f"updated documents for project:{projectId} with {documents_dataframe_status} status.","ingest_project_information",request_id)
            else:
                debug_log(f"Unable to update documents for project:{projectId} with {documents_dataframe_status} status.","ingest_project_information",request_id)

        # surveys status update to processed or inactive
        if survey_dataframe_status and isinstance(survey_dataframe,pd.DataFrame) and (len(survey_dataframe["id"].values)>0):
            debug_log(f"updating aistatus field to processing for all fetched records for project {str(projectId)} of company {str(companyId)} from certaintimaster.master_survey, certaintimaster.master_survey_answer and certaintimaster.system_survey_question","ingest_project_information", request_id)
            if len(survey_dataframe["id"].values)>1:
                querry = "UPDATE certaintimaster.master_survey SET aistatus = '{}' WHERE id in {}".format("processed" if surveys_process_status else "unprocessed",tuple(survey_dataframe["id"].values))
            elif len(survey_dataframe["id"].values)==1:
                querry = "UPDATE certaintimaster.master_survey SET aistatus = '{}' WHERE id = '{}'".format("processed" if surveys_process_status else "unprocessed",survey_dataframe["id"].values[0])
            else:
                querry = "UPDATE certaintimaster.master_survey SET aistatus = '{}' WHERE id in {}".format("processed" if surveys_process_status else "unprocessed",tuple(survey_dataframe["id"].values))
            inti = time.time()
            status, td2 = db.run_query(querry, engine)
            debug_log(f"sql run time taken: {str(time.time()-inti)}","ingest_project_information",request_id)
            if status:
                debug_log(f"updated master_survey for project:{projectId} with {survey_dataframe_status} status.","ingest_project_information",request_id)
            else:
                debug_log(f"Unable to update master_survey for project:{projectId} with {survey_dataframe_status} status.","ingest_project_information",request_id)

        final_time = time.time() - init_time
        # Status update in master_ai_request is handled by handle_msg in tasks.py
        debug_log(f"final_time: {final_time}","ingest_project_information",request_id)

        debug_log(f"Ingestion function completed for project:{projectId} of company:{companyId}","ingest_project_information",request_id)
        return True
    except Exception as e:
        error_log(400,f"exception occured: {str(e)}","ingest_project_information",request_id)
        final_time = time.time() - init_time
        # Status update in master_ai_request is handled by handle_msg in tasks.py

def generate_company_summary(companyId, request_id):
    """
    Function to orchestrate the entire company processing pipeline by calling
    generate_project_summary for each project in the company.
    """
    try:
        from src.utils.utils import fetch_ai_configuration
        debug_log("function started", "generate_company_summary", request_id)
        init_time = time.time()

        # Validating source function parameters
        if companyId is None:
            return {'status': False, "reason": "companyId is None."}

        # Fetching all projects for a company from certaintimaster.projects
        debug_log(f"select all projects of company {str(companyId)} from certaintimaster.projects", 
                 "generate_company_summary", request_id)
        query = "SELECT * from certaintimaster.projects WHERE companyId = '{}'".format(companyId)
        status, projects_df = db.fetch_df(query, engine)
        debug_log(f"projects_df data fetched: {str(projects_df)}", "generate_company_summary", request_id)

        # Create a single entry in master_ai_request for the company
        company_request_id = str(uuid.uuid1())
        debug_log("adding record in master_ai_request for company-wide processing", "generate_company_summary", request_id)
        df = pd.DataFrame({ 
            "id": [company_request_id], 
            "service": ["company_summary"], 
            "requestId": [request_id], 
            "companyId": [companyId], 
            "projectId": ["all"], 
            "projectCode": [None], 
            "status": ['processing'], 
            "createdby": ["system"]
        }, columns=["id", "service", "requestId", "companyId", "projectId", "projectCode", "status", "createdby"])
        inti = time.time()
        df.to_sql("master_ai_request", engine, if_exists="append", index=False)
        debug_log(f"sql insert time taken: {str(time.time()-inti)}", "generate_company_summary", request_id)

        project_results = []

        if status and isinstance(projects_df, pd.DataFrame) and (not projects_df.empty):
            # Process each project by calling generate_project_summary API
            for index, row in projects_df.iterrows():
                projectId = row["projectId"]
                debug_log(f"Processing project: {projectId} of company: {companyId}", 
                         "generate_company_summary", request_id)
                try:
                    # Call /generate_project_summary API endpoint
                    try:
                        debug_log(f"Calling /generate_project_summary API endpoint for project:{projectId} and company:{companyId}", 
                                 "generate_company_summary", request_id)
                        openapi_schema_url = fetch_ai_configuration("openapi_schema_url", "string")
                        summary_url = f"{openapi_schema_url}/generate_project_summary"
                        summary_payload = {
                            "projectId": projectId,
                            "companyId": companyId,
                            "request_id": request_id
                        }
                        summary_response = requests.post(summary_url, json=summary_payload)

                        if summary_response.status_code == 200:
                            summary_response_data = summary_response.json()
                            debug_log(f"generate_project_summary API call initiated for project: {projectId} of company: {companyId}", 
                                     "generate_company_summary", request_id)

                            # Wait for the project summary process to complete
                            max_retries = 60  # Maximum number of retries (longer than for single project)
                            retry_interval = 30  # Seconds between retries (longer for company-wide processing)
                            project_completed = False

                            for attempt in range(max_retries):
                                # Query the database to check the status of the project summary request
                                status_query = f"""
                                    SELECT status FROM certaintimaster.master_ai_request 
                                    WHERE companyId = '{companyId}' AND projectId = '{projectId}' 
                                    AND service = 'generate_project_summary' 
                                    ORDER BY createdtime DESC LIMIT 1
                                """
                                status_check, status_result = db.fetch_df(status_query, engine)

                                if status_check and isinstance(status_result, pd.DataFrame) and not status_result.empty:
                                    current_status = status_result["status"].values[0]
                                    debug_log(f"Current status of project summary process for {projectId}: {current_status} (Attempt {attempt+1}/{max_retries})", 
                                             "generate_company_summary", request_id)

                                    if current_status == 'processed':
                                        project_completed = True
                                        debug_log(f"Project summary process completed successfully for project: {projectId}", 
                                                 "generate_company_summary", request_id)
                                        project_results.append({"projectId": projectId, "status": "success"})
                                        break
                                    elif current_status == 'exception':
                                        debug_log(f"Project summary process failed with exception for project: {projectId}", 
                                                 "generate_company_summary", request_id)
                                        project_results.append({"projectId": projectId, "status": "failed"})
                                        break

                                # Wait before checking again
                                debug_log(f"Waiting {retry_interval} seconds before checking project summary status again for project: {projectId}", 
                                         "generate_company_summary", request_id)
                                time.sleep(retry_interval)

                            if not project_completed:
                                debug_log(f"Project summary process timed out for project: {projectId}", 
                                         "generate_company_summary", request_id)
                                project_results.append({"projectId": projectId, "status": "timeout"})
                        else:
                            error_log(400, f"Failed to call /generate_project_summary API endpoint for project {projectId}: {summary_response.text}", 
                                     "generate_company_summary", request_id)
                            project_results.append({"projectId": projectId, "status": "api_error"})
                    except Exception as api_e:
                        error_log(400, f"Exception occurred while calling /generate_project_summary API endpoint for project {projectId}: {str(api_e)}", 
                                 "generate_company_summary", request_id)
                        project_results.append({"projectId": projectId, "status": "exception"})
                except Exception as project_e:
                    error_log(400, f"Error processing project {projectId}: {str(project_e)}", 
                             "generate_company_summary", request_id)
                    project_results.append({"projectId": projectId, "status": "error"})
                    # Continue with next project even if one fails
                    continue

            # Calculate success rate
            total_projects = len(project_results)
            successful_projects = sum(1 for result in project_results if result["status"] == "success")
            success_rate = (successful_projects / total_projects) if total_projects > 0 else 0

            # Update the company request status to processed
            final_time = time.time() - init_time
            debug_log(f"Company-wide processing completed. Success rate: {success_rate * 100:.2f}% ({successful_projects}/{total_projects})", 
                     "generate_company_summary", request_id)
            debug_log(f"updating record in master_ai_request with status processed", 
                     "generate_company_summary", request_id)

            query = """UPDATE certaintimaster.master_ai_request SET status = "processed", timetaken = '{}' WHERE id = '{}'""".format(
                float(final_time), company_request_id)
            inti = time.time()
            status, update_status = db.run_query(query, engine)
            debug_log(f"sql run time taken: {str(time.time()-inti)}", "generate_company_summary", request_id)
            debug_log(f"query resulted a status as {status}", "generate_company_summary", request_id)
        else:
            debug_log(f"no projects found for company: {companyId}", "generate_company_summary", request_id)
            # Update the company request status to processed (no projects to process)
            final_time = time.time() - init_time
            debug_log(f"updating record in master_ai_request with status processed", 
                     "generate_company_summary", request_id)
            query = """UPDATE certaintimaster.master_ai_request SET status = "processed", timetaken = '{}' WHERE id = '{}'""".format(
                float(final_time), company_request_id)
            inti = time.time()
            status, update_status = db.run_query(query, engine)
            debug_log(f"sql run time taken: {str(time.time()-inti)}", "generate_company_summary", request_id)
            debug_log(f"query resulted a status as {status}", "generate_company_summary", request_id)

        return {'status': True, 'project_results': project_results}
    except Exception as e:
        error_log(400, f"exception occurred in generate_company_summary: {str(e)}", 
                 "generate_company_summary", request_id)
        return {'status': False, "reason": str(e)}

# def ingest_company_information(companyId,request_id):
#     try:
#         from src.utils.utils import fetch_ai_configuration
#         debug_log("function started","ingest_company_information",request_id)
#         #validating source function parameters
#         if companyId==None:
#             return {'status':False, "reason":"companyId is None."}
#
#         #fetching all projects for a company from certaintimaster.projects
#         debug_log(f"select all projects of company {str(companyId)} from certaintimaster.projects","ingest_company_information", request_id)
#         querry = "SELECT * from certaintimaster.projects WHERE companyId = '{}'".format(companyId)
#         status, td2 = db.fetch_df(querry, engine)
#         debug_log(f"td2 data fetched: {str(td2)}","ingest_company_information", request_id)
#
#         # Create a single entry in master_ai_request for the company
#         company_request_id = str(uuid.uuid1())
#         debug_log("adding record in master_ai_request for company-wide processing","ingest_company_information",request_id)
#         df = pd.DataFrame({
#             "id": [company_request_id],
#             "service":["company_ingestion"],
#             "requestId":[request_id],
#             "companyId": [companyId],
#             "projectId": ["all"],
#             "projectCode": [None],
#             "status": ['processing'],
#             "createdby":["system"]
#         }, columns=["id", "service", "requestId", "companyId", "projectId", "projectCode", "status", "createdby"])
#         inti = time.time()
#         df.to_sql("master_ai_request", engine, if_exists="append", index=False)
#         debug_log(f"sql insert time taken: {str(time.time()-inti)}","ingest_company_information",request_id)
#
#         if status and isinstance(td2,pd.DataFrame) and (not td2.empty):
#             # Process each project but with skip_request_creation=True to avoid creating additional entries
#             for index, row in td2.iterrows():
#                 projectId = row["projectId"]
#                 debug_log(f"triggering ingest_project_information for project: {projectId} of company: {companyId}","ingest_company_information", request_id)
#                 try:
#                     # Call /rag_ingest API endpoint instead of direct function call
#                     try:
#                         debug_log(f"Calling /rag_ingest API endpoint for project:{projectId} and company:{companyId}",
#                                  "ingest_company_information", request_id)
#                         openapi_schema_url = fetch_ai_configuration("openapi_schema_url", "string")
#                         ingest_url = f"{openapi_schema_url}/rag_ingest"
#                         ingest_payload = {
#                             "projectId": projectId,
#                             "companyId": companyId,
#                             "request_id": request_id
#                         }
#                         ingest_response = requests.post(ingest_url, json=ingest_payload)
#
#                         if ingest_response.status_code == 200:
#                             ingest_response_data = ingest_response.json()
#                             debug_log(f"rag_ingest API call successful for project: {projectId} of company: {companyId}",
#                                      "ingest_company_information", request_id)
#                         else:
#                             error_log(400, f"Failed to call /rag_ingest API endpoint: {ingest_response.text}",
#                                      "ingest_company_information", request_id)
#                     except Exception as api_e:
#                         error_log(400, f"Exception occurred while calling /rag_ingest API endpoint for project {projectId}: {str(api_e)}",
#                                  "ingest_company_information", request_id)
#
#                     debug_log(f"rag_ingest API call completed for project: {projectId} of company: {companyId}",
#                              "ingest_company_information", request_id)
#                 except Exception as project_e:
#                     error_log(400, f"Error processing project {projectId}: {str(project_e)}", "ingest_company_information", request_id)
#                     # Continue with next project even if one fails
#                     continue
#
#             # Update the company request status to processed
#             final_time = time.time() - inti
#             debug_log(f"updating record in master_ai_request with status processed","ingest_company_information",request_id)
#             query = """UPDATE certaintimaster.master_ai_request SET status = "processed", timetaken = '{}' WHERE id = '{}'""".format(float(final_time), company_request_id)
#             inti = time.time()
#             status, update_status = db.run_query(query, engine)
#             debug_log(f"sql run time taken: {str(time.time()-inti)}","ingest_company_information",request_id)
#             debug_log(f"query resulted a status as {status} ","ingest_company_information",request_id)
#         else:
#             debug_log(f"no projects found for company: {companyId}","ingest_company_information", request_id)
#             # Update the company request status to processed (no projects to process)
#             final_time = time.time() - inti
#             debug_log(f"updating record in master_ai_request with status processed","ingest_company_information",request_id)
#             query = """UPDATE certaintimaster.master_ai_request SET status = "processed", timetaken = '{}' WHERE id = '{}'""".format(float(final_time), company_request_id)
#             inti = time.time()
#             status, update_status = db.run_query(query, engine)
#             debug_log(f"sql run time taken: {str(time.time()-inti)}","ingest_company_information",request_id)
#             debug_log(f"query resulted a status as {status} ","ingest_company_information",request_id)
#
#         return {'status': True}
#     except Exception as e:
#         error_log(400, f"exception occurred in ingest_company_information: {str(e)}", "ingest_company_information", request_id)
#         return {'status': False, "reason": str(e)}
