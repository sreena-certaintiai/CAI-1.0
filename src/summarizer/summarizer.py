import os
from src.logging.config_log import debug_log, error_log
import src.llm.llm as llm
from dotenv import load_dotenv
import copy
import pandas as pd
import json
import src.db.connect_db as db
import uuid
import time


# Db Object Creation
status, engine = db.connect_with_sql()


# call to log summarization calls to sql database
def log_summary(summary_id, section_id, projectid, companyid, projectcode, document, documentid, content, summary,
                prompt, response, model, time_taken, iteration, request_id):
    try:
        debug_log("function started", "log_summary", request_id)
        # "id","llm_model","projectId","companyId","project_ai_summary_id","project_ai_summary_section_id","documentid","document","raw_text","iteration","llm_prompt","summary","response","timetaken","character_count","createdby"
        df = pd.DataFrame({"id": [str(uuid.uuid1())], "llm_model": [str(model) if model != None else ""],
                           "projectId": [str(projectid) if projectid != None else ""],
                           "companyId": [str(companyid) if companyid != None else ""],
                           "project_ai_summary_id": [str(summary_id) if summary_id != None else ""],
                           "project_ai_summary_section_id": [str(section_id) if section_id != None else ""],
                           "documentid": [documentid if documentid != None else ""],
                           "document": [document if document != None else ""],
                           "raw_text": [str(content) if content != None else ""],
                           "iteration": [float(iteration) if iteration != None else float(0)],
                           "llm_prompt": [json.dumps({"prompt": str(prompt if prompt is not None else "")})],
                           "summary": [summary if summary != None else ""],
                           "response": [json.dumps({"prompt": str(response)})], "timetaken": [time_taken],
                           "character_count": [len(summary) if summary != None else ""], "createdby": ["system"]},
                          columns=["id", "llm_model", "projectId", "companyId", "project_ai_summary_id",
                                   "project_ai_summary_section_id", "documentid", "document", "raw_text", "iteration",
                                   "llm_prompt", "summary", "response", "timetaken", "character_count", "createdby"])
        inti = time.time()
        df.to_sql("master_project_summarizer_logs", engine, if_exists="append", index=False)
        debug_log(f"sql insert time taken: {str(time.time() - inti)}", "log_summary", request_id)
    except Exception as e:
        error_log(400, f"exception occured: {str(e)}", "log_summary", request_id)


# wrapper function over mistral_summarize method, it seems unecessary
def summarize(summary_id, section_id, projectid, projectcode, companyid, projecttype, document, documentid, content,
              request_id, iteration, document_description=None):
    try:
        debug_log("function started","summarize",request_id)
        from src.utils.utils import fetch_ai_configuration
        #setting variable to some default values
        context_max_length = fetch_ai_configuration("llm_context_max_length", cast_type="int", default=2000)
        summarized_data = ""
        llm_response_status = False
        llm_time_taken = None
        other_time = None

        # call llm
        if len(content) > 0 and len(content) <= context_max_length:
            # debug_log(f"calling summarize for content: {str(content)}","summarize",request_id)
            start_time = time.time()
            [summarized_data, model, data, response, llm_response_status, llm_time_taken, other_time, prompt,
             temperature, max_seq_len] = llm.mistral_summarize(projecttype, content, request_id,
                                                               document_description=document_description)
            time_taken = float(time.time() - start_time)
            log_summary(summary_id, section_id, projectid, companyid, projectcode, document, documentid, content,
                        summarized_data, data, response, model, time_taken, iteration, request_id)
            status = llm.log_llm_call("summary", f"{summary_id}, {section_id}", projectid, companyid, projectcode,
                                      summarized_data, len(summarized_data) if summarized_data != None else None,
                                      model, data["prompt"] if isinstance(data, dict) else "",
                                      float(data["temperature"]) if isinstance(data, dict) else float(0),
                                      float(data["max_new_tokens"]) if isinstance(data, dict) else float(0),
                                      len(data["prompt"]) if isinstance(data, dict) else None,
                                      llm_response_status, llm_time_taken, other_time, request_id)
            # debug_log(f"llm call saved status: {status}","summarize",request_id)
            if summarized_data == None:
                summarized_data = ""
        else:
            # debug_log(f"content length was invalid: {len(content)}","summarize",request_id)
            return ""
        return summarized_data
    except Exception as e:
        error_log(400, f"exception occured: {str(e)}", "summarize", request_id)
        return summarized_data
