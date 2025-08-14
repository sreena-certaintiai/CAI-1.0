import copy
import os
import time
import uuid
from datetime import datetime
import re

import pandas as pd
from dotenv import load_dotenv

from src.chunking.chunking import chunk_text
from src.db.connect_db import (connect_with_sql, connect_with_vector_db,
                               fetch_df, get_or_create_collection, run_query, query_vector_db, add_vector_db)
from src.llm.llm import get_embedding, mistral_inference, request_mistral, llm_refine_summary
from src.logging.config_log import debug_log, error_log
from src.utils.db.utils import get_json
from src.utils.utils import get_html_summary

load_dotenv(override=True)

# get vector store client
vector_db_client_status, vector_db_client = connect_with_vector_db()

# get sql connection
sql_db_status, sql_db_engine = connect_with_sql()

# get primary vector collection
primary_vector_collection_status, primary_vector_collection = get_or_create_collection(vector_db_client, "primary")

# get secondary vector collection
secondary_vector_collection_status, secondary_vector_collection = get_or_create_collection(vector_db_client,
                                                                                           "secondary")


def clustering(project_id, company_id, request_id, skip_request_creation=False):
    try:
        debug_log("function started", "clustering", request_id)

        # setting intital time along wiht createdby as system
        init_time = time.time()
        createdby = "system"

        # querying projects table from certaintimaster
        debug_log(
            f"querying certaintimaster.projects for project {str(project_id)} project of company {str(company_id)}.",
            "clustering", request_id)
        querry = "SELECT * FROM certaintimaster.projects WHERE projectId = '{}' AND companyId = '{}'".format(project_id,
                                                                                                             company_id)
        inti = time.time()
        project_status, project_df = fetch_df(querry, sql_db_engine)
        debug_log(f"sql fetch time taken: {str(time.time() - inti)}", "clustering", request_id)

        # setting project_code and project_name
        project_code = None
        project_name = None
        if project_status and isinstance(project_df, pd.DataFrame) and (not project_df.empty):
            project_code = project_df["projectCode"].values[0]
            project_name = project_df["projectName"].values[0]

        clustering_request_id = str(uuid.uuid1())

        # creating an empty dictionary for clustered information
        latest_clustered_info = {}

        # fetching project_type
        project_type = "software development"

        # fetch latest information from sql

        primary_collection_vector_metadata_query = "select id, projectId, companyId, projectCode, document, document_id, `index`, data, createdat, updatedat, summary_tags, assessment_tags, used_flag, summarized_flag, relevant_flag, document_uploaded_date, document_type, character_length, collection, embedding_id from certaintimaster.master_ai_knowledge_base where projectId = '{}' and companyId = '{}' and used_flag = {} and collection = '{}'".format(
            project_id, company_id, False, "primary")

        latest_information = {"ids": [], "metadatas": [], "embeddings": [], "documents": []}

        inti = time.time()
        results_status, results_data = fetch_df(primary_collection_vector_metadata_query, sql_db_engine)
        debug_log(f"sql fetch time taken: {str(time.time() - inti)}", "clustering", request_id)

        # preprocessing results data to fetch latest clustered info
        if results_status and isinstance(results_data, pd.DataFrame) and not results_data.empty:
            vector_knowledge_base_records_ids = results_data['embedding_id'].dropna().unique().tolist()

            for i in range(len(vector_knowledge_base_records_ids)):
                latest_information["ids"].append(vector_knowledge_base_records_ids[i])
                latest_information["embeddings"].append([])
                metadatas = \
                results_data[results_data['embedding_id'] == vector_knowledge_base_records_ids[i]].to_dict('records')[0]
                latest_information["documents"].append(metadatas["data"])
                latest_information["metadatas"].append(metadatas)

        # latest_information = query_vector_db(request_id,primary_collection_vector_metadata_query)
        # latest_information = primary_vector_collection.get(
        #     include=["metadatas", "documents", "embeddings"],
        #     where={"$and": [{"projectId": {"$eq": project_id}}, {"companyId": {"$eq": company_id}}, {"used_flag": {"$eq": False}}]}, #to be changed
        # )

        # latest_information["metadatas"] = [{**entry, "used_flag":True} for entry in latest_information["metadatas"]]

        # update used_flag to true in sql
        if len(latest_information["ids"]) >= 1:
            if len(latest_information["ids"]) == 1:
                update_query = "update certaintimaster.master_ai_knowledge_base set used_flag = {} where embedding_id = '{}'".format(
                    True, latest_information["ids"])
            else:
                update_query = "update certaintimaster.master_ai_knowledge_base set used_flag = {} where embedding_id in {}".format(
                    True, tuple(latest_information["ids"]))
            init_time = time.time()
            update_status_text, update_status = run_query(update_query, sql_db_engine)
            debug_log(f"sql run time taken: {str(time.time() - inti)}", "clustering", request_id)

            # update_information = primary_vector_collection.update(
            #     ids=latest_information["ids"],
            #     metadatas=latest_information["metadatas"],
            # )
            # debug_log(f"update_information status: {update_information}","clustering",request_id)

        # new_chunk_ids = []
        # metadatas = []

        # grouping latest_information on basis of section
        for i in range(len(latest_information["ids"])):
            # new_chunk_ids.append(result)
            summaries = latest_information["metadatas"][i]["summary_tags"].split(",") if isinstance(
                latest_information["metadatas"][i]["summary_tags"], str) else []
            for summary in summaries:
                # metadatas.append(latest_information["metadatas"][i][j])
                latest_information["metadatas"][i]["used_flag"] = True
                if summary in latest_clustered_info.keys():
                    latest_clustered_info[summary].append(latest_information["metadatas"][i])
                else:
                    latest_clustered_info[summary] = [latest_information["metadatas"][i]]

        # fetching intent framework id for this project
        debug_log(
            f"querying certaintimaster.master_intent_framework_company for {project_type} project of company {str(company_id)}.",
            "clustering", request_id)
        querry = "SELECT intent_framework_id FROM certaintimaster.master_intent_framework_company where companyId = '{}' AND project_type ='{}' AND status = 'active'".format(
            company_id, project_type)
        inti = time.time()
        status, tdl = fetch_df(querry, sql_db_engine)
        debug_log(f"sql fetch time taken: {str(time.time() - inti)}", "clustering", request_id)
        if not (status and isinstance(tdl, pd.DataFrame) and (not tdl.empty)):
            debug_log(
                f"no records found for {project_type} project of company {str(company_id)} in certaintimaster.master_intent_framework_company",
                "clustering", request_id)
            debug_log(
                f"querying certaintimaster.master_intent_framework_company for {project_type} project of company default.",
                "clustering", request_id)
            querry = "SELECT intent_framework_id FROM certaintimaster.master_intent_framework_company where companyId = '{}' AND project_type ='{}' AND status = 'active'".format(
                "DEFAULT", project_type)
            inti = time.time()
            status, tdl = fetch_df(querry, sql_db_engine)
            debug_log(f"sql fetch time taken: {str(time.time() - inti)}", "clustering", request_id)

        intent_framework_id = tdl["intent_framework_id"].values[0]

        # get latest summary sections for this project having intent framework as fetched above
        debug_log(
            f"querying certaintimaster.master_project_ai_summary_sections for project {str(project_id)} project of company {str(company_id)}.",
            "clustering", request_id)
        querry = "SELECT * FROM certaintimaster.master_project_ai_summary_sections WHERE project_ai_summary_id = (SELECT id FROM certaintimaster.master_project_ai_summary WHERE projectId = '{}' AND companyId = '{}' AND intent_framework_id = '{}' AND status = '{}' LIMIT 1)".format(
            project_id, company_id, intent_framework_id, 'active')
        inti = time.time()
        old_summary_status, old_summary_sections = fetch_df(querry, sql_db_engine)
        debug_log(f"sql fetch time taken: {str(time.time() - inti)}", "clustering", request_id)

        # handling scenario latest summary not found
        if (old_summary_status == False) or (not (
                old_summary_status and isinstance(old_summary_sections, pd.DataFrame) and (
        not old_summary_sections.empty))):
            old_summary_status = False
            old_summary_sections = None


        # printing gathered data
        # debug_log(f"old_summary_sections: {old_summary_sections}","clustering",request_id)
        # debug_log(f"latest_clustered_info: {latest_clustered_info}","clustering",request_id)

        # calling summarize_cluster method to generate summary section by section
        update_status = "processed"
        if (len(latest_clustered_info) > 0) or (((isinstance(old_summary_sections,
                                                             pd.DataFrame) and old_summary_sections.empty) or ((
                                                                                                               not isinstance(
                                                                                                                       old_summary_sections,
                                                                                                                       pd.DataFrame)) and old_summary_sections == None)) and len(
                latest_clustered_info) == 0):
            status = summarize_cluster(old_summary_sections, latest_clustered_info, project_id, project_type,
                                       company_id, project_code, project_name, clustering_request_id, request_id,
                                       intent_framework_id)
            if status:
                update_status = "processed"
            else:
                update_status = "exception"

        final_time = time.time() - init_time


        return True if update_status == 'processed' else False
    except Exception as e:
        error_log(400, f"exception occured: {str(e)}", "clustering", request_id)

        final_time = time.time() - init_time


        # in case of section updating the metadata to
        # latest_information["metadatas"] = [{**entry, "used_flag":False} for entry in latest_information["metadatas"]]

        # if latest_information is none
        if len(latest_information["ids"]) > 0:
            # update used_flag in sql
            # update vector db with used_flag = True
            if len(latest_information["ids"]) == 1:
                update_query = "update certaintimaster.master_ai_knowledge_base set used_flag = {} where embedding_id = '{}'".format(
                    False, latest_information["ids"])
            else:
                update_query = "update certaintimaster.master_ai_knowledge_base set used_flag = {} where embedding_id in {}".format(
                    False, tuple(latest_information["ids"]))
            init_time = time.time()
            update_status_text, update_information = run_query(update_query, sql_db_engine)
            debug_log(f"sql run time taken: {str(time.time() - inti)}", "clustering", request_id)
            debug_log(f"update_information status: {update_information}", "clustering", request_id)

            # update_information = primary_vector_collection.update(
            #     ids=latest_information["ids"],
            #     metadatas=latest_information["metadatas"],
            # )

        return False


# used to do basic clean up ofn summary section content
import re


def format_section(text):
    pattern = r"""(?ix)
        ^\s*                                            # Optional leading spaces
        Here\s+(is|are)\s+the\s+refined
        (?:\s+and\s+summarized)?
        (?:\s+(content|Key\s+Takeaways))?
        (?:\s+in\s+bullet\s+points)?
        (?:,\s*under\s+\d+\s+words)?
        (?:,\s*and\s+without\s+sensitive\s+information)?
        (?:,\s*|\s+)? 
        (?:focusing\s+on|for|regarding)\s+.+?
        \s*:
    |
        ^\s*
        Here\s+(is|are)\s+the\s+refined
        (?:\s+and\s+summarized)?
        (?:\s+(content|Key\s+Takeaways))?
        (?:\s+in\s+bullet\s+points)?
        (?:,\s*under\s+\d+\s+words)?
        (?:,\s*and\s+without\s+sensitive\s+information)?
        (?:\s*(\w[\w\s\-&()]*?)\s+section)?    
        \s*:
    |
        ^\s*Key\s+Takeaways\s*:
    |
        ^\s*Here\s+(is|are)\s+the\s+[\w\s\-&()]+?\s+of\s+the\s+(project|solution|summary)\s*:
    """

    debug_log(f"Before formatting text: {text}", "format_section")

    lines = text.splitlines()
    cleaned_lines = [re.sub(pattern, "", line).strip() for line in lines]
    result = "\n".join(cleaned_lines).strip()

    debug_log(f"After formatting {result}", "format_section")
    return result


def summarize_cluster(old_information, new_information, project_id, project_type, company_id, project_code,
                      project_name, clustering_request_id, request_id, intent_framework_id):
    try:
        debug_log("function started", "summarize_cluster", request_id)
        # setting initial status for summary generation request
        # status = False

        # generating a summmary id
        summary_id = str(uuid.uuid1())

        # to be used in querying from master_intent
        tier_id = "Tier 1"

        # fetching summary sections using the intent_framework_id
        debug_log(
            f"intent_framework_id for {project_type} project for company {str(company_id)} is: {str(intent_framework_id)}",
            "summarize_cluster", request_id)
        debug_log(f"querying certaintimaster.master_intent for {intent_framework_id} {tier_id} questions",
                  "summarize_cluster", request_id)
        querry = "SELECT intent_sl_no, intent, intent_description FROM certaintimaster.master_intent where intent_framework_id = '{}' AND tier = '{}' AND status = 'active' AND to_ignore = {}".format(
            intent_framework_id, tier_id, False)
        inti = time.time()
        summary_tags_status, summary_tags = fetch_df(querry, sql_db_engine)
        debug_log(f"sql fetch time taken: {str(time.time() - inti)}", "summarize_cluster", request_id)

        # debug_log(f"{tier_id} intents for {project_type} project type is: {str(summary_tags)}","summarize_cluster", request_id)

        # create empty summary
        summary = {}

        # creating empty dataframes to populate for summary_sections and summary_sources to later populate the tables
        summary_sections_dataframe = pd.DataFrame(
            columns=["id", "project_ai_summary_id", "companyId", "projectId", "projectCode", "intent_framework_id",
                     "intent_id", "section", "summary", "status", "createdtime", "modifiedtime", "createdby"])
        summary_sources_dataframe = pd.DataFrame(
            columns=["id", "companyId", "projectId", "projectCode", "related_to", "related_to_id",
                     "project_ai_summary_id", "project_ai_summary_section_id", "createdtime", "modifiedtime",
                     "createdby"])

        # generate summary section content in a loop
        for summary_tag_dict in summary_tags.itertuples(index=False):
            summary_tag = summary_tag_dict.intent
            summary_tag_description = summary_tag_dict.intent_description
            summary_tag_lower = summary_tag.lower()
            summary_tag_id = summary_tag_dict.intent_sl_no

            sources = {}

            summary[summary_tag] = {}
            summary[summary_tag]["sources"] = {}
            summary[summary_tag]["summary_tag_ids"] = summary_tag_id
            summary[summary_tag]["old"] = True
            section_id = str(uuid.uuid1())
            summary[summary_tag]["section_id"] = section_id

            # conditional handling to generate summary on the bases on available new and old information
            if (not isinstance(old_information, pd.DataFrame)) or (
                    isinstance(old_information, pd.DataFrame) and old_information.empty):
                if (summary_tag not in new_information.keys()) and (summary_tag_lower not in new_information.keys()):
                    summary[summary_tag]["summary"] = "No information available"
                else:
                    [content, model, data, result, sources] = mistral_inference(summary_id, section_id, project_id,
                                                                                project_code, company_id, project_name,
                                                                                project_type,
                                                                                new_information[summary_tag_lower],
                                                                                summary_tag, summary_tag_description,
                                                                                request_id)
                    if content is not None and len(content) > 1:
                        # refine generated summary section
                        content = llm_refine_summary(project_type, summary_id, section_id, content, summary_tag,
                                                     summary_tag_description, project_id, company_id, project_code,
                                                     request_id)
                        content = format_section(content)
                        summary[summary_tag]["summary"] = content
                    else:
                        summary[summary_tag]["summary"] = "No information available"
                    summary[summary_tag]["sources"] = sources
                    summary[summary_tag]["old"] = False
            else:
                old_section_summary = old_information.loc[old_information['section'] == summary_tag, 'summary'].iloc[0]
                old_section_summary_section_id = \
                old_information.loc[old_information['section'] == summary_tag, 'id'].iloc[0]
                if (summary_tag in new_information.keys()) or (summary_tag_lower in new_information.keys()):
                    [content, model, data, result, sources] = mistral_inference(summary_id, section_id, project_id,
                                                                                project_code, company_id, project_name,
                                                                                project_type,
                                                                                new_information[summary_tag_lower],
                                                                                summary_tag, summary_tag_description,
                                                                                request_id,
                                                                                {"summary": old_section_summary,
                                                                                 "sectionid": old_section_summary_section_id})
                    if content is not None and len(content) > 1:
                        # refine generated summary section
                        content = llm_refine_summary(project_type, summary_id, section_id, content, summary_tag,
                                                     summary_tag_description, project_id, company_id, project_code,
                                                     request_id)
                        content = format_section(content)
                        summary[summary_tag]["summary"] = content
                    else:
                        summary[summary_tag]["summary"] = old_section_summary
                    sources["summary_section"] = [
                        old_information.loc[old_information['section'] == summary_tag, 'id'].iloc[0]]
                    summary[summary_tag]["sources"] = sources
                    summary[summary_tag]["old"] = False
                else:
                    summary[summary_tag]["summary"] = old_section_summary
                    sources["summary_section"] = [
                        old_information.loc[old_information['section'] == summary_tag, 'id'].iloc[0]]
                    summary[summary_tag]["sources"] = {
                        "summary_section": old_information.loc[old_information['section'] == summary_tag, 'id'].iloc[0]}

            created_at = pd.Timestamp.now()

            summary_section_row = {"id": section_id, "project_ai_summary_id": summary_id, "companyId": company_id,
                                   "projectId": project_id, "projectCode": project_code,
                                   "intent_framework_id": intent_framework_id, "intent_id": summary_tag_id,
                                   "section": summary_tag, "summary": summary[summary_tag]["summary"],
                                   "status": "active", "createdtime": created_at, "modifiedtime": created_at,
                                   "createdby": "system"}

            for source in sources.keys():
                summary_source_row = {"id": str(uuid.uuid1()), "companyId": company_id, "projectId": project_id,
                                      "projectCode": project_code, "related_to": source,
                                      "related_to_id": ",".join(sources[source]) if isinstance(sources[source],
                                                                                               list) else sources[
                                          source], "project_ai_summary_id": summary_id,
                                      "project_ai_summary_section_id": section_id, "createdtime": created_at,
                                      "modifiedtime": created_at, "createdby": "system"}
                summary_sources_dataframe.loc[len(summary_sources_dataframe)] = summary_source_row
                # summary_sources_dataframe= pd.concat(summary_sources_dataframe,pd.DataFrame([summary_source_row]), ignore_index=True)

            # summary_sections_dataframe = pd.concat(summary_sections_dataframe,pd.DataFrame([summary_section_row]), ignore_index=True)
            summary_sections_dataframe.loc[len(summary_sections_dataframe)] = summary_section_row

        created_at = pd.Timestamp.now()
        updated_at = pd.Timestamp.now()
        created_by = "system"

        summary_chunks = []
        # summary_section_ids = []

        # create list of summaries
        for st, std in summary.items():
            std_summary = std["summary"]
            if std_summary != "No information available":
                std_section_id = std["section_id"]
                summary_chunk_dict = {"id": std_section_id, "projectId": project_id, "companyId": company_id,
                                      "projectCode": project_code, "document": "summary_section",
                                      "document_id": std_section_id, "document_type": "section_summary",
                                      "data": std_summary}
                summary_chunks.append(summary_chunk_dict)
                # summary_section_ids.append(std["section_id"])

        # generate cummulative summary sections
        debug_log(f"querying certaintimaster.master_intent for {intent_framework_id} {tier_id} questions",
                  "summarize_cluster", request_id)
        querry = "SELECT intent_sl_no, intent, intent_description FROM certaintimaster.master_intent where intent_framework_id = '{}' AND tier = '{}' AND status = 'active' AND to_ignore = {}".format(
            intent_framework_id, tier_id, True)
        inti = time.time()
        cummulative_summary_tags_status, cummulative_summary_tags = fetch_df(querry, sql_db_engine)
        debug_log(f"sql fetch time taken: {str(time.time() - inti)}", "summarize_cluster", request_id)

        # generate cummulative summary sections
        for cummulative_summary_tag_dict in cummulative_summary_tags.itertuples(index=False):
            summary_tag = cummulative_summary_tag_dict.intent
            summary_tag_description = cummulative_summary_tag_dict.intent_description
            summary_tag_lower = summary_tag.lower()
            summary_tag_id = cummulative_summary_tag_dict.intent_sl_no

            sources = {}

            summary[summary_tag] = {}
            summary[summary_tag]["sources"] = {}
            summary[summary_tag]["summary_tag_ids"] = summary_tag_id
            summary[summary_tag]["old"] = True
            section_id = str(uuid.uuid1())
            summary[summary_tag]["section_id"] = section_id

            # adding summary section chunks to new_information
            if len(summary_chunks) >= 1:
                new_information[summary_tag_lower] = summary_chunks

            # generate section
            if (summary_tag not in new_information.keys()) and (summary_tag_lower not in new_information.keys()):
                summary[summary_tag]["summary"] = "No information available"
            else:
                [content, model, data, result, sources] = mistral_inference(summary_id, section_id, project_id,
                                                                            project_code, company_id, project_name,
                                                                            project_type,
                                                                            new_information[summary_tag_lower],
                                                                            summary_tag, summary_tag_description,
                                                                            request_id)
                debug_log(f"Type of 'content' variable after mistral_inference: {str(type(content))}",
                          "llm_refine_summary_result", request_id)
                if content is not None and len(content) > 1:
                    # refine generated summary section
                    content = llm_refine_summary(project_type, summary_id, section_id, content, summary_tag,
                                                 summary_tag_description, project_id, company_id, project_code,
                                                 request_id)
                    debug_log(f"Type of 'content' variable after llm_refine_summary: {str(type(content))}",
                              "llm_refine_summary_result", request_id)
                    content = format_section(content)
                    summary[summary_tag]["summary"] = content
                else:
                    summary[summary_tag]["summary"] = "No information available"
                summary[summary_tag]["sources"] = sources
                summary[summary_tag]["old"] = False

            # adding result in summary_section and summary_sources dataframe
            created_at = pd.Timestamp.now()

            summary_section_row = {"id": section_id, "project_ai_summary_id": summary_id, "companyId": company_id,
                                   "projectId": project_id, "projectCode": project_code,
                                   "intent_framework_id": intent_framework_id, "intent_id": summary_tag_id,
                                   "section": summary_tag, "summary": summary[summary_tag]["summary"],
                                   "status": "active", "createdtime": created_at, "modifiedtime": created_at,
                                   "createdby": "system"}

            for source in sources.keys():
                summary_source_row = {"id": str(uuid.uuid1()), "companyId": company_id, "projectId": project_id,
                                      "projectCode": project_code, "related_to": source,
                                      "related_to_id": ",".join(sources[source]) if isinstance(sources[source],
                                                                                               list) else sources[
                                          source], "project_ai_summary_id": summary_id,
                                      "project_ai_summary_section_id": section_id, "createdtime": created_at,
                                      "modifiedtime": created_at, "createdby": "system"}
                summary_sources_dataframe.loc[len(summary_sources_dataframe)] = summary_source_row
                # summary_sources_dataframe= pd.concat(summary_sources_dataframe,pd.DataFrame([summary_source_row]), ignore_index=True)

            # summary_sections_dataframe = pd.concat(summary_sections_dataframe,pd.DataFrame([summary_section_row]), ignore_index=True)
            summary_sections_dataframe.loc[len(summary_sections_dataframe)] = summary_section_row

        # Debug log the summary dictionary to check its contents
        debug_log(f"Summary dictionary before get_html_summary: {summary}", "summarize_cluster", request_id)

        # function to get summary in form of a html snippet
        html_summary = get_html_summary(project_name, summary, request_id, project_id, company_id)

        # Debug log the html_summary to check if it's empty
        debug_log(f"html_summary length: {len(html_summary) if html_summary else 0}", "summarize_cluster", request_id)

        # add to master_project_ai_summary sql table

        # adding a record for summary in master_project_ai_summary table
        debug_log("adding record in master_project_ai_summary", "summarize_cluster", request_id)
        df = pd.DataFrame({"id": [summary_id], "companyId": [company_id], "projectId": [project_id],
                           "intent_framework_id": [intent_framework_id], "projectCode": [project_code],
                           "summary": [html_summary], "status": ['active'], "createdtime": [created_at],
                           "modifiedtime": [updated_at], "createdby": [created_by]},
                          columns=["id", "companyId", "projectId", "projectCode", "intent_framework_id", "summary",
                                   "status", "createdtime", "modifiedtime", "createdby"])
        inti = time.time()
        df.to_sql("master_project_ai_summary", sql_db_engine, if_exists="append", index=False)
        debug_log(f"sql insert time taken: {str(time.time() - inti)}", "summarize_cluster", request_id)

        # update status to "inactive" in master_project_ai_summary
        debug_log(
            f"querying certaintimaster.master_project_ai_summary for summary_id:{summary_id} ,project_id: {project_id}, company_id:{company_id}",
            "summarize_cluster", request_id)
        querry = "UPDATE certaintimaster.master_project_ai_summary SET status = '{}' , modifiedtime = '{}' , modifiedby = '{}' where id <> '{}' and projectId = '{}' and companyId = '{}'".format(
            "inactive", updated_at, "system", summary_id, project_id, company_id)
        inti = time.time()
        update_master_project_ai_summary_status, update_master_project_ai_summary = run_query(querry, sql_db_engine)
        debug_log(f"sql run time taken: {str(time.time() - inti)}", "summarize_cluster", request_id)
        debug_log(f"update_master_project_ai_summary_status: {update_master_project_ai_summary_status}",
                  "summarize_cluster", request_id)

        # update status to "inactive" in master_project_ai_summary_sections
        debug_log(
            f"querying certaintimaster.master_project_ai_summary_sections for summary_id:{summary_id} ,project_id: {project_id}, company_id:{company_id}",
            "summarize_cluster", request_id)
        querry = "UPDATE certaintimaster.master_project_ai_summary_sections SET status = '{}' , modifiedtime = '{}' , modifiedby = '{}' where project_ai_summary_id <> '{}' and projectId = '{}' and companyId = '{}'".format(
            "inactive", updated_at, "system", summary_id, project_id, company_id)
        inti = time.time()
        update_master_project_ai_summary_sections_status, update_master_project_ai_summary_sections = run_query(querry,
                                                                                                                sql_db_engine)
        debug_log(f"sql run time taken: {str(time.time() - inti)}", "summarize_cluster", request_id)
        debug_log(
            f"update_master_project_ai_summary_sections_status: {update_master_project_ai_summary_sections_status}",
            "summarize_cluster", request_id)

        # adding records for summary sections in master_project_ai_summary_sections table
        debug_log("adding record in master_project_ai_summary_sections", "summarize_cluster", request_id)
        inti = time.time()
        summary_sections_dataframe.to_sql("master_project_ai_summary_sections", sql_db_engine, if_exists="append",
                                          index=False)
        debug_log(f"sql insert time taken: {str(time.time() - inti)}", "summarize_cluster", request_id)

        # adding records for summary sections in master_project_ai_summary_source table
        debug_log("adding record in master_project_ai_summary_source", "summarize_cluster", request_id)
        inti = time.time()
        summary_sources_dataframe.to_sql("master_project_ai_summary_source", sql_db_engine, if_exists="append",
                                         index=False)
        debug_log(f"sql insert time taken: {str(time.time() - inti)}", "summarize_cluster", request_id)

        #getting metadata for insertion into secondary vector collection
        from src.utils.utils import fetch_ai_configuration
        secondary_vector_db_metadata_path = fetch_ai_configuration("secondary_vector_collection_metadata",cast_type="string",default="./src/assets/templates/secondary_metadata.json")
        secondary_vector_db_metadata = get_json(secondary_vector_db_metadata_path,request_id)

        # add generated summary sections in secondary vector collection
        for summary_tag, summary_tag_content in summary.items():
            if summary_tag_content["old"]:
                continue
            text = summary_tag_content["summary"]
            debug_log(f"text: {text}", "summarize_cluster", request_id)
            section_id = summary_tag_content["section_id"]
            summary_tag_ids = summary_tag_content["summary_tag_ids"]
            if text is None or len(text) < 1:
                continue

            # splitting summary section intol list of chunks that fits in contest legth of embedding model
            chunks = chunk_text(text, request_id)
            # debug_log(f"chunks to append in summarize cluster: {chunks}","summarize_cluster",request_id)

            # iterating over each chunk and inserting into our vector database
            for i, text in enumerate(chunks):
                documents = []
                ids = []
                metadatas = []
                embeddings = []

                # get embeddings
                embedding_status, embedding = get_embedding(text, request_id)

                if embedding is None:
                    debug_log(f"skipping embedding because it is NONE.", "summarize_cluster", request_id)
                    continue

                ## Get the current datetime
                now = datetime.now()

                # Define the format you want for the datetime string
                datetime_format = '%Y-%m-%d %H:%M:%S'

                # Format the current datetime as a string
                current_datetime_string = now.strftime(datetime_format)

                # creating id
                id = str(uuid.uuid1())

                # create metadata
                metadata = copy.deepcopy(secondary_vector_db_metadata)

                # updating metadata on the basis of provided values
                metadata.update({"id": id, "projectId": project_id, "companyId": company_id, "chunk_ids": ",".join(
                    summary_tag_content["sources"]["primary_vector_chunks"]) if isinstance(
                    summary_tag_content["sources"]["primary_vector_chunks"], list) else "", "index": i, "data": text,
                                 "createdat": current_datetime_string, "updatedat": current_datetime_string,
                                 "summary_section_id": section_id, "summary_tags": ",".join([summary_tag]),
                                 "summary_tag_ids": ",".join([summary_tag_ids]) if isinstance(summary_tag_ids,
                                                                                              list) else str(
                                     summary_tag_ids), "latest_flag": True, "summary_id": summary_id,
                                 "character_length": len(text), "embedding_id": id})

                # for key,value in metadata.items():
                #     print(f"key {key} type: {type(value)}")
                # add to documents, metadatas, ids

                # creating key values for insertion into sql and vector db
                documents.append(text)
                ids.append(id)
                metadatas.append(metadata)
                embeddings.append(embedding)

                # insertion into sql and vector db
                inti = time.time()
                status = add_vector_db(ids, embeddings, metadatas, documents, "secondary", request_id)
                debug_log(f"status of vector db addition is: {status}", "summarize_cluster", request_id)
                debug_log(f"chroma add time taken: {str(time.time() - inti)}", "summarize_cluster", request_id)
                # debug_log("added to vector db","summarize_cluster",request_id)

                # secondary_vector_collection.add(ids=ids,embeddings=embeddings,metadatas=metadatas,documents=documents)
                # update krne hn iske alava jo bachi hn unko

        # changing request status to processing for master_ai_request to processed
        # debug_log("updating status of request in master_ai_request to processed","summarize_cluster", request_id)
        # querry = "UPDATE certaintimaster.master_ai_request SET status = 'processed' WHERE id = '{}'".format(clustering_request_id)
        # master_ai_request_update_status, master_ai_request_update = run_query(querry, sql_db_engine)
        # debug_log(f"updation query resulted in status {master_ai_request_update_status}","summarize_cluster", request_id)

        return True
    except Exception as e:
        error_log(400, f"exception occured: {str(e)}", "summarize_cluster", request_id)
        # raise e
        # changing request status to processing for master_ai_request to exception


        return False
