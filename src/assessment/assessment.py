import json
import math
import os
import time
import uuid

import pandas as pd
import requests
from dotenv import load_dotenv

import src.db.connect_db as db
from src.llm.llm import (assessment_qa, check_prompt_context,
                         get_document_type, llm_generate_interactions, get_response_json)
from src.logging.config_log import debug_log, error_log
from src.rnd_model.predict import predict_rnd
from src.utils.utils import convert_html_to_markdown

load_dotenv(override=True)

# Get SQL db engine
sql_db_status, sql_db_engine = db.connect_with_sql()

# Get Vector db client
vector_db_client_status, vector_db_client = db.connect_with_vector_db()

# get primary vector collection
primary_vector_collection_status, primary_vector_collection = db.get_or_create_collection(vector_db_client, "primary")

# get document descriptions (used in prompts for llm calls)
document_descriptions, document_descriptions_dict = get_document_type()


# Function to calculate qre score for a project using the hybrid approach
def calculate_rnd_potential_FZC(project_id, company_id, request_id, project_code=None):
    """
    Enhanced R&D potential calculation that can use either the traditional model or the new fuzzy logic
    based on configuration or project characteristics.
    """
    try:
        debug_log(f"function started", "calculate_rnd_potential_hybrid", request_id)
        init_time = time.time()

        # Determine which scoring method to use
        from src.utils.utils import fetch_ai_configuration
        use_fuzzy_logic = True

        if use_fuzzy_logic:
            # Use the new fuzzy logic scoring
            from src.rnd_model.predict_fl import fuzzy_score_stage
            result = fuzzy_score_stage(project_id, company_id, project_code, request_id)

            if result["status"]:
                rnd_score = result["final_qre"]
                # The fuzzy_score_stage function already creates assessment records
                # Just need to distribute the R&D potential
                if rnd_score:
                    response = distribute_project_rnd(project_id, company_id, request_id, result.get("assessment_id"))
            else:
                # If fuzzy logic fails, fall back to traditional method
                debug_log(f"Fuzzy logic scoring failed: {result.get('reason')}. Falling back to traditional method.", 
                          "calculate_rnd_potential_hybrid", request_id)
                return None
        else:
            # Use the traditional scoring method
            return None

        # The request status is updated in tasks.py after this function returns

        return True

    except Exception as e:
        error_log(400, f"exception occurred: {str(e)}", "calculate_rnd_potential_hybrid", request_id)
        # Error handling similar to current implementation
        return False

#
# # Function to calculate qre score for a project
# def calculate_rnd_potential(project_id, company_id, request_id, assessment_id=None, project_code=None, skip_request_creation=False):
#     """
#     Legacy function for backward compatibility.
#     Calls the new hybrid function.
#     """
#     return calculate_rnd_potential_FZC(project_id, company_id, request_id, assessment_id, project_code)


# Function to distribute the qre score calculated by ai to other relevant tables in the db for e.g. (teammembers, projectfinancialdaily)
def distribute_project_rnd(projectId, companyId, request_id, assessmentId):
    try:
        debug_log(f"function started for projectId: {projectId} of company: {companyId}", "distribute_project_rnd",
                  request_id)

        # get rnd_score from master_project_assessment
        debug_log(
            f"querying master_project_ai_assessment table for projectId: {projectId} of company: {companyId} id:{assessmentId}",
            "distribute_project_rnd", request_id)
        querry = "SELECT * from certaintimaster.master_project_ai_assessment WHERE id = '{}'".format(assessmentId)
        inti = time.time()
        status, tdl = db.fetch_df(querry, sql_db_engine)
        debug_log(f"sql fetch time taken: {str(time.time() - inti)}", "distribute_project_rnd", request_id)

        # get rnd_score from master_project_assessment
        if status and isinstance(tdl, pd.DataFrame) and (not tdl.empty) and (len(tdl["rd_score"].values) > 0):
            rnd_score = float(0)
            if tdl["rd_score"].values[0]:
                rnd_score = float(tdl["rd_score"].values[0])

            # get totalEfforts,totalCosts from projects
            debug_log(f"querying projects table for projectId: {projectId} of company: {companyId} id:{assessmentId}",
                      "distribute_project_rnd", request_id)
            querry = "SELECT * from certaintimaster.projects WHERE projectId = '{}' and companyId = '{}'".format(
                projectId, companyId)
            inti = time.time()
            projects_status, projects = db.fetch_df(querry, sql_db_engine)
            debug_log(f"sql fetch time taken: {str(time.time() - inti)}", "distribute_project_rnd", request_id)

            # setting default values for totalEfforts and totalCosts
            totalEfforts = float(0)
            totalCosts = float(0)

            # if project record exists
            if projects_status and isinstance(projects, pd.DataFrame) and (not projects.empty):
                if projects["totalEfforts"].values[0]:
                    totalEfforts = float(projects["totalEfforts"].values[0])
                if projects["totalCosts"].values[0]:
                    totalCosts = float(projects["totalCosts"].values[0])

                # calculating totalRnDEfforts on the basis of rnd_score
                totalRnDEfforts = totalEfforts * (float(rnd_score) / 100)

                # calculating totalRnDCosts on the basis of rnd_score
                totalRnDCosts = totalCosts * (float(rnd_score) / 100)

                # update totalRnDEfforts,totalRnDCosts in projects
                debug_log(f"updating projects table for projectId: {projectId} and company: {companyId}",
                          "distribute_project_rnd", request_id)
                querry = "UPDATE certaintimaster.projects SET totalRnDCosts = {} , totalRnDEfforts = {} WHERE projectId = '{}' and companyId = '{}'".format(
                    totalRnDCosts, totalRnDEfforts, projectId, companyId)
                inti = time.time()
                projects_status, projects = db.run_query(querry, sql_db_engine)
                debug_log(f"sql run time taken: {str(time.time() - inti)}", "distribute_project_rnd", request_id)

            # get taskTotalExpense from timesheettasks and updating the RnDExpense
            debug_log(
                f"querying timesheettasks table for projectId: {projectId} of company: {companyId} id:{assessmentId}",
                "distribute_project_rnd", request_id)
            querry = "SELECT * from certaintimaster.timesheettasks WHERE projectId = '{}' and companyId = '{}'".format(
                projectId, companyId)
            inti = time.time()
            timesheettasks_status, timesheettasks = db.fetch_df(querry, sql_db_engine)
            debug_log(f"sql fetch time taken: {str(time.time() - inti)}", "distribute_project_rnd", request_id)

            # if timesheettasks exists
            if timesheettasks_status and isinstance(timesheettasks, pd.DataFrame) and (not timesheettasks.empty):
                for index, row in timesheettasks.iterrows():
                    taskTotalExpense = float(0)
                    if row["taskTotalExpense"]:
                        taskTotalExpense = float(row["taskTotalExpense"])
                    RnDExpense = taskTotalExpense * (float(rnd_score) / 100)

                    # update taskTotalExpense in timesheettasks
                    debug_log(f"updating timesheettasks table for projectId: {projectId} of company: {companyId}",
                              "distribute_project_rnd", request_id)
                    querry = "UPDATE certaintimaster.timesheettasks SET RnDExpense = {} WHERE projectId = '{}' and companyId = '{}' and taskId = '{}'".format(
                        RnDExpense, projectId, companyId, row["taskId"])
                    inti = time.time()
                    timesheettasks_status, timesheettasks = db.run_query(querry, sql_db_engine)
                    debug_log(f"sql run time taken: {str(time.time() - inti)}", "distribute_project_rnd", request_id)

            # get TotalExpense from projectfinancialdaily
            debug_log(
                f"querying projectfinancialdaily table for projectId: {projectId} of company: {companyId} id:{assessmentId}",
                "distribute_project_rnd", request_id)
            querry = "SELECT * from certaintimaster.projectfinancialdaily WHERE projectId = '{}' and companyId = '{}'".format(
                projectId, companyId)
            inti = time.time()
            projectfinancialdaily_status, projectfinancialdaily = db.fetch_df(querry, sql_db_engine)
            debug_log(f"sql fetch time taken: {str(time.time() - inti)}", "distribute_project_rnd", request_id)

            # updating projectfinancialdaily record if it exists
            if projectfinancialdaily_status and isinstance(projectfinancialdaily, pd.DataFrame) and (
            not projectfinancialdaily.empty):
                TotalExpense = float(0)
                if projectfinancialdaily["TotalExpense"].values[0]:
                    TotalExpense = float(projectfinancialdaily["TotalExpense"].values[0])

                # calculating project rnd expense
                projectRnDExpense = TotalExpense * (float(rnd_score) / 100)

                # update projectRnDExpense in projectfinancialdaily
                debug_log(f"updating projectfinancialdaily table of projectId: {projectId} of company: {companyId}",
                          "distribute_project_rnd", request_id)
                querry = "UPDATE certaintimaster.projectfinancialdaily SET projectRnDExpense = {} WHERE projectId = '{}' and companyId = '{}'".format(
                    projectRnDExpense, projectId, companyId)
                inti = time.time()
                projectfinancialdaily_status, projectfinancialdaily = db.run_query(querry, sql_db_engine)
                debug_log(f"sql run time taken: {str(time.time() - inti)}", "distribute_project_rnd", request_id)

            # query projectId and companyId in in teammembers
            debug_log(f"querying teammembers table for projectId: {projectId} of company: {companyId}",
                      "distribute_project_rnd", request_id)
            querry = "SELECT * from certaintimaster.teammembers WHERE projectId = '{}' and companyId = '{}'".format(
                projectId, companyId)
            inti = time.time()
            team_members_status, team_members = db.fetch_df(querry, sql_db_engine)
            debug_log(f"sql fetch time taken: {str(time.time() - inti)}", "distribute_project_rnd", request_id)

            # updating teammembers data
            if team_members_status and isinstance(team_members, pd.DataFrame) and (not team_members.empty):
                for index, row in team_members.iterrows():
                    team_member_id = row["teamMemberId"]

                    # calculate rnd_hours = rnd_hours * rnd_score
                    debug_log(
                        f"calculating rnd_hours for teammemberId: {team_member_id} of projectId: {row['projectId']} and company: {row['companyId']}",
                        "distribute_project_rnd", request_id)
                    rnd_hours = 0
                    if row["totalHours"] and (not math.isnan(row["totalHours"])) and (row["totalHours"] is not None):
                        rnd_hours = row["totalHours"] * (rnd_score / 100)

                    # calculate rnd_expense = hourly_rate * rnd_hours
                    debug_log(
                        f"calculating rnd_expense for teammemberId: {team_member_id} of projectId: {row['projectId']} and company: {row['companyId']}",
                        "distribute_project_rnd", request_id)
                    rnd_expense = 0
                    if (not math.isnan(row["hourlyrate"])) and (row["hourlyrate"] is not None) and (
                            row["hourlyrate"] >= 0):
                        rnd_expense = rnd_hours * row["hourlyrate"]

                    # update rnd_hours and rnd_expense in teammembers
                    debug_log(
                        f"updating teammembers table for teamMemberid: {team_member_id} of projectId: {projectId} of company: {companyId}",
                        "distribute_project_rnd", request_id)
                    querry = "UPDATE certaintimaster.teammembers SET rndhours = {} , rndcost = {} WHERE projectId = '{}' and companyId = '{}' and teamMemberId = '{}'".format(
                        rnd_hours, rnd_expense, projectId, companyId, team_member_id)
                    inti = time.time()
                    team_members_status, team_members = db.run_query(querry, sql_db_engine)
                    debug_log(f"sql run time taken: {str(time.time() - inti)}", "distribute_project_rnd", request_id)
            else:
                debug_log(f"no teammember records exists for projectId: {projectId} of companyId: {companyId}",
                          "distribute_project_rnd", request_id)
                return {"status": True}
        else:
            debug_log(f"No active record exists for project: {projectId} of company: {companyId}",
                      "distribute_project_rnd", request_id)

            return {"status": True}

    except Exception as e:
        error_log(400, f"exception occured: {str(e)}", "distribute_project_rnd", request_id)
        return {"status": False}



# Function to generate interactions on basis of missed assessment questions and summary
def generate_interactions(companyId, projectId, request_id, assessment_id, project_code=None):
    try:
        debug_log("function started", "generate_interactions", request_id)

        interaction_status = True

        # get project_type for project
        project_type = "software development"

        # get summary from master_project_ai_summary
        debug_log(f"getting summary for companyId: {companyId} for project: {projectId} ",
                  "generate_interactions", request_id)
        querry = "SELECT * FROM certaintimaster.master_project_ai_summary WHERE projectId = '{}' AND companyId = '{}' ORDER BY createdtime DESC LIMIT 1".format(
            projectId, companyId)
        inti = time.time()
        summary_record_status, summary_record = db.fetch_df(querry, sql_db_engine)
        debug_log(f"sql fetch time taken: {str(time.time() - inti)}", "generate_interactions", request_id)

        # handling scenario if no summary found
        if summary_record_status == False or (not isinstance(summary_record, pd.DataFrame)) or len(
                summary_record['id'].values) <= 0:
            debug_log(f"no summary record found for project: {projectId}", "generate_interactions", request_id)
            return False

        summary = summary_record["summary"].values[0]
        if summary is None:
            summary = "No information exists for the project."

        # preprocessing summary - convert HTML to markdown
        summary = convert_html_to_markdown(summary)

        # getting list of assessment question ai was not able to answer due to lack of available information
        missing_questions = None

        # setting default interactions to handle scenario where no interaction recieved from llm
        default_interactions = [f"What are the main objectives of this project?",
                                "What is the timeline for the project, and are there any critical milestones?",
                                "What challenges or risks have been identified, and how are they being managed?",
                                "How will the success of the project be measured?",
                                "Who are the key stakeholders involved, and how are they contributing to the project?"]

        interactions, llm_prompt_interaction, llm_response_interaction = llm_generate_interactions(projectId, companyId,
                                                                                                   project_code,
                                                                                                   assessment_id,
                                                                                                   summary,
                                                                                                   missing_questions,
                                                                                                   project_type,
                                                                                                   request_id)

        if interactions is None or len(interactions) < 1:
            interaction_status = False
            interactions = default_interactions

        # inserting interactions questions in sql table
        for i, interaction in enumerate(interactions):
            if len(interaction) > 0 and i < 10:
                df = pd.DataFrame({"id": [str(uuid.uuid1())], "companyId": [companyId], "projectId": [projectId],
                                   "projectCode": [project_code], "project_ai_assessment_id": [assessment_id],
                                   "interaction": [interaction], "createdby": ["system"]},
                                  columns=["id", "companyId", "projectId", "projectCode", "project_ai_assessment_id",
                                           "interaction", "createdby"])
                inti = time.time()
                df.to_sql("master_project_ai_interaction", sql_db_engine, if_exists="append", index=False)
                debug_log(f"sql insert time taken: {str(time.time() - inti)}", "generate_interactions", request_id)

        # Trigger the interactions backend URL to make interactions visible in the UI
        try:
            from src.utils.utils import fetch_ai_configuration
            interactions_trigger_url = fetch_ai_configuration("interactions_trigger_url", cast_type="string", default="http://BE:8081/api/v1/assessment/generate-interactions")
            debug_log(f"triggering interactions url for project:{projectId} of company:{companyId}", "generate_interactions", request_id)
            requests.post(url=interactions_trigger_url, json={"projectid": projectId, "assessment_id": assessment_id})
        except Exception as e:
            debug_log(f"exception in calling interactions backend url: {str(e)}", "generate_interactions", request_id)
            interaction_status = False

        return interaction_status
    except Exception as e:
        error_log(400, f"exception occurred: {str(e)}", "generate_interactions", request_id)
        return False


# # Function to run assessment qna on project and calculate qre score
# # This function has been replaced by calculate_rnd_potential_hybrid and generate_interactions
# # It is kept for reference but is no longer used
# """ def assess_project(project_id, company_id, request_id, skip_request_creation=False):
#     """Main function to assess R&D potential of a project"""
#     try:
#         # Initialize assessment
#         debug_log(f"function started", "assess_project", request_id)
#         init_time = time.time()
#
#         # Create assessment IDs
#         assessment_id = str(uuid.uuid1())
#         assessment_request_id = str(uuid.uuid1())
#
#         # query and get project details
#         debug_log(f"querying projects table for projectId: {project_id} of company: {company_id}", "assess_project",
#                   request_id)
#         querry = "SELECT * from certaintimaster.projects WHERE projectId = '{}' and companyId = '{}'".format(project_id,
#                                                                                                              company_id)
#         inti = time.time()
#         projects_status, projects = db.fetch_df(querry, sql_db_engine)
#         debug_log(f"sql fetch time taken: {str(time.time() - inti)}", "assess_project", request_id)
#         project_code = None
#         if isinstance(projects, pd.DataFrame) and (not projects.empty):
#             project_code = projects["projectCode"].values[0]
#
#
#         # getting project_type
#         project_type = "software development"
#
#         # fetch tier 3 questions from master_intent
#         tier_id = "Tier 3"
#         debug_log(
#             f"querying certaintimaster.master_intent_framework_company for {project_type} project of company {str(company_id)}.",
#             "assess_project", request_id)
#         querry = "SELECT intent_framework_id FROM certaintimaster.master_intent_framework_company where companyId = '{}' AND project_type ='{}' AND status = 'active'".format(
#             company_id, project_type)
#         inti = time.time()
#         status, tdl = db.fetch_df(querry, sql_db_engine)
#         debug_log(f"sql fetch time taken: {str(time.time() - inti)}", "assess_project", request_id)
#         if not (status and isinstance(tdl, pd.DataFrame) and (not tdl.empty)):
#             debug_log(
#                 f"no records found for {project_type} project of company {str(company_id)} in certaintimaster.master_intent_framework_company",
#                 "assess_project", request_id)
#             debug_log(
#                 f"querying certaintimaster.master_intent_framework_company for {project_type} project of company default.",
#                 "assess_project", request_id)
#             querry = "SELECT intent_framework_id FROM certaintimaster.master_intent_framework_company where companyId = '{}' AND project_type ='{}' AND status = 'active'".format(
#                 "DEFAULT", project_type)
#             inti = time.time()
#             status, tdl = db.fetch_df(querry, sql_db_engine)
#             debug_log(f"sql fetch time taken: {str(time.time() - inti)}", "assess_project", request_id)
#         intent_framework_id = tdl["intent_framework_id"].values[0]
#
#         # querying master_intent for getting records of a tier master_intent_framework_id
#         debug_log(
#             f"intent_framework_id for {project_type} project for company {str(company_id)} is: {str(intent_framework_id)}",
#             "assess_project", request_id)
#         debug_log(f"querying certaintimaster.master_intent for {intent_framework_id} {tier_id} questions",
#                   "assess_project", request_id)
#         querry = "SELECT * FROM certaintimaster.master_intent where intent_framework_id = '{}' AND tier = '{}' AND status = 'active'".format(
#             intent_framework_id, tier_id)
#         inti = time.time()
#         assessment_tags_status, assessment_tags = db.fetch_df(querry, sql_db_engine)
#         debug_log(f"sql fetch time taken: {str(time.time() - inti)}", "assess_project", request_id)
#         debug_log(f"{tier_id} intents for {project_type} project type is: {str(assessment_tags)}", "assess_project",
#                   request_id)
#
#         # setting a variable for missing context
#         gloabal_missing_context = False
#
#         # creating an empty assessment record here
#         df = pd.DataFrame({"id": [assessment_id], "companyId": [company_id], "projectId": [project_id],
#                            "intent_framework_id": [intent_framework_id], "projectCode": [project_code],
#                            "assessment_date": [pd.Timestamp.now()], "rd_score": [0], "rd_potential": ["Low"],
#                            "status": ["processing"], "createdtime": [pd.Timestamp.now()], "createdby": ["system"]},
#                           columns=["id", "companyId", "projectId", "intent_framework_id", "projectCode",
#                                    "assessment_date", "rd_score", "rd_potential", "status", "createdtime", "createdby"])
#         inti = time.time()
#         df.to_sql("master_project_ai_assessment", sql_db_engine, if_exists="append", index=False)
#         debug_log(f"sql insert time taken: {str(time.time() - inti)}", "assess_project", request_id)
#
#         # replace chroma get query from here and look how primary_vector_chunks needs to be handles
#         primary_collection_vector_metadata_query = "select id, projectId, companyId, projectCode, document, document_id, `index`, data, createdat, updatedat, summary_tags, assessment_tags, used_flag, summarized_flag, relevant_flag, document_uploaded_date, document_type, character_length, collection, embedding_id from certaintimaster.master_ai_knowledge_base where projectId = '{}' and companyId = '{}' and collection = '{}'".format(
#             project_id, company_id, "primary")
#         primary_vector_chunks = {"ids": [], "metadatas": [], "embeddings": [], "documents": []}
#
#         # get embedding ids based on collection and query from sql
#         inti = time.time()
#         results_status, results_data = db.fetch_df(primary_collection_vector_metadata_query, sql_db_engine)
#         debug_log(f"sql fetch time taken: {str(time.time() - inti)}", "assess_project", request_id)
#
#         if results_status and isinstance(results_data, pd.DataFrame) and not results_data.empty:
#             vector_knowledge_base_records_ids = results_data['embedding_id'].dropna().unique().tolist()
#
#             for i in range(len(vector_knowledge_base_records_ids)):
#                 primary_vector_chunks["ids"].append(vector_knowledge_base_records_ids[i])
#                 primary_vector_chunks["embeddings"].append([])
#                 metadatas = \
#                 results_data[results_data['embedding_id'] == vector_knowledge_base_records_ids[i]].to_dict('records')[0]
#                 primary_vector_chunks["documents"].append(metadatas["data"])
#                 primary_vector_chunks["metadatas"].append(metadatas)
#
#         # primary_vector_chunks = db.query_vector_db(request_id,primary_collection_vector_metadata_query)
#         # primary_vector_chunks = primary_vector_collection.get(include=["metadatas", "documents", "embeddings"],
#         #                                                           where={"$and": [{"projectId": {"$eq": project_id}}, {"companyId": {"$eq": company_id}}]})
#
#         primary_metadata_chunks = {}
#         for i in range(len(primary_vector_chunks["ids"])):
#             assessment_tags_list = primary_vector_chunks["metadatas"][i]["assessment_tags"].split(",")
#             id = primary_vector_chunks["ids"][i]
#             metadata = primary_vector_chunks["metadatas"][i]
#             document = primary_vector_chunks["documents"][i]
#
#             for assessment_tag in assessment_tags_list:
#                 if assessment_tag not in primary_metadata_chunks.keys():
#                     primary_metadata_chunks[assessment_tag] = {"ids": [id], "metadatas": [metadata],
#                                                                "documents": [document]}
#                 else:
#                     primary_metadata_chunks[assessment_tag]["ids"].append(id)
#                     primary_metadata_chunks[assessment_tag]["metadatas"].append(metadata)
#                     primary_metadata_chunks[assessment_tag]["documents"].append(document)
#         debug_log(f"prepared primary_metadata_chunks", "assess_project", request_id)
#
#         # run a for loop over questions
#         for row in assessment_tags.itertuples(index=False):
#             assessment_tag = row.intent
#             assessment_tag_lower = assessment_tag.lower()
#
#             assessment_tag_description = row.intent_description
#             assessment_tag_description = assessment_tag_description.lower()
#
#             # query vector db and get the list of contexts matching question and projectId and companyId
#             if assessment_tag_lower in primary_metadata_chunks.keys():
#                 primary_vector_chunks = primary_metadata_chunks[assessment_tag_lower]
#             else:
#                 primary_vector_chunks = {"ids": [], "metadatas": [], "documents": []}
#
#             # accumulate the context in a paragraph till we reach a context length
#             context = ""
#             document_description = ""
#             document_types = []
#             documents = {}
#             for i in range(len(primary_vector_chunks["ids"])):
#                 document = primary_vector_chunks["metadatas"][i]["document"]
#                 document_id = primary_vector_chunks["metadatas"][i]["document_id"]
#                 document_type = primary_vector_chunks["metadatas"][i]["document_type"]
#                 document_type_lower = document_type.lower()
#                 chunk_id = primary_vector_chunks["ids"][i]
#                 content = primary_vector_chunks["documents"][i] + " source: " + document_type
#                 if document_type not in document_types:
#                     if document_type_lower in document_descriptions_dict.keys():
#                         document_description += document_type + ": " + document_descriptions_dict[
#                             document_type_lower] + "\n"
#                         document_types.append(document_type)
#                 assess_context = context + content + "\n"
#                 if (check_prompt_context(request_id, service="assessment",
#                                          **{"context": assess_context, "question": assessment_tag,
#                                             "description": assessment_tag_description,
#                                             "document_description": document_description})):
#                     context = context + content + "\n"
#                     if document not in documents.keys():
#                         documents[document] = {document_id: {"content": content, "primary_vector_chunks": chunk_id}}
#                     else:
#                         if document_id not in documents[document]:
#                             documents[document] = {document_id: {"content": content, "primary_vector_chunks": chunk_id}}
#                         else:
#                             documents[document][document_id]["content"] = documents[document][document_id][
#                                                                               "content"] + "\n" + content
#                             documents[document][document_id]["primary_vector_chunks"] = \
#                             documents[document][document_id]["primary_vector_chunks"] + ", " + chunk_id
#
#                             # if no information available update with missing information flag
#             missing_context = False
#             assessment_qa_id = str(uuid.uuid1())
#             question_score = 0
#
#             # handling scenario if context is None
#             if context is None:
#                 context = ""
#
#             # logic to get assessment question answered if context exists else the answer will be na
#             if len(context) > 1:
#                 status, answer = assessment_qa(project_id, company_id, project_code, assessment_id, assessment_tag,
#                                                assessment_tag_description, assessment_qa_id, context, request_id,
#                                                document_description=document_description)
#
#                 # load the response as a json and fetch the answer and rational behind the answer
#                 answer_json = get_response_json(answer, request_id)
#                 answer = answer_json.get("answer", None)
#                 reason = answer_json.get("reason", None)
#
#                 # handling scenario if context is None
#                 if answer is None:
#                     debug_log(f"got invalid json is assessment response as: {answer_json}", "assess_project",
#                               request_id)
#                     answer = ""
#
#                 # if answer exists then preprocess and get a final answer as yes, no or na
#                 if answer is not None or len(answer) > 1:
#                     lower_answer = answer.lower()
#                     lower_answer_array = lower_answer.split(" ")
#                     new_lower_answer_array = []
#                     for word in lower_answer_array:
#                         new_word = ""
#                         for ch in word:
#                             if ch in "abcdefghijklmnopqrstuvwxyz1234567890":
#                                 new_word = new_word + ch
#                         new_lower_answer_array.append(new_word)
#                     lower_answer_array = new_lower_answer_array
#
#                     debug_log(f"lower_answer_array is: {str(lower_answer_array)}", "assess_project", request_id)
#                     if "yes" in lower_answer_array:
#                         answer = "yes"
#                         question_score = row.yes_weight
#                     elif "no" in lower_answer_array:
#                         answer = "no"
#                         question_score = row.no_weight
#                     else:
#                         missing_context = True
#                         answer = "na"
#                 else:
#                     answer = "na"
#                     missing_context = True
#                     reason = "no information available"
#             else:
#                 missing_context = True
#                 answer = "na"
#                 reason = "no information available"
#
#             if missing_context and gloabal_missing_context == False:
#                 gloabal_missing_context = True
#
#             # save it in db along with llm logs
#             df = pd.DataFrame({"id": [assessment_qa_id], "companyId": [company_id], "projectId": [project_id],
#                                "intent_framework_id": [intent_framework_id], "projectCode": [project_code],
#                                "project_ai_assessment_id": [assessment_id], "intent_id": [row.id], "tier": [row.tier],
#                                "intent": [assessment_tag], "intent_response": [answer], "yes_weight": [row.yes_weight],
#                                "no_weight": [row.no_weight], "score": [question_score],
#                                "missing_info": [missing_context], "status": ["active"],
#                                "createdtime": [pd.Timestamp.now()], "createdby": ["system"],
#                                "reference": [json.dumps(documents)], "reason": [reason]},
#                               columns=["id", "companyId", "projectId", "intent_framework_id", "projectCode",
#                                        "project_ai_assessment_id", "intent_id", "tier", "intent", "intent_response",
#                                        "yes_weight", "no_weight", "score", "missing_info", "status", "createdtime",
#                                        "createdby", "reference", "reason"])
#             inti = time.time()
#             df.to_sql("master_project_assessment_details", sql_db_engine, if_exists="append", index=False)
#             debug_log(f"sql insert time taken: {str(time.time() - inti)}", "assess_project", request_id)
#
#         # rnd_potential_calculation
#         # Pass skip_request_creation=True to avoid creating another entry in master_ai_request
#         rnd_potential_status = calculate_rnd_potential_traditional(project_id, company_id, request_id, assessment_id=assessment_id,
#                                                        project_code=project_code, skip_request_creation=skip_request_creation)
#         debug_log(f"status of rnd calculation for assessment: {assessment_id} is {rnd_potential_status}",
#                   "assess_project", request_id)
#
#         # update it in the db
#         # query to update certaintimaster.master_project_ai_assessment with status as active
#         debug_log(f"updating project ai assessment with id: {str(assessment_id)}", "assess_project", request_id)
#         querry = "UPDATE certaintimaster.master_project_ai_assessment SET status = '{}', modifiedby = '{}' WHERE id = '{}'".format(
#             "active", "system", assessment_id)
#         inti = time.time()
#         status, td3 = db.run_query(querry, sql_db_engine)
#         debug_log(f"sql run time taken: {str(time.time() - inti)}", "assess_project", request_id)
#         debug_log(f"updation query resulted in status {status}", "assess_project", request_id)
#
#         # query to update certaintimaster.master_project_ai_assessment for all previous assessment of given project and company as inactive
#         debug_log(f"updating project ai assessment with id: {str(assessment_id)}", "assess_project", request_id)
#         querry = "UPDATE certaintimaster.master_project_ai_assessment SET status = '{}' WHERE id <> '{}' AND projectId = '{}' AND companyId = '{}'".format(
#             "inactive", assessment_id, project_id, company_id)
#         inti = time.time()
#         status, td4 = db.run_query(querry, sql_db_engine)
#         debug_log(f"sql run time taken: {str(time.time() - inti)}", "assess_project", request_id)
#         debug_log(f"updation query resulted in status {status}", "assess_project", request_id)
#
#         # query to update certaintimaster.master_project_assessment_details for all previous records for given project and company with status as inactive
#         debug_log(f"updating project assessment details with id: {str(assessment_id)}", "assess_project", request_id)
#         querry = "UPDATE certaintimaster.master_project_assessment_details SET status = '{}' WHERE project_ai_assessment_id <> '{}' AND projectId = '{}' AND companyId = '{}'".format(
#             "inactive", assessment_id, project_id, company_id)
#         inti = time.time()
#         status, td2 = db.run_query(querry, sql_db_engine)
#         debug_log(f"sql run time taken: {str(time.time() - inti)}", "assess_project", request_id)
#
#         response = True
#
#         # call generate interactions
#         if gloabal_missing_context:
#             # calling interactions trigger
#             # project_code
#             interactions_request_id = str(uuid.uuid1())
#
#             # Only create a record in master_ai_request if skip_request_creation is False
#             if not skip_request_creation:
#                 # create a record for request in master_ai_request
#                 debug_log("adding record in master_ai_request", "assess_project", request_id)
#                 df = pd.DataFrame({"id": [interactions_request_id], "service": ["interactions"], "requestId": [request_id],
#                                 "companyId": [company_id], "projectId": [project_id], "projectCode": [project_code],
#                                 "status": ['processing'], "createdby": ["system"]},
#                                 columns=["id", "service", "requestId", "companyId", "projectId", "projectCode", "status",
#                                         "createdby"])
#                 inti = time.time()
#                 df.to_sql("master_ai_request", sql_db_engine, if_exists="append", index=False)
#                 debug_log(f"sql insert time taken: {str(time.time() - inti)}", "assess_project", request_id)
#             else:
#                 debug_log("Skipping interactions request creation in master_ai_request as skip_request_creation is True", "assess_project", request_id)
#
#             interactions_init_time = time.time()
#             interactions_status = generate_interactions(company_id, project_id, request_id, assessment_id, project_code)
#             debug_log(f"interactions_status: {interactions_status}", "access_project", request_id)
#
#             # updating record in master_ai_request with status
#             interactions_status = "processed" if interactions_status else "exception"
#
#             # debug_log(f"response when generating interactions for project: {project_id} and company: {company_id}: {str(response)}","assess_project",request_id)
#             debug_log(f"triggering interactions url for project:{project_id} of company:{company_id}", "assess_project",
#                       request_id)
#             try:
#
#                 from src.utils.utils import fetch_ai_configuration
#                 interactions_trigger_url = fetch_ai_configuration("interactions_trigger_url",cast_type="string",default="http://BE:8081/api/v1/assessment/generate-interactions")
#                 requests.post(url=interactions_trigger_url,json={"projectid":project_id, "assessment_id":assessment_id})
#             except Exception as e:
#                 debug_log(f"exception in calling interactions backend url: {str(e)}", "assess_project", request_id)
#                 interactions_status = "exception"
#
#             interactions_final_time = time.time() - interactions_init_time
#             debug_log(f"updating record in master_ai_request with status: {interactions_status}", "assess_project",
#                       request_id)
#             debug_log(f"final_time: {interactions_final_time}", "assess_project", request_id)
#             query = """UPDATE certaintimaster.master_ai_request SET status = '{}' , timetaken = '{}' WHERE id = '{}'""".format(
#                 interactions_status, float(interactions_final_time), interactions_request_id)
#             inti = time.time()
#             status, update_satus = db.run_query(query, sql_db_engine)
#             debug_log(f"sql run time taken: {str(time.time() - inti)}", "assess_project", request_id)
#             debug_log(f"query resulted a status as {status} ", "assess_project", request_id)
#
#         final_time = time.time() - init_time
#         # updating record in master_ai_request with status
#         request_status = "processed" if response else "exception"
#         debug_log(f"updating record in master_ai_request with status: {request_status}", "assess_project", request_id)
#         debug_log(f"final_time: {final_time}", "assess_project", request_id)
#         query = """UPDATE certaintimaster.master_ai_request SET status = '{}' , timetaken = '{}' WHERE id = '{}'""".format(
#             request_status, float(final_time), assessment_request_id)
#         inti = time.time()
#         status, update_satus = db.run_query(query, sql_db_engine)
#         debug_log(f"sql run time taken: {str(time.time() - inti)}", "assess_project", request_id)
#         debug_log(f"query resulted a status as {status} ", "assess_project", request_id)
#
#         debug_log(f"function completed for assessment with id {assessment_id} ", "assess_project", request_id)
#
#         return True
#     except Exception as e:
#         error_log(400, f"exception occured: {str(e)}", "assess_project", request_id)
#
#         final_time = time.time() - init_time
#         # updating record in master_ai_request with status
#         request_status = "exception"
#         debug_log(f"updating record in master_ai_request with status: {request_status}", "assess_project", request_id)
#         debug_log(f"final_time: {final_time}", "assess_project", request_id)
#         query = """UPDATE certaintimaster.master_ai_request SET status = '{}' , timetaken = '{}' WHERE id = '{}'""".format(
#             request_status, float(final_time), assessment_request_id)
#         inti = time.time()
#         status, update_satus = db.run_query(query, sql_db_engine)
#         debug_log(f"sql run time taken: {str(time.time() - inti)}", "assess_project", request_id)
#         debug_log(f"query resulted a status as {status} ", "assess_project", request_id)
#
#         return False
#
#
# # Function to calculate qre score for a project using the traditional method
# def calculate_rnd_potential_traditional(project_id, company_id, request_id, assessment_id=None, project_code=None, qre_gen_request_id=None):
#     """
#     Traditional R&D potential calculation using the decision tree model.
#     Extracted from the original calculate_rnd_potential function.
#     """
#     try:
#         debug_log(f"function started", "calculate_rnd_potential_traditional", request_id)
#         # setting intitial time for login whole process time
#         init_time = time.time()
#
#         # setting intent framework id and qre_gen_request_id if not provided
#         intent_framework_id = None
#         if qre_gen_request_id is None:
#             qre_gen_request_id = str(uuid.uuid1())
#             # create a record for request in master_ai_request
#             debug_log("adding record in master_ai_request", "calculate_rnd_potential_traditional", request_id)
#             df = pd.DataFrame({"id": [qre_gen_request_id], "service": ["rnd_calculation"], "requestId": [request_id],
#                             "companyId": [company_id], "projectId": [project_id], "projectCode": [project_code],
#                             "status": ['processing'], "createdby": ["system"]},
#                             columns=["id", "service", "requestId", "companyId", "projectId", "projectCode", "status",
#                                     "createdby"])
#             inti = time.time()
#             df.to_sql("master_ai_request", sql_db_engine, if_exists="append", index=False)
#             debug_log(f"sql insert time taken: {str(time.time() - inti)}", "calculate_rnd_potential_traditional", request_id)
#
#         # if assessment_id is None:
#         # get assessment_id from sql table
#         debug_log(f"selecting project ai assessment for project with id: {str(project_id)}", "calculate_rnd_potential_traditional",
#                   request_id)
#         if assessment_id is None:
#             querry = "SELECT * from certaintimaster.master_project_ai_assessment WHERE status = '{}' and projectId = '{}' and companyId = '{}'".format(
#                 "active", project_id, company_id)
#         else:
#             querry = "SELECT * from certaintimaster.master_project_ai_assessment WHERE id = '{}'".format(assessment_id)
#         inti = time.time()
#         assessment_record_status, assessment_record = db.fetch_df(querry, sql_db_engine)
#         debug_log(f"sql run time taken: {str(time.time() - inti)}", "calculate_rnd_potential_traditional", request_id)
#         debug_log(f"selection query resulted in status {assessment_record_status}", "calculate_rnd_potential_traditional",
#                   request_id)
#
#         # handling assessment id based on fetched assessment record
#         if assessment_record_status and isinstance(assessment_record, pd.DataFrame) and not assessment_record.empty:
#             assessment_id = assessment_record["id"].values[-1]
#             intent_framework_id = assessment_record["intent_framework_id"].values[-1]
#         else:
#             assessment_id = None
#
#         # handling scenario if no assessment present
#         if assessment_id is None or intent_framework_id is None:
#             debug_log(f"No active assessment found for project: {project_id}", "calculate_rnd_potential_traditional", request_id)
#             final_time = time.time() - init_time
#
#             # updating record in master_ai_request with status
#             request_status = "no assessment"
#             debug_log(f"updating record in master_ai_request with status: {request_status}", "calculate_rnd_potential_traditional",
#                       request_id)
#             debug_log(f"final_time: {final_time}", "calculate_rnd_potential_traditional", request_id)
#             query = """UPDATE certaintimaster.master_ai_request SET status = '{}' , timetaken = '{}' WHERE id = '{}'""".format(
#                 request_status, float(final_time), qre_gen_request_id)
#             inti = time.time()
#             status, update_satus = db.run_query(query, sql_db_engine)
#             debug_log(f"sql run time taken: {str(time.time() - inti)}", "calculate_rnd_potential_traditional", request_id)
#             debug_log(f"query resulted a status as {status} ", "calculate_rnd_potential_traditional", request_id)
#
#             return True
#
#         # Get new rnd_score using the regression model
#         rnd_score = predict_rnd(project_id, company_id, assessment_id, intent_framework_id, request_id)
#
#         # get potential
#         # rnd_score = min(max(rnd_score,0),100)
#         rnd_potential = ""
#         if rnd_score:
#             if rnd_score >= 70:
#                 rnd_potential = "High"
#             elif rnd_score >= 20:
#                 rnd_potential = "Medium"
#             else:
#                 rnd_potential = "Low"
#
#         # update it in the db
#         # query to update certaintimaster.master_project_ai_assessment with rnd_score and rnd_potential
#         debug_log(f"updating project ai assessment with id: {str(assessment_id)}", "calculate_rnd_potential_traditional",
#                   request_id)
#         if rnd_score is None:
#             querry = "UPDATE certaintimaster.master_project_ai_assessment SET rd_score = NULL, rd_potential = '{}', modifiedby = '{}' WHERE id = '{}'".format(
#                 rnd_potential, "system", assessment_id)
#         else:
#             querry = "UPDATE certaintimaster.master_project_ai_assessment SET rd_score = {}, rd_potential = '{}', modifiedby = '{}' WHERE id = '{}'".format(
#                 rnd_score, rnd_potential, "system", assessment_id)
#         inti = time.time()
#         status, td3 = db.run_query(querry, sql_db_engine)
#         debug_log(f"sql run time taken: {str(time.time() - inti)}", "calculate_rnd_potential_traditional", request_id)
#         debug_log(f"updation query resulted in status {status}", "calculate_rnd_potential_traditional", request_id)
#
#         # calling function to distribute rnd potential
#         if rnd_score:
#             response = distribute_project_rnd(project_id, company_id, request_id, assessment_id)
#             debug_log(f"response for distribute_project_rnd for assessment {assessment_id} is: {response}",
#                       "calculate_rnd_potential_traditional", request_id)
#
#         final_time = time.time() - init_time
#         # updating record in master_ai_request with status
#         request_status = "processed"
#         debug_log(f"updating record in master_ai_request with status: {request_status}", "calculate_rnd_potential_traditional",
#                   request_id)
#         query = """UPDATE certaintimaster.master_ai_request SET status = '{}' , timetaken = '{}' WHERE id = '{}'""".format(
#             request_status, float(final_time), qre_gen_request_id)
#         inti = time.time()
#         status, update_satus = db.run_query(query, sql_db_engine)
#         debug_log(f"sql run time taken: {str(time.time() - inti)}", "calculate_rnd_potential_traditional", request_id)
#         debug_log(f"query resulted a status as {status} ", "calculate_rnd_potential_traditional", request_id)
#
#         return True
#     except Exception as e:
#         error_log(400, f"exception occured: {str(e)}", "calculate_rnd_potential_traditional", request_id)
#
#         final_time = time.time() - init_time
#
#         # updating record in master_ai_request with status
#         request_status = "exception"
#         debug_log(f"updating record in master_ai_request with status: {request_status}", "calculate_rnd_potential_traditional",
#                   request_id)
#         query = """UPDATE certaintimaster.master_ai_request SET status = '{}' , timetaken = '{}' WHERE id = '{}'""".format(
#             request_status, float(final_time), qre_gen_request_id)
#         inti = time.time()
#         status, update_satus = db.run_query(query, sql_db_engine)
#         debug_log(f"sql run time taken: {str(time.time() - inti)}", "calculate_rnd_potential_traditional", request_id)
#         debug_log(f"query resulted a status as {status} ", "calculate_rnd_potential_traditional", request_id)
#
#         return False
