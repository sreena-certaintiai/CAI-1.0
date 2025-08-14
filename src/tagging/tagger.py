# This python file is responsible for tagging given chunk along with embedding
import os
from dotenv import load_dotenv
import pandas as pd
from src.logging.config_log import success_log, debug_log, error_log
from src.utils.db.utils import get_json
from src.utils.utils import fetch_ai_configuration
from src.llm.llm import request_mistral, get_embedding, preprocess_text
import uuid
import time
from src.db.connect_db import connect_with_vector_db, get_or_create_collection, connect_with_sql, fetch_df, run_query, \
    query_vector_db
from datetime import datetime

load_dotenv(override=True)

# get sql db engine
sql_engine_status, sql_engine = connect_with_sql()
debug_log(f"sql_engine_status: {sql_engine_status}", "tagger")

# get vector store client with retry logic and fallback
from src.utils.db.utils import get_vector_db_client
vector_db_client_status, vector_db_client = get_vector_db_client()

# get tags vector collection
primary_collection_vector_db_status, primary_collection_vector_db = get_or_create_collection(vector_db_client,
                                                                                             "primary")

# get ai knowledge base collection
ai_knowledge_base_status, ai_knowledge_base = get_or_create_collection(vector_db_client, "ai_knowledge_base")


# initialize tags vector collection
def initialize_tags_in_vector_db(request_id):
    try:
        debug_log("function started", "initialize_tags_in_vector_db")

        # Check if vector database client is available
        if not vector_db_client_status or vector_db_client is None:
            error_log(400, "Vector database client is not available", "initialize_tags_in_vector_db", request_id)
            return False

        # Check if collections are available
        if not primary_collection_vector_db_status or not ai_knowledge_base_status:
            error_log(400, "Vector database collections are not available", "initialize_tags_in_vector_db", request_id)
            return False

        tagger_metadata_path = fetch_ai_configuration("tagger_vector_collection_metadata")
        if not tagger_metadata_path:
            error_log(400, "Failed to fetch tagger_vector_collection_metadata configuration", "initialize_tags_in_vector_db", request_id)
            return False

        # get json template of tagger metadata
        tagger_metadata = get_json(tagger_metadata_path, request_id)
        if not tagger_metadata:
            error_log(400, f"Failed to load JSON from {tagger_metadata_path}", "initialize_tags_in_vector_db", request_id)
            return False

        intent_framework_id = None

        debug_log(f"querying all certaintimaster.master_intent_frameworks.", "initialize_tags_in_vector_db", request_id)
        querry = "select id, project_type from certaintimaster.master_intent_framework where status = 'active'"
        inti = time.time()
        status, tdl = fetch_df(querry, sql_engine)
        debug_log(f"sql fetch time taken: {str(time.time() - inti)}", "initialize_tags_in_vector_db", request_id)

        if not (tdl is not None and isinstance(tdl, pd.DataFrame) and not tdl.empty):
            error_log(400, "No active intent frameworks found in database", "initialize_tags_in_vector_db", request_id)
            return False

        for index, row in tdl.iterrows():
            intent_framework_id = row.id
            project_type = row.project_type
            # get json of summary tags
            tier_id = "Tier 1"

            # querying master_intent for getting records of a tier master_intent_framework_id
            debug_log(f"intent_framework_id for {project_type} project is: {str(intent_framework_id)}",
                      "initialize_tags_in_vector_db", request_id)
            debug_log(f"querying certaintimaster.master_intent for {intent_framework_id} {tier_id} questions",
                      "initialize_tags_in_vector_db", request_id)
            querry = "SELECT embedding_id, intent_sl_no, intent, intent_description, text FROM certaintimaster.master_intent where intent_framework_id = '{}' AND tier = '{}' AND status = 'active'".format(
                intent_framework_id, tier_id)
            inti = time.time()
            summary_tags_status, summary_tags = fetch_df(querry, sql_engine)
            debug_log(f"sql fetch time taken: {str(time.time() - inti)}", "initialize_tags_in_vector_db", request_id)

            debug_log(f"{tier_id} intents for {project_type} project type is: {str(summary_tags)}",
                      "initialize_tags_in_vector_db", request_id)

            for index, row in summary_tags.iterrows():
                summary_tag = row.intent
                summary_tag_description = row.intent_description
                summary_tag_id = row.intent_sl_no
                summary_tags_embedding_id = row.embedding_id
                summary_embeddding_text = row.text
                summary_embeddding_text = summary_embeddding_text.replace("'", "").lower()
                summary_tag_lower = summary_tag.lower() if summary_tag != None else ""
                summary_tag_description_lower = summary_tag_description.lower() if summary_tag_description != None else ""

                # fetch embedding_id from master_intent
                if summary_tags_embedding_id:
                    # replace chroma get query from here
                    # count = len(tags_vector_collection.get(where={"$and": [
                    #     {"tag": {"$eq": "summary"}},
                    #     {"project_type": {"$eq": project_type}},
                    #     {"tag_id": {"$eq": summary_tag_id}},
                    #     {"intent_framework_id": {"$eq": intent_framework_id}}
                    #     ]})["documents"])
                    print(
                        f"ai_knowledge_base.get(ids = [summary_tags_embedding_id]: {ai_knowledge_base.get(ids=[summary_tags_embedding_id])}")
                    count = len(ai_knowledge_base.get(ids=[summary_tags_embedding_id])["ids"])
                else:
                    count = 0

                if count > 0:
                    debug_log(f"tag {summary_tag_id} already exists with count {count}", 'initialize_tags_in_vector_db',
                              request_id)
                    continue

                text = f"{summary_tag_lower.replace("'", '')} {summary_embeddding_text.replace("'", '')}"
                text = preprocess_text(text, request_id)

                # create embedding
                embedding_status, embedding = get_embedding(text, request_id)

                if embedding is None:
                    debug_log(f"skipping embedding because it is NONE", "initialize_tags_in_vector_db", request_id)
                    continue

                # load metadata of tagger
                # tagger_vector_db_metadata = copy.deepcopy(tagger_metadata)

                # update metadata
                embedding_id = str(uuid.uuid1())
                # current_datetime_string = get_current_datetime_string(request_id)
                # tagger_vector_db_metadata.update({"id": id, "tag": "summary", "text": text, "project_type": project_type, "intent_framework_id": intent_framework_id, "tag_id":summary_tag_id, "tag_category": summary_tag_lower,
                #                                   "tag_text": summary_tag_description_lower, "createdat": current_datetime_string, "updatedat": current_datetime_string})

                # replace with chroma db insert embedding and metadata in sql
                # store it in vector db
                inti = time.time()
                ai_knowledge_base.add(ids=[embedding_id], embeddings=[embedding], documents=[text],
                                      metadatas=[{"id": embedding_id}])
                debug_log(f"chroma add time taken: {str(time.time() - inti)}", "initialize_tags_in_vector_db",
                          request_id)

                inti = time.time()
                query = "update certaintimaster.master_intent set tag = '{}', text = '{}', embedding_id = '{}' where intent_framework_id = '{}' AND tier = '{}' AND status = 'active' AND intent_sl_no = '{}'".format(
                    "summary", text, embedding_id, intent_framework_id, tier_id, summary_tag_id)
                summary_tag_update_status, summary_tag_update_status_text = run_query(query, sql_engine)
                print(f"summary_tag_update_status: {summary_tag_update_status}")
                print(f"summary_tag_update_status_text: {summary_tag_update_status_text}")
                debug_log(f"sql run time taken: {str(time.time() - inti)}", "initialize_tags_in_vector_db", request_id)
            debug_log("added summary tags to vector db", "initialize_tags_in_vector_db", request_id)

            # get json of assessment tags
            tier_id = "Tier 3"

            # querying master_intent for getting records of a tier master_intent_framework_id
            debug_log(f"intent_framework_id for {project_type} project is: {str(intent_framework_id)}",
                      "initialize_tags_in_vector_db", request_id)
            debug_log(f"querying certaintimaster.master_intent for {intent_framework_id} {tier_id} questions",
                      "initialize_tags_in_vector_db", request_id)
            querry = "SELECT embedding_id, intent_sl_no, intent, intent_description FROM certaintimaster.master_intent where intent_framework_id = '{}' AND tier = '{}' AND status = 'active'".format(
                intent_framework_id, tier_id)
            inti = time.time()
            assessment_tags_status, assessment_tags = fetch_df(querry, sql_engine)
            debug_log(f"sql fetch time taken: {str(time.time() - inti)}", "initialize_tags_in_vector_db", request_id)

            debug_log(f"{tier_id} intents for {project_type} project type is: {str(assessment_tags)}",
                      "initialize_tags_in_vector_db", request_id)

            for index, row in assessment_tags.iterrows():
                assessment_tag = row.intent
                assessment_tag_description = row.intent_description
                assessment_tag_id = row.intent_sl_no
                assessment_tag_embedding_id = row.embedding_id
                assessment_tag_lower = assessment_tag.lower() if assessment_tag != None else ""
                assessment_tag_description_lower = assessment_tag_description.lower() if assessment_tag_description != None else ""

                # replace chroma get query from here
                if assessment_tag_embedding_id:
                    # count = len(tags_vector_collection.get(where={"$and": [
                    #     {"tag": {"$eq": "assessment"}},
                    #     {"project_type": {"$eq": project_type}},
                    #     {"tag_id": {"$eq": assessment_tag_id}},
                    #     {"intent_framework_id": {"$eq": intent_framework_id}}
                    #     ]})["documents"])
                    print(
                        f"ai_knowledge_base.get(ids = [assessment_tag_embedding_id]): {ai_knowledge_base.get(ids=[assessment_tag_embedding_id])}")
                    count = len(ai_knowledge_base.get(ids=[assessment_tag_embedding_id])["ids"])
                else:
                    count = 0

                if count > 0:
                    debug_log(f"tag {assessment_tag_id} already exists with count {count}",
                              'initialize_tags_in_vector_db', request_id)
                    continue

                text = f"{assessment_tag_lower.replace("'", '')} {assessment_tag_description_lower.replace("'", '')}"
                text = preprocess_text(text, request_id)

                # create embedding
                embedding_status, embedding = get_embedding(text, request_id)

                if embedding is None:
                    debug_log(f"skipping embedding because it is NONE", "initialize_tags_in_vector_db", request_id)
                    continue

                # load metadata of tagger
                # tagger_vector_db_metadata = copy.deepcopy(tagger_metadata)

                # update metadata
                embedding_id = str(uuid.uuid1())

                inti = time.time()
                ai_knowledge_base.add(ids=[embedding_id], embeddings=[embedding], documents=[text],
                                      metadatas=[{"id": embedding_id}])
                debug_log(f"chroma add time taken: {str(time.time() - inti)}", "initialize_tags_in_vector_db",
                          request_id)

                inti = time.time()
                query = "update certaintimaster.master_intent set tag = '{}', text = '{}', embedding_id = '{}' where intent_framework_id = '{}' AND tier = '{}' AND status = 'active' AND intent_sl_no = '{}'".format(
                    "assessment", text, embedding_id, intent_framework_id, tier_id, assessment_tag_id)
                assessment_tag_update_status_text, assessment_tag_update_status_text = run_query(query, sql_engine)

                print(f"assessment_tag_update_status_text: {assessment_tag_update_status_text}")
                print(f"assessment_tag_update_status_text: {assessment_tag_update_status_text}")

                debug_log(f"sql run time taken: {str(time.time() - inti)}", "initialize_tags_in_vector_db", request_id)

                # current_datetime_string = get_current_datetime_string(request_id)
                # tagger_vector_db_metadata.update({"id": id, "tag": "assessment", "text": text, "project_type": project_type, "intent_framework_id": intent_framework_id, "tag_id":assessment_tag_id, "tag_category": assessment_tag_lower,
                #                                   "tag_text": assessment_tag_description_lower, "createdat": current_datetime_string, "updatedat": current_datetime_string})

                # #replace with chroma db insert embedding and metadata in sql
                # #store it in vector db
                # inti = time.time()
                # tags_vector_collection.add(ids=[id],embeddings=[embedding],documents=[text],metadatas=[tagger_vector_db_metadata])
                # debug_log(f"chroma add time taken: {str(time.time() - inti)}","initialize_tags_in_vector_db",request_id)
            debug_log("added assessment tags to vector db", "initialize_tags_in_vector_db", request_id)

        return True
    except Exception as e:
        error_log(400, f"Exception occurred during framework initialization: {str(e)}", "initialize_tags_in_vector_db", request_id)

        # Try to provide more specific error information based on the exception type
        if "connection" in str(e).lower() or "timeout" in str(e).lower() or "refused" in str(e).lower():
            error_log(400, "Vector database connection issue detected. Please check if ChromaDB is running and accessible.", 
                     "initialize_tags_in_vector_db", request_id)
        elif "sql" in str(e).lower() or "database" in str(e).lower() or "query" in str(e).lower():
            error_log(400, "SQL database issue detected. Please check database connection and schema.", 
                     "initialize_tags_in_vector_db", request_id)
        elif "file" in str(e).lower() or "json" in str(e).lower() or "path" in str(e).lower():
            error_log(400, "File or configuration issue detected. Please check if all required files and configurations exist.", 
                     "initialize_tags_in_vector_db", request_id)

        # Log stack trace for detailed debugging
        import traceback
        error_log(400, f"Stack trace: {traceback.format_exc()}", "initialize_tags_in_vector_db", request_id)

        return False


def tag_category(embedding, collection, request_id, company_id, project_type="software development",
                 intent_framework_id=None):
    try:
        debug_log("function_started", "tag_cateogry", request_id)
        minimum_similarity_score = fetch_ai_configuration("minimum_similarity_score")
        minimum_top_documents = fetch_ai_configuration("minimum_top_documents", "int")
        if minimum_similarity_score:
            minimum_similarity_score = (float(1) - (float(minimum_similarity_score) / float(100)))

        debug_log(f"Inside collection: {collection}", "tag_category")

        # fetching intent_framework_id
        if intent_framework_id is None:
            debug_log(
                f"querying certaintimaster.master_intent_framework_company for {project_type} project of company {str(company_id)}.",
                "initialize_tags_in_vector_db", request_id)
            querry = "SELECT intent_framework_id FROM certaintimaster.master_intent_framework_company where companyId = '{}' AND project_type ='{}' AND status = 'active'".format(
                company_id, project_type)
            inti = time.time()
            status, tdl = fetch_df(querry, sql_engine)
            debug_log(f"sql fetch time taken: {str(time.time() - inti)}", "initialize_tags_in_vector_db", request_id)

            if not (status and isinstance(tdl, pd.DataFrame) and (not tdl.empty)):
                debug_log(
                    f"no records found for {project_type} project of company {str(company_id)} in certaintimaster.master_intent_framework_company",
                    "initialize_tags_in_vector_db", request_id)
                debug_log(
                    f"querying certaintimaster.master_intent_framework_company for {project_type} project of company default.",
                    "initialize_tags_in_vector_db", request_id)
                querry = "SELECT intent_framework_id FROM certaintimaster.master_intent_framework_company where companyId = '{}' AND project_type ='{}' AND status = 'active'".format(
                    "DEFAULT", project_type)
                inti = time.time()
                status, tdl = fetch_df(querry, sql_engine)
                debug_log(f"sql fetch time taken: {str(time.time() - inti)}", "initialize_tags_in_vector_db",
                          request_id)

            if status and isinstance(tdl, pd.DataFrame) and not tdl.empty:
                intent_framework_id = tdl["intent_framework_id"].values[0]

        if intent_framework_id == None:
            debug_log(f"no intent_framework_id found for company_id: {company_id}", "tag_category", request_id)
            return None

            # creating empty list
        tags = {"summary_tags": [], "assessment_tags": []}
        if collection == "primary":
            # logic to find list of matching summary categories along with similarity scores
            summary_tags_retrieval = []
            assessment_tags_retrieval = []

            # relace with function that fetched embedding ids with specified metadata and then find similarity scores of all chunks
            # filter by ids only
            # query the given embedding on summary_tags metadata filter
            inti = time.time()
            tags_vector_collection_query = "select LOWER(intent) AS tag_category, embedding_id from certaintimaster.master_intent where intent_framework_id = '{}' and tag = '{}' and status = '{}' and to_ignore <> {}".format(
                intent_framework_id, "summary", "active", True)
            tags_vector_collection_query_embedding = embedding

            summary_tags = query_vector_db(request_id, tags_vector_collection_query,
                                           query_embedding=tags_vector_collection_query_embedding)
            # summary_tags = tags_vector_collection.query(
            #     query_embeddings=embedding,
            #     where={"$and": [{"tag": {"$eq": "summary"}},{"project_type": {"$eq": project_type}},{"intent_framework_id": {"$eq": intent_framework_id}}]},
            # )
            debug_log(f"summary_tags: {summary_tags['ids']}", "tag_category",
                      request_id)  # Updated to prevent redundant printing
            debug_log(f"chroma query time taken: {str(time.time() - inti)}", "tag_category", request_id)
            # print(f"summary_tags['distances']: {summary_tags["distances"]}")
            # print(f"summary_tags['metadatas']: {summary_tags["metadatas"]}")
            # print(f"summary_tags['ids']: {summary_tags["ids"]}")
            # looping over summary tags
            for i in range(len(summary_tags["distances"])):
                debug_log(f"i: {i}", "tag_category", request_id)
                debug_log(f"summary_tags['metadatas']: {summary_tags['metadatas']}", "tag_category", request_id)
                result = summary_tags["distances"][i]
                # for j,result in enumerate(summary_tags["distances"][i]):
                debug_log(f"result: {result}", "tag_category", request_id)
                if result <= minimum_similarity_score:
                    summary_tags_retrieval.append(summary_tags["metadatas"][i]["tag_category"])
            if len(summary_tags_retrieval) < 1:
                for j, result in enumerate(summary_tags["distances"]):
                    if j < minimum_top_documents:
                        summary_tags_retrieval.append(summary_tags["metadatas"][j]["tag_category"])
            # relace with function that fetched embedding ids with specified metadata and then find similarity scores of all chunks
            # filter by ids only
            # query the given embedding on summary_tags metadata filter
            inti = time.time()
            tags_vector_collection_query = "select LOWER(intent) AS tag_category, embedding_id from certaintimaster.master_intent where intent_framework_id = '{}' and tag = '{}' and status = '{}'".format(
                intent_framework_id, "assessment", "active")
            tags_vector_collection_query_embedding = embedding

            assessment_tags = query_vector_db(request_id, tags_vector_collection_query,
                                              query_embedding=tags_vector_collection_query_embedding)
            # assessment_tags = tags_vector_collection.query(
            #     query_embeddings=embedding,
            #     where={"$and": [{"tag": {"$eq": "assessment"}},{"project_type": {"$eq": project_type}},{"intent_framework_id": {"$eq": intent_framework_id}}]},
            # )
            debug_log(f"chroma query time taken: {str(time.time() - inti)}", "tag_category", request_id)
            # print(f"assessment_tags['distances']: {assessment_tags["distances"]}")
            # print(f"assessment_tags['metadatas']: {assessment_tags["metadatas"]}")
            # print(f"assessment_tags['ids']: {assessment_tags["ids"]}")
            # looping over summary tags
            for i in range(len(assessment_tags["distances"])):
                # for j,result in enumerate(assessment_tags["distances"][i]):
                result = assessment_tags["distances"][i]
                if result <= minimum_similarity_score:
                    assessment_tags_retrieval.append(assessment_tags["metadatas"][i]["tag_category"])
            if len(assessment_tags_retrieval) < 1:
                for j, result in enumerate(assessment_tags["distances"]):
                    if j < minimum_top_documents:
                        assessment_tags_retrieval.append(assessment_tags["metadatas"][j]["tag_category"])

            debug_log(f"summary_tags: {summary_tags_retrieval}, assessment_tags:{assessment_tags_retrieval}",
                      "tag_category", request_id)
            tags.update({"summary_tags": summary_tags_retrieval, "assessment_tags": assessment_tags_retrieval})
            debug_log("return matched tags", "tag_category", request_id)
            return tags
        elif collection == "secondary":
            # logic to find list of matching assessment categories along with similarity scores
            debug_log("secondary_collection", "tag_category", request_id)

        return tags
    except Exception as e:
        error_log(400, f"exception occured: {str(e)}", "tag_cateogry", request_id)
        return tags


def update_record(id, metadata, embedding, document, used_flag, request_id, intent_framework_id=None,
                  embedding_create=False):
    try:
        documents = []
        ids = []
        metadatas = []
        embeddings = []

        # find summary tag
        debug_log("tagging category", "update_record", request_id)
        companyId = metadata["companyId"]
        projectId = metadata["projectId"]
        metadata_id = metadata["id"]
        embedding_id = metadata["embedding_id"]
        new_embedding_id = None

        # if else conditional handling to create embedding if user explicitly told to else if the embedding does not exist in the chroma db
        if embedding_create:
            text = metadata["data"]
            embedding_status, embedding = get_embedding(text, request_id)
            if not embedding:
                debug_log("skipping because embedding not valid", "update_record", request_id)
                # delete record from sql database
                init_time = time.time()
                update_query = "update certaintimaster.master_ai_knowledge_base set embedding_id = {} where id = '{}'".format(
                    None, metadata_id)
                update_status_text, update_status = run_query(update_query, sql_engine)
                debug_log(f"sql query run time taken: {str(time.time() - init_time)}", "update_record", request_id)

                # delete record from vectordb as well
                delete_chroma_response = ai_knowledge_base.delete(ids=[embedding_id])
                return False

            new_embedding_id = str(uuid.uuid1())
            # delete record from vectordb as well
            delete_chroma_response = ai_knowledge_base.delete(ids=[embedding_id])

            # add record from vectordb as well
            add_chroma_response = ai_knowledge_base.add(ids=[new_embedding_id], embeddings=[embedding],
                                                        documents=[text], metadatas=[{"id": new_embedding_id}])
        else:
            text = metadata["data"]

            # checking if embedding exists
            if not (len(embedding) > 0):
                debug_log(
                    f"no embedding found with id: {embedding_id} in chromadb for project: {projectId}, retrying again",
                    "update_record", request_id)
                embedding_status, embedding = get_embedding(text, request_id)

                if not embedding:
                    debug_log("skipping because embedding not valid", "update_record", request_id)
                    # delete record from sql database
                    init_time = time.time()
                    update_query = "update certaintimaster.master_ai_knowledge_base set embedding_id = {} where id = '{}'".format(
                        None, metadata_id)
                    update_status_text, update_status = run_query(update_query, sql_engine)
                    debug_log(f"sql query run time taken: {str(time.time() - init_time)}", "update_record", request_id)

                    # delete record from vectordb as well
                    delete_chroma_response = ai_knowledge_base.delete(ids=[embedding_id])
                    return False

                new_embedding_id = str(uuid.uuid1())

                # delete record from vectordb as well
                delete_chroma_response = ai_knowledge_base.delete(ids=[embedding_id])
                debug_log(
                    f"delete embedding for project: {projectId} with embedding: {embedding_id} in chroma db with status: {delete_chroma_response}",
                    "update_record", request_id)

                # add record from vectordb as well
                add_chroma_response = ai_knowledge_base.add(ids=[new_embedding_id], embeddings=[embedding],
                                                            documents=[text], metadatas=[{"id": new_embedding_id}])
                debug_log(
                    f"added embedding for project: {projectId} with new_embedding_id: {new_embedding_id} in chroma db with status: {add_chroma_response}",
                    "update_record", request_id)
            else:
                debug_log("skipping creating embedding for it because it exists", "update_record", request_id)

        tags = tag_category(embedding, "primary", request_id, companyId, intent_framework_id=intent_framework_id)

        summary_tags = tags["summary_tags"]
        assessment_tags = tags["assessment_tags"]

        ## Get the current datetime
        now = datetime.now()

        # Define the format you want for the datetime string
        datetime_format = '%Y-%m-%d %H:%M:%S'

        # Format the current datetime as a string
        current_datetime_string = now.strftime(datetime_format)

        debug_log(f"before metadata['summary_tags']: {metadata['summary_tags']}","update_record",request_id)
        debug_log(f"before metadata['assessment_tags']: {metadata['assessment_tags']}","update_record",request_id)

        if new_embedding_id:
            embedding_id = new_embedding_id

        # create metadata
        metadata.update({
            "updatedat" : current_datetime_string,
            "summary_tags" : ",".join(summary_tags) if isinstance(summary_tags,list) else summary_tags,
            "assessment_tags" : ",".join(assessment_tags) if isinstance(assessment_tags,list) else assessment_tags,
            "used_flag": used_flag,
            "embedding_id": embedding_id
            })

        summary_tags = ",".join(summary_tags) if isinstance(summary_tags, list) else summary_tags
        assessment_tags = ",".join(assessment_tags) if isinstance(assessment_tags, list) else assessment_tags

        print(f"summary_tags: {summary_tags}")
        print(f"assessment_tags: {assessment_tags}")
        init_time = time.time()
        metadata_update_query = "update certaintimaster.master_ai_knowledge_base set id = '{}', updatedat = '{}', summary_tags = '{}', assessment_tags = '{}', used_flag = {}, embedding_id = '{}' where id = '{}'".format(
            embedding_id, current_datetime_string, summary_tags, assessment_tags, used_flag, embedding_id, metadata_id)
        update_query_status_text, query_update_status = run_query(metadata_update_query, sql_engine)
        debug_log(f"sql query run time taken: {str(time.time() - init_time)}", "update_record", request_id)

        # # add to documents, metadatas, ids
        documents.append(document)
        ids.append(id)
        metadatas.append(metadata)
        embeddings.append(embedding)

        # #replace chroma update query to update the record
        primary_collection_vector_db.update(ids=ids,embeddings=embeddings,documents=documents,metadatas=metadatas)

        return True
    except Exception as e:
        error_log(400, f"exception occured: {str(e)}", "update_record", request_id)
        return False


def retag_information(company_id, project_type, request_id, used_flag=False, projectId=None, embedding_create=False,force=False):
    try:
        # getting framework_id for project
        intent_framework_id = None

        debug_log(
            f"querying certaintimaster.master_intent_framework_company for {project_type} project of company {str(company_id)}.",
            "retag_information", request_id)
        querry = "SELECT intent_framework_id FROM certaintimaster.master_intent_framework_company where companyId = '{}' AND project_type ='{}' AND status = 'active'".format(
            company_id, project_type)
        inti = time.time()
        status, tdl = fetch_df(querry, sql_engine)
        debug_log(f"sql fetch time taken: {str(time.time() - inti)}", "retag_information", request_id)

        if not (status and isinstance(tdl, pd.DataFrame) and (not tdl.empty)):
            debug_log(
                f"no records found for {project_type} project of company {str(company_id)} in certaintimaster.master_intent_framework_company",
                "retag_information", request_id)
            debug_log(
                f"querying certaintimaster.master_intent_framework_company for {project_type} project of company default.",
                "retag_information", request_id)
            querry = "SELECT intent_framework_id FROM certaintimaster.master_intent_framework_company where companyId = '{}' AND project_type ='{}' AND status = 'active'".format(
                "DEFAULT", project_type)
            inti = time.time()
            status, tdl = fetch_df(querry, sql_engine)
            debug_log(f"sql fetch time taken: {str(time.time() - inti)}", "retag_information", request_id)

        if status and isinstance(tdl, pd.DataFrame) and not tdl.empty:
            intent_framework_id = tdl["intent_framework_id"].values[0]

        if intent_framework_id == None:
            debug_log(f"no intent_framework_id found for company_id: {company_id}", "retag_information", request_id)
            return True

        # calling initialize_tags_in_vector_db(request_id, project_type, company_id)
        # framework_status = initialize_tags_in_vector_db(request_id, project_type, company_id)
        # debug_log(f"framework_status: {framework_status}","retag_information",request_id)

        # create project list of projectId is provided else it will be initialized with None
        if projectId is None:
            projects = None
        else:
            projectIds = projectId.split(",")
            projectIds = [pid.strip() for pid in projectIds]
            projects = projectIds

        # getting projects details from db
        if projects is None:
            query = """select * from certaintimaster.projects where companyId = '{}'""".format(company_id)
        else:
            if len(projects) == 1:
                query = """select * from certaintimaster.projects where companyId = '{}' and projectId = '{}'""".format(
                    company_id, projects[-1])
            else:
                query = """select * from certaintimaster.projects where companyId = '{}' and projectId in {}""".format(
                    company_id, tuple(projects))

        projects_status, projects_data = fetch_df(query, sql_engine)

        # if project data is not present end the process
        if not (projects_status and isinstance(projects_data, pd.DataFrame) and not projects_data.empty):
            debug_log(f"no project data found: {company_id}", "retag_information", request_id)
            return True
        projects = projects_data["projectId"].values

        for projectId in projects:
            debug_log("", "retag_information", request_id)
            debug_log(f"processing project: {projectId}", "retag_information", request_id)
            debug_log("", "retag_information", request_id)

            if not force:
                # checking is retagging required for this project
                debug_log(f"checking is retagging required for project: {projectId}", "retag_information", request_id)
                is_retagging_required_bool = is_retagging_required(company_id, projectId, project_type, request_id)
            else:
                is_retagging_required_bool = True

            if not is_retagging_required_bool:
                debug_log("retagging not required for this project", "retag_information", request_id)
                continue

            # replace chroma get query from here and see how results needs to be manipulated
            primary_collection_vector_metadata_query = "select id, projectId, companyId, projectCode, document, document_id, `index`, data, createdat, updatedat, summary_tags, assessment_tags, used_flag, summarized_flag, relevant_flag, document_uploaded_date, document_type, character_length, collection, embedding_id from certaintimaster.master_ai_knowledge_base where projectId = '{}' and companyId = '{}' and collection = '{}'".format(
                projectId, company_id, "primary")

            results = {"ids": [], "metadatas": [], "embeddings": [], "documents": []}

            debug_log(f"primary_collection_vector_metadata_query: {primary_collection_vector_metadata_query}",
                      "retag_information", request_id)

            # get embedding ids based on collection and query from sql
            results_status, results_data = fetch_df(primary_collection_vector_metadata_query, sql_engine)

            if results_status and isinstance(results_data, pd.DataFrame) and not results_data.empty:
                vector_knowledge_base_records_ids = results_data['embedding_id'].dropna().unique().tolist()

                for i in range(len(vector_knowledge_base_records_ids)):
                    results["ids"].append(vector_knowledge_base_records_ids[i])
                    debug_log(f"len(results['ids']): {len(results['ids'])}","retag_information",request_id)
                    # fetching embedding for it from chromadb
                    ai_knowledge_base_record = ai_knowledge_base.get(ids=[vector_knowledge_base_records_ids[i]],
                                                                     include=["embeddings"])
                    if len(ai_knowledge_base_record["ids"]) > 0:
                        debug_log(
                            f"found embedding for embedding_id: {vector_knowledge_base_records_ids[i]} of project: {projectId}",
                            "retag_information", request_id)
                        results["embeddings"].append(ai_knowledge_base_record["embeddings"][0])
                    else:
                        debug_log(
                            f"found no embedding for embedding_id: {vector_knowledge_base_records_ids[i]} of project: {projectId}",
                            "retag_information", request_id)
                        results["embeddings"].append([])

                    metadatas = \
                    results_data[results_data['embedding_id'] == vector_knowledge_base_records_ids[i]].to_dict(
                        'records')[0]
                    results["documents"].append(metadatas["data"])
                    results["metadatas"].append(metadatas)

            # results = query_vector_db(request_id,primary_collection_vector_metadata_query)

            # results = primary_collection_vector_db.get(where={ "$and": [
            #     {"projectId": projectId},
            #     {"companyId": company_id}] },
            # include = ["metadatas","embeddings","documents"] )

            # debug_log(f"results: {results}", "retag_information", request_id)
            if len(results) < 1:
                debug_log(f"no old chunks found for company_id {company_id} and projectId: {projectId}",
                          "retag_information", request_id)
                return True

            # ids = results["ids"]
            orginal_metadatas = results["metadatas"]
            orginal_embeddings = results["embeddings"]
            orginal_documents = results["documents"]
            orginal_ids = results["ids"]

            print(f"number of chunks: {len(orginal_ids)}")

            for index, id in enumerate(orginal_ids):
                debug_log(f"index: {index}", "retag_information", request_id)
                debug_log(f"id: {id}", "retag_information", request_id)

                metadata = orginal_metadatas[index]
                embedding = orginal_embeddings[index]
                document = orginal_documents[index]

                update_record_status = update_record(id, metadata, embedding, document, used_flag, request_id, intent_framework_id=intent_framework_id, embedding_create=embedding_create)
                debug_log(
                    f"update_record_status: {update_record_status}",
                    "retag_information", request_id)

            # since we retagged all the old information with new tags we need to set old generated summary and assessment as inactive
            update_old_information_status = update_old_information(company_id, request_id, projectId=projectId)
            debug_log(f"update_old_information_status for project: {projectId} is: {update_old_information_status}",
                      "retag_information", request_id)

        return True
    except Exception as e:
        error_log(400, f"exception occured: {str(e)}", "retag_information", request_id)
        return False


def update_old_information(company_id, request_id, projectId=None):
    try:
        # create project list of projectId is provided else it will be initialized with None
        if projectId is None:
            projects = None
        else:
            projectIds = projectId.split(",")
            projectIds = [pid.strip() for pid in projectIds]
            projects = projectIds

        # getting projects details from db
        if projects is None:
            query = """select * from certaintimaster.projects where companyId = '{}'""".format(company_id)
        else:
            if len(projects) == 1:
                query = """select * from certaintimaster.projects where companyId = '{}' and projectId = '{}'""".format(
                    company_id, projects[-1])
            else:
                query = """select * from certaintimaster.projects where companyId = '{}' and projectId in {}""".format(
                    company_id, tuple(projects))

        projects_status, projects_data = fetch_df(query, sql_engine)

        # if project data is not present end the process
        if not (projects_status and isinstance(projects_data, pd.DataFrame) and not projects_data.empty):
            debug_log(f"no project data found: {company_id}", "update_old_information", request_id)
            return True
        projects = projects_data["projectId"].values

        # iterate over projects and then update the summary and summary_sections with Null
        for projectId in projects:
            new_projectId = f"old_{projectId}"
            summary_sections_update_query = "update certaintimaster.master_project_ai_summary_sections set status = '{}' where projectId = '{}' and companyId = '{}'".format(
                "inactive", projectId, company_id)
            summary_update_query = "update certaintimaster.master_project_ai_summary set status = '{}' where projectId = '{}' and companyId = '{}'".format(
                "inactive", projectId, company_id)
            assessment_update_query = "update certaintimaster.master_project_ai_assessment set status = '{}' where projectId = '{}' and companyId = '{}'".format(
                "inactive", projectId, company_id)
            assessment_details_update_query = "update certaintimaster.master_project_assessment_details set status = '{}' where projectId = '{}' and companyId = '{}'".format(
                "inactive", projectId, company_id)

            summary_sections_update_status, summary_sections_update_status_text = run_query(
                summary_sections_update_query, sql_engine)
            debug_log(
                f"summary_sections_update_status: {summary_sections_update_status} and summary_sections_update_status_text: {summary_sections_update_status_text}",
                "update_old_information", request_id)

            summary_update_status, summary_update_status_text = run_query(summary_update_query, sql_engine)
            debug_log(
                f"summary_update_status: {summary_update_status} and summary_update_status_text:{summary_update_status_text}",
                "update_old_information", request_id)

            assessment_update_status, assessment_update_status_text = run_query(assessment_update_query, sql_engine)
            debug_log(
                f"assessment_update_status: {assessment_update_status} and assessment_update_status_text: {assessment_update_status_text}",
                "update_old_information", request_id)

            assessment_details_update_status, assessment_details_update_status_text = run_query(
                assessment_details_update_query, sql_engine)
            debug_log(
                f"assessment_details_update_status: {assessment_details_update_status} and assessment_details_update_status_text:{assessment_details_update_status_text}",
                "update_old_information", request_id)
        return True
    except Exception as e:
        error_log(400, f"exception occured: {str(e)}", "update_old_information", request_id)
        return False


def is_retagging_required(company_id, projectId, project_type, request_id):
    try:
        debug_log("function started", "is_retagging_required", request_id)
        is_retagging_required_bool = False
        latest_intent_framework_id = None

        # fetch latest framework for the project
        debug_log(
            f"querying certaintimaster.master_intent_framework_company for {project_type} project of company {str(company_id)}.",
            "is_retagging_required", request_id)
        querry = "SELECT intent_framework_id FROM certaintimaster.master_intent_framework_company where companyId = '{}' AND project_type ='{}' AND status = 'active'".format(
            company_id, project_type)
        inti = time.time()
        status, tdl = fetch_df(querry, sql_engine)
        debug_log(f"sql fetch time taken: {str(time.time() - inti)}", "is_retagging_required", request_id)

        if not (status and isinstance(tdl, pd.DataFrame) and (not tdl.empty)):
            debug_log(
                f"no records found for {project_type} project of company {str(company_id)} in certaintimaster.master_intent_framework_company",
                "is_retagging_required", request_id)
            debug_log(
                f"querying certaintimaster.master_intent_framework_company for {project_type} project of company default.",
                "is_retagging_required", request_id)
            querry = "SELECT intent_framework_id FROM certaintimaster.master_intent_framework_company where companyId = '{}' AND project_type ='{}' AND status = 'active'".format(
                "DEFAULT", project_type)
            inti = time.time()
            status, tdl = fetch_df(querry, sql_engine)
            debug_log(f"sql fetch time taken: {str(time.time() - inti)}", "is_retagging_required", request_id)

        if status and isinstance(tdl, pd.DataFrame) and not tdl.empty:
            latest_intent_framework_id = tdl["intent_framework_id"].values[0]

        if latest_intent_framework_id is None:
            debug_log(f"no intent_framework_id found for company_id: {company_id}", "is_retagging_required", request_id)
            raise Exception("no framework found for project")

        # fetch latest using which the last active summary was generated for this framework
        debug_log(
            f"querying certaintimaster.master_project_ai_summary for project{projectId} of company {str(company_id)} and active status.",
            "is_retagging_required", request_id)
        querry = "SELECT intent_framework_id from certaintimaster.master_project_ai_summary where projectId = '{}' and status = '{}'".format(
            projectId, "active")
        inti = time.time()
        status, tdl = fetch_df(querry, sql_engine)
        debug_log(f"sql fetch time taken: {str(time.time() - inti)}", "is_retagging_required", request_id)

        # conditional handling to check if a record exists for a active summary for project else return True
        if status and isinstance(tdl, pd.DataFrame) and not tdl.empty:
            last_intent_framework_id = tdl["intent_framework_id"].values[0]
        else:
            return True

        # if both framework are not equal set is_retagging_required_bool as True
        debug_log(f"latest_intent_framework_id: {latest_intent_framework_id}", "is_retagging_required", request_id)
        debug_log(f"last_intent_framework_id: {last_intent_framework_id}", "is_retagging_required", request_id)
        if not (latest_intent_framework_id == last_intent_framework_id):
            is_retagging_required_bool = True

        return is_retagging_required_bool
    except Exception as e:
        error_log(400, f"exception occured: {str(e)}", "is_retagging_required", request_id)
        # Return True to be safe - better to retag than to skip when there's an error
        return True
