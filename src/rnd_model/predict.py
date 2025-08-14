import pickle
from sklearn.tree import DecisionTreeRegressor
import pandas as pd
from src.logging.config_log import debug_log, error_log
import os
import time
from src.db.connect_db import connect_with_sql, fetch_df
from dotenv import load_dotenv

# Loading environment file
load_dotenv(override=True)

# Getting rnd_model_path
rnd_model_path = os.getenv("rnd_model_path")

# Initialize the Decision Tree Regressor
regressor = DecisionTreeRegressor()

# Get sql connection
sql_db_status, sql_db_engine = connect_with_sql()


# Load the model from the pickle file (for inference)
def load_model(rnd_model_name, request_id):
    try:
        rnd_model_base_path = os.getenv("rnd_model_path")
        rnd_model_path = f"{rnd_model_base_path}/{rnd_model_name}"
        loaded_regressor = None

        with open(rnd_model_path, 'rb') as file:
            loaded_regressor = pickle.load(file)
        return loaded_regressor
    except Exception as e:
        error_log(400, f"exception occured {str(e)}", "load_model", request_id)
        return None


# Generate inference query
def generate_inference_query(intent_framework_id, assessment_id, request_id):
    try:
        debug_log("function started", "generate_inference_query", request_id)
        # get list of tier3 active intents from master_intent
        query = f"""select id from certaintimaster.master_intent where tier = "Tier 3" and intent_framework_id = '{intent_framework_id}' and status = 'active' order by intent_sl_no """
        intent_status, intent_df = fetch_df(query, sql_db_engine)

        intent_ids = None
        if intent_status and isinstance(intent_df, pd.DataFrame) and not intent_df.empty:
            intent_ids = intent_df["id"].values
        else:
            debug_log(f"no active tier 3 intents exists for framework: {intent_framework_id}",
                      "generate_inference_query", request_id)
            return None

        query = f"""WITH PivotData AS (
    SELECT 
	    companyId,
        projectId,
        intent_id,
        projectCode,
        CASE WHEN intent_response = 'yes' THEN 1 ELSE 0 END AS intent_y,
        CASE WHEN intent_response = 'no' THEN 1 ELSE 0 END AS intent_n,
        CASE WHEN intent_response = 'na' THEN 1 ELSE 0 END AS intent_na
    FROM certaintimaster.master_project_assessment_details
    where project_ai_assessment_id = '{assessment_id}'
)
SELECT 
    projectId,"""
        for i, intent_id in enumerate(intent_ids):
            y_intent = f"intent{i + 1}_y"
            n_intent = f"intent{i + 1}_n"
            na_intent = f"intent{i + 1}_na"
            intent_query = f"""-- intent{i + 1}\n    MAX(CASE WHEN intent_id = '{intent_id}' THEN intent_y ELSE 0 END) AS {y_intent},
    MAX(CASE WHEN intent_id = '{intent_id}' THEN intent_n ELSE 0 END) AS {n_intent},
    MAX(CASE WHEN intent_id = '{intent_id}' THEN intent_na ELSE 0 END) AS {na_intent}"""
            if i == 0 and len(intent_ids) > 1:
                intent_query += ","
            elif i > 0 and i < (len(intent_ids) - 1):
                intent_query += ","
            query = query + "\n" + intent_query
        last_query = """FROM PivotData
GROUP BY projectId;"""
        query = query + "\n" + last_query
        return query
    except Exception as e:
        error_log(400, f"exception occured: {str(e)}", "generate_inference_query", request_id)
        return None


# Main function return rnd_score for a given assessment_id and framework
def predict_rnd(project_id, company_id, assessment_id, intent_framework_id, request_id):
    try:
        # get right model using intent_framework_id from master_intent_frameworrk
        framework_details_query = """select * from certaintimaster.master_intent_framework where id = '{}'""".format(
            intent_framework_id)
        framework_details_status, framework_details = fetch_df(framework_details_query, sql_db_engine)
        loaded_regressor = None
        if framework_details_status and isinstance(framework_details, pd.DataFrame) and not framework_details.empty:
            rnd_model_name = framework_details["rnd_model_name"].values[-1]
            loaded_regressor = load_model(rnd_model_name, request_id)

        if loaded_regressor is None:
            debug_log("can't load loaded_regressor", "predict_rnd", request_id)
            return None

        # Load the data from the master_project_assessment table
        # Running sql query against master_project_ai_assessmnet_details
        debug_log(f"querying assesment tables for assessment: {assessment_id}", "predict_rnd", request_id)
        querry = generate_inference_query(intent_framework_id, assessment_id, request_id)
        inti = time.time()
        assessment_status, assessment_record = fetch_df(querry, sql_db_engine)
        debug_log(f"sql fetch time taken: {str(time.time() - inti)}", "predict_rnd", request_id)
        if assessment_status and isinstance(assessment_record, pd.DataFrame) and not assessment_record.empty:
            data = assessment_record
        else:
            debug_log(f"no data fetched for assessment: {assessment_id}", "predict_rnd", request_id)
            return 0

        # debug_log(f"assessment records data: {data}","predict_rnd",request_id)
        # Assuming 'projectId' is a column in your data
        projectId = data['projectId']

        X_test = data.drop(columns=['projectId'])
        # debug_log(f"X_test: {X_test}","predict_rnd",request_id)

        # Make predictions on the test set using the loaded model
        y_pred = loaded_regressor.predict(X_test)

        # debug_log(f"y_pred: {y_pred}","predict_rnd",request_id)
        debug_log(f"rnd_score: {y_pred[-1]}", "predict_rnd", request_id)

        loaded_regressor = None
        return min(y_pred[-1] * 100, 100)
    except Exception as e:
        error_log(400, f"exception occured: {str(e)}", "predict_rnd", request_id)
        return None
