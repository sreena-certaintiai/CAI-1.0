import pickle
import pandas as pd
from src.logging.config_log import debug_log, error_log
import os
import time
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from src.db.connect_db import connect_with_sql, fetch_df
from dotenv import load_dotenv

# Load environment variables
load_dotenv(override=True)

# Global Variables
sql_db_status, sql_db_engine = connect_with_sql()

# Load or Initialize Models
kmeans_model = KMeans(n_clusters=3, random_state=42)
cluster_to_qre = {0: 5, 1: 15, 2: 22}  # Example mapping
pca_model = PCA(n_components=2)

# Function to generate the inference query
def generate_inference_query(intent_framework_id, assessment_id, request_id):
    try:
        debug_log("function started", "generate_inference_query", request_id)
        query = f"""
            select id from certaintimaster.master_intent 
            where tier = 'Tier 3' and intent_framework_id = '{intent_framework_id}' and status = 'active' 
            order by intent_sl_no 
        """
        intent_status, intent_df = fetch_df(query, sql_db_engine)
        if not intent_status or intent_df.empty:
            debug_log(f"no active tier 3 intents for framework: {intent_framework_id}", "generate_inference_query", request_id)
            return None

        intent_ids = intent_df["id"].values
        pivot_query = f"""
            WITH PivotData AS (
                SELECT companyId, projectId, intent_id, projectCode,
                    CASE WHEN intent_response = 'yes' THEN 1 ELSE 0 END AS intent_y,
                    CASE WHEN intent_response = 'no' THEN 1 ELSE 0 END AS intent_n,
                    CASE WHEN intent_response = 'na' THEN 1 ELSE 0 END AS intent_na
                FROM certaintimaster.master_project_assessment_details
                WHERE project_ai_assessment_id = '{assessment_id}'
            )
            SELECT projectId,
        """
        for i, intent_id in enumerate(intent_ids):
            pivot_query += f"""
                MAX(CASE WHEN intent_id = '{intent_id}' THEN intent_y ELSE 0 END) AS intent{i+1}_y,
                MAX(CASE WHEN intent_id = '{intent_id}' THEN intent_n ELSE 0 END) AS intent{i+1}_n,
                MAX(CASE WHEN intent_id = '{intent_id}' THEN intent_na ELSE 0 END) AS intent{i+1}_na{',' if i < len(intent_ids)-1 else ''}
            """
        pivot_query += "FROM PivotData GROUP BY projectId;"
        return pivot_query
    except Exception as e:
        error_log(400, f"Exception occurred: {str(e)}", "generate_inference_query", request_id)
        return None

# Unsupervised R&D prediction
def predict_rnd_unsupervised(project_id, company_id, assessment_id, intent_framework_id, request_id):
    try:
        debug_log("Starting unsupervised prediction", "predict_rnd_unsupervised", request_id)
        query = generate_inference_query(intent_framework_id, assessment_id, request_id)
        if not query:
            return None

        assessment_status, assessment_record = fetch_df(query, sql_db_engine)
        if not assessment_status or assessment_record.empty:
            debug_log(f"no data fetched for assessment: {assessment_id}", "predict_rnd_unsupervised", request_id)
            return 0

        X_test = assessment_record.drop(columns=['projectId'])

        # Predict using KMeans
        cluster = kmeans_model.predict(X_test)[0]
        cluster_qre = cluster_to_qre.get(cluster, 0)

        # Predict using PCA for finer scoring
        pca_projected = pca_model.fit_transform(X_test)
        dist = (pca_projected**2).sum(axis=1)**0.5  # Euclidean distance
        pca_score = min(dist[0] * 5, 25)  # scale distance appropriately

        # Blend both scores: weighted average (80% cluster + 20% PCA)
        final_score = 0.8 * cluster_qre + 0.2 * pca_score
        final_score = min(final_score, 25)

        debug_log(f"Predicted QRE% (unsupervised blended): {final_score}", "predict_rnd_unsupervised", request_id)
        return round(final_score, 1)

    except Exception as e:
        error_log(400, f"Exception occurred: {str(e)}", "predict_rnd_unsupervised", request_id)
        return None
