from src.db.connect_db import connect_with_sql, fetch_df, run_query
from src.rnd_model.fuzzy_scoring_db import predict_rnd_from_assessment_answers, STAGE_MULTIPLIERS
from src.logging.config_log import debug_log, error_log
from src.utils.utils import convert_html_to_markdown
import uuid
import time
import json
import pandas as pd

sql_status, sql_engine = connect_with_sql()

# Import criteria configuration
from src.rnd_model.criteria_config import STAGE_CRITERIA, get_question_for_criterion, CRITERIA_WEIGHTS
from src.llm.llm import assessment_qa, get_response_json, log_llm_call

# === Main entry to compute stage-specific fuzzy answers ===
def fuzzy_score_stage(project_id: str, company_id: str, project_code: str,
                      request_id: str):  # request_id is the original one
    try:

        stage = determine_project_stage(project_id)
        debug_log(f"Detected stage {stage} for project {project_id}", "fuzzy_score_stage", request_id)

        criteria = STAGE_CRITERIA.get(stage, [])
        if not criteria:
            return {"status": False, "reason": "No active criteria for this stage."}

        raw_data = fetch_stage_data(project_id, stage)
        if raw_data is None:
            return {"status": False, "reason": f"No data for stage {stage}"}

        # Format data as markdown based on stage
        if stage == 1:
            # For stage 1, keep the existing behavior
            context_blob = "\n".join(str(v) for row in raw_data.itertuples(index=False) for v in row if isinstance(v, str))
        else:
            # For stages 2 and above, format as markdown with separate sections
            summary_data = raw_data['summary_data']
            employee_data = raw_data['employee_data']

            # Format summary data
            summary_parts = []
            for row in summary_data.itertuples(index=False):
                for i, value in enumerate(row):
                    if isinstance(value, str) and value.strip():
                        col_name = summary_data.columns[i]
                        summary_parts.append(f"## {col_name}\n{value}")

            # Format employee data if available
            employee_parts = []
            if employee_data is not None and not employee_data.empty:
                employee_parts.append("## Team Members")
                for row in employee_data.itertuples(index=False):
                    role = getattr(row, 'projectRole', 'Unknown Role')
                    hours = getattr(row, 'totalHours', 0)
                    employee_parts.append(f"- **{role}**: {hours} hours")

            # Combine all parts into a markdown document
            context_blob = "\n\n".join(summary_parts + employee_parts)

        assessment_answers = {}
        llm_log_entries = []  # To store detailed log info

        for crit in criteria:
            question = get_question_for_criterion(crit)

            llm_call_start_time = time.time()

            # Generate a unique ID for this assessment question
            assessment_qa_id = str(uuid.uuid1())

            # Use assessment_qa instead of ask_llm_yes_no_maybe
            success, response_text = assessment_qa(
                project_id=project_id,
                company_id=company_id,
                project_code=project_code,
                assessment_id=f"fuzzy_score_{crit}",
                question=question,
                description=crit,  # Using criterion as keywords/description
                assessment_qa_id=assessment_qa_id,
                answer=context_blob,  # The context to analyze
                request_id=request_id
            )

            llm_call_end_time = time.time()
            llm_time_taken = llm_call_end_time - llm_call_start_time

            # Parse the JSON response to extract the answer
            if success and response_text:
                try:
                    response_json = get_response_json(response_text, request_id)
                    llm_answer = response_json.get("answer", "").lower()

                    # Map the answer to the expected format
                    if llm_answer == "yes":
                        normalized_answer = "Yes"
                    elif llm_answer == "no":
                        normalized_answer = "No"
                    else:
                        normalized_answer = "Maybe"  # For "na" or any other value
                except Exception as e:
                    error_log(400, f"Failed to parse LLM response: {str(e)}", "fuzzy_score_stage", request_id)
                    normalized_answer = "Maybe"  # Default on error
            else:
                normalized_answer = "Maybe"  # Default on failure

            # Create individual stage fields with 1/0 values
            stage_fields = {}
            for stage_num in range(1, 7):
                stage_key = f"stage_{stage_num}"
                stage_fields[stage_key] = 1 if stage_num == stage else 0

            assessment_answers[crit] = {
                "stage": stage,  # Keep for backward compatibility
                "answer": normalized_answer, 
                "question": question,
                **stage_fields  # Add individual stage fields
            }
            # Store detailed log info
            llm_log_entries.append({
                "criterion": crit,  # Optional, for context if needed later, not directly for DB
                "prompt": question,  # Using the actual question instead of the full prompt
                "response_text": response_text if success else "",  # Store the full JSON response
                "llm_time_taken": llm_time_taken,
                "llm_model": "llama3.2:1bIns",  # Model used by assessment_qa
                "temperature": 0.6,  # Default temperature used by assessment_qa
                "max_tokens": 200,  # Default max_tokens used by assessment_qa
                "response_status": "success" if success else "failed"
            })

        result = predict_rnd_from_assessment_answers(assessment_answers)
        if not result:
            return {"status": False, "reason": "Fuzzy logic scoring failed."}

        assessment_id = str(uuid.uuid1())

        # Determine rd_potential based on rd_score
        rd_score = result['final_qre_percent']
        if rd_score >= 50:
            rd_potential = "High"
        elif rd_score >= 20:
            rd_potential = "Medium"
        else:
            rd_potential = "Low"

        # Get intent_framework_id
        project_type = "software development"
        debug_log(
            f"querying certaintimaster.master_intent_framework_company for {project_type} project of company {str(company_id)}.",
            "fuzzy_score_stage", request_id)
        querry = "SELECT intent_framework_id FROM certaintimaster.master_intent_framework_company where companyId = '{}' AND project_type ='{}' AND status = 'active'".format(
            company_id, project_type)
        inti = time.time()
        status, tdl = fetch_df(querry, sql_engine)
        debug_log(f"sql fetch time taken: {str(time.time() - inti)}", "fuzzy_score_stage", request_id)

        intent_framework_id = None
        if not (status and isinstance(tdl, pd.DataFrame) and (not tdl.empty)):
            debug_log(
                f"no records found for {project_type} project of company {str(company_id)} in certaintimaster.master_intent_framework_company",
                "fuzzy_score_stage", request_id)
            debug_log(
                f"querying certaintimaster.master_intent_framework_company for {project_type} project of company default.",
                "fuzzy_score_stage", request_id)
            querry = "SELECT intent_framework_id FROM certaintimaster.master_intent_framework_company where companyId = '{}' AND project_type ='{}' AND status = 'active'".format(
                "DEFAULT", project_type)
            inti = time.time()
            status, tdl = fetch_df(querry, sql_engine)
            debug_log(f"sql fetch time taken: {str(time.time() - inti)}", "fuzzy_score_stage", request_id)

        if status and isinstance(tdl, pd.DataFrame) and (not tdl.empty):
            intent_framework_id = tdl["intent_framework_id"].values[0]
            debug_log(f"intent_framework_id for {project_type} project for company {str(company_id)} is: {str(intent_framework_id)}",
                "fuzzy_score_stage", request_id)

        insert_assessment_query = f"""
            INSERT INTO certaintimaster.master_project_ai_assessment
            (id, projectId, companyId, projectCode, rd_score, rd_potential, status, createdby, 
             assessment_date, createdtime, intent_framework_id)
            VALUES (
                '{assessment_id}', '{project_id}', '{company_id}', '{project_code}', 
                 {rd_score}, '{rd_potential}', 'active', 'system',
                NOW(), NOW(), {f"'{intent_framework_id}'" if intent_framework_id else "NULL"}
            )
        """
        run_query(insert_assessment_query, sql_engine)

        # Update all previous assessments for this project and company to inactive
        update_previous_assessments_query = f"""
            UPDATE certaintimaster.master_project_ai_assessment 
            SET status = 'inactive' 
            WHERE id <> '{assessment_id}' AND projectId = '{project_id}' AND companyId = '{company_id}'
        """
        run_query(update_previous_assessments_query, sql_engine)
        debug_log(f"Updated previous assessments to inactive for project {project_id}", "fuzzy_score_stage", request_id)

        # Update all previous assessment details for this project and company to inactive
        update_previous_details_query = f"""
            UPDATE certaintimaster.master_project_assessment_details 
            SET status = 'inactive' 
            WHERE project_ai_assessment_id <> '{assessment_id}' AND projectId = '{project_id}' AND companyId = '{company_id}'
        """
        run_query(update_previous_details_query, sql_engine)
        debug_log(f"Updated previous assessment details to inactive for project {project_id}", "fuzzy_score_stage", request_id)

        for crit, breakdown in result['detailed_breakdown'].items():
            detail_id = str(uuid.uuid1())
            # Create a reference JSON with stage data and question text
            question = get_question_for_criterion(crit)
            # Create individual stage fields with 1/0 values
            stage_fields = {}
            for stage_num in range(1, 7):
                stage_key = f"stage_{stage_num}"
                stage_fields[stage_key] = 1 if stage_num == stage else 0

            # Get weights from criteria_config if available
            yes_weight = CRITERIA_WEIGHTS.get(crit, 0)
            no_weight = 0

            # Collect all questions for this stage
            all_questions = {}
            for criterion in criteria:
                all_questions[criterion] = get_question_for_criterion(criterion)

            # Collect all answers and weights for this stage
            all_answers = {}
            all_weights = {}
            for criterion in criteria:
                if criterion in result['detailed_breakdown']:
                    all_answers[criterion] = result['detailed_breakdown'][criterion]['answer']
                    all_weights[criterion] = CRITERIA_WEIGHTS.get(criterion, 0)

            reference_data = {
                "stage": stage,  # Keep for backward compatibility
                "stage_data": "Fuzzy logic assessment",
                "all_questions": all_questions,  # Add all questions for this stage
                "all_answers": all_answers,  # Add all answers for this stage
                "all_weights": all_weights,  # Add all weights for this stage
                "multiplier": STAGE_MULTIPLIERS.get(stage, 3.75),  # Default to stage 1 multiplier if not found
                "rnd_score": result['final_qre_percent'],  # Add the final RND score
                # **stage_fields  # Add individual stage fields
            }
            reference_json = json.dumps(reference_data)

            # Prepare reason based on fuzzy score
            if breakdown['fuzzy_score'] == 1.0:
                reason = f"Strong evidence for {crit}"
            elif breakdown['fuzzy_score'] == 0.5:
                reason = f"Some evidence for {crit}"
            else:
                reason = f"No evidence for {crit}"

            insert_detail_query = f"""
                INSERT INTO certaintimaster.master_project_assessment_details
                (id, projectId, companyId, projectCode, intent_framework_id, intent, tier, 
                 intent_response, score, missing_info, createdby, status, reason, 
                 project_ai_assessment_id, createdtime, intent_id, yes_weight, no_weight, reference)
                VALUES (
                    '{detail_id}', '{project_id}', '{company_id}', '{project_code}', 
                    {f"'{intent_framework_id}'" if intent_framework_id else "NULL"}, '{crit}', '{stage}', '{breakdown['answer']}',
                    {breakdown['contribution']}, FALSE, 'system', 'active', '{reason}', 
                    '{assessment_id}', NOW(), '{str(uuid.uuid1())}', {yes_weight}, {no_weight}, '{reference_json}'
                )
            """
            run_query(insert_detail_query, sql_engine)

        # Log LLM calls using the log_llm_call function
        for log_entry in llm_log_entries:
            prompt_len = len(log_entry["prompt"])
            response_len = len(log_entry["response_text"])

            # Call log_llm_call function to log the LLM call
            log_llm_call(
                service='fuzzy_scoring',  # The service performing this LLM call
                service_id=assessment_id,     # Linking to the specific assessment this log belongs to
                projectid=project_id,
                companyid=company_id,
                projectcode=project_code,
                response_text=log_entry["response_text"],
                response_length=response_len,
                model=log_entry["llm_model"],
                prompt=log_entry["prompt"],
                temperature=log_entry["temperature"],
                max_new_tokens=log_entry["max_tokens"],
                prompt_length=prompt_len,
                response_status=log_entry["response_status"],
                llm_time_taken=log_entry["llm_time_taken"],
                other_time=0,  # Not provided in the original code
                request_id=request_id
            )

        return {
            "status": True,
            "stage": stage,
            "final_qre": result['final_qre_percent'],
            "assessment_id": assessment_id
        }

    except Exception as e:
        error_log(400, f"Stage scoring failed: {str(e)}", "fuzzy_score_stage", project_id)
        return {"status": False, "reason": str(e)}



# === Fetch data for a specific project stage ===
def fetch_stage_data(project_id, stage):
    """
    Fetch relevant data for a specific project stage.
    For stages 2 and above, keep employees data separate from project/summary data.
    This allows the data to be formatted as markdown with separate sections.
    """
    try:
        # Define queries based on stage
        if stage == 1:
            query = f"""SELECT p.projectName, p.description 
                       FROM certaintimaster.projects p 
                       WHERE p.projectId = '{project_id}'"""
            status, df = fetch_df(query, sql_engine)
            if status and not df.empty:
                return df
            return None
        elif stage == 2:
            # Fetch project data
            project_query = f"""SELECT p.description, p.projectName
                              FROM certaintimaster.projects p 
                              WHERE p.projectId = '{project_id}'"""

            # Fetch employee data separately
            employee_query = f"""SELECT t.projectRole, t.totalHours
                               FROM certaintimaster.teammembers t
                               WHERE t.projectId = '{project_id}'"""

            status_project, project_df = fetch_df(project_query, sql_engine)
            status_employee, employee_df = fetch_df(employee_query, sql_engine)

            # Return both datasets as a dictionary
            result = {
                'summary_data': project_df if status_project and not project_df.empty else None,
                'employee_data': employee_df if status_employee and not employee_df.empty else None
            }

            # Only return if we have at least project data
            if result['summary_data'] is not None:
                return result
            return None
        # For stages 3 and above, fetch summary and project data separately from employee data
        elif stage >= 3:
            # Fetch summary and project data
            summary_query = f"""SELECT s.summary, p.projectName, p.description
                              FROM certaintimaster.master_project_ai_summary s
                              JOIN certaintimaster.projects p ON s.projectId = p.projectId
                              WHERE s.projectId = '{project_id}'
                              AND s.status = 'active'"""

            # Fetch employee data separately
            employee_query = f"""SELECT t.projectRole, t.totalHours
                               FROM certaintimaster.teammembers t
                               WHERE t.projectId = '{project_id}'"""

            status_summary, summary_df = fetch_df(summary_query, sql_engine)
            status_employee, employee_df = fetch_df(employee_query, sql_engine)

            # Convert HTML summary to Markdown if summary data exists
            if status_summary and not summary_df.empty and 'summary' in summary_df.columns:
                # Make a copy to avoid modifying the original dataframe
                summary_df = summary_df.copy()
                # Convert HTML content in summary column to Markdown
                summary_df['summary'] = summary_df['summary'].apply(
                    lambda html: convert_html_to_markdown(html) if isinstance(html, str) else html
                )

            # Return both datasets as a dictionary
            result = {
                'summary_data': summary_df if status_summary and not summary_df.empty else None,
                'employee_data': employee_df if status_employee and not employee_df.empty else None
            }

            # Only return if we have at least summary data
            if result['summary_data'] is not None:
                return result
            return None
        else:
            return None
    except Exception as e:
        error_log(400, f"Error fetching stage data: {str(e)}", "fetch_stage_data", project_id)
        return None


# === Automatically determine project stage ===
def determine_project_stage(project_id):
    checks = {
        1: "SELECT COUNT(*) FROM certaintimaster.projects WHERE projectId = '{project_id}'",
        2: "SELECT COUNT(*) FROM certaintimaster.teammembers WHERE projectId = '{project_id}'",
        3: "SELECT COUNT(*) FROM certaintimaster.master_ai_knowledge_base WHERE projectId = '{project_id}' AND document_type IN ('survey', 'timesheet', 'sow', 'technical documents')",
        4: "SELECT COUNT(DISTINCT document_type) FROM certaintimaster.master_ai_knowledge_base WHERE projectId = '{project_id}' AND document_type IN ('technical documents', 'survey') HAVING COUNT(DISTINCT document_type) = 2",
        5: "SELECT COUNT(DISTINCT document_type) FROM certaintimaster.master_ai_knowledge_base WHERE projectId = '{project_id}' AND document_type IN ('interactions', 'technical documents', 'survey') HAVING COUNT(DISTINCT document_type) = 3",
        6: "SELECT COUNT(DISTINCT document_type) FROM certaintimaster.master_ai_knowledge_base WHERE projectId = '{project_id}' AND document_type IN ('interactions', 'technical documents', 'survey', 'technical deep dive') HAVING COUNT(DISTINCT document_type) = 4"
    }
    presence = {}
    for stage, query in checks.items():
        status, df = fetch_df(query.format(project_id=project_id), sql_engine)
        if status and not df.empty and df.iloc[0, 0] > 0:
            presence[stage] = True

    if 6 in presence:
        return 6
    elif 5 in presence:
        return 5
    elif 4 in presence:
        return 4
    elif 3 in presence:
        return 3
    elif 2 in presence:
        return 2
    elif 1 in presence:
        return 1
    return 0
