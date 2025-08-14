
# Strategy for Integrating Fuzzy Logic Scoring into the /rnd_calculate Endpoint

After analyzing the codebase, I've developed a comprehensive strategy for integrating the new fuzzy logic scoring system (`fuzzy_scoring_db.py` and `predict_fl.py`) into the existing `/rnd_calculate` API endpoint. This integration will enhance the R&D potential calculation with a more flexible and context-aware approach.

## Current System Overview

The current system works as follows:
1. The `/rnd_calculate` endpoint in `app.py` calls `calculate_rnd_potential` from `assessment.py`
2. `calculate_rnd_potential` retrieves an assessment record and calls `predict_rnd` to get an R&D score
3. `predict_rnd` uses a decision tree model to predict the R&D score based on assessment answers
4. The score is then used to update the database and distribute R&D potential across project resources

## New Fuzzy Logic System Overview

The new fuzzy logic system:
1. Determines the project's stage based on available data
2. Uses stage-specific criteria to evaluate R&D potential
3. Leverages LLM to answer assessment questions based on project context
4. Applies weighted fuzzy logic scoring to calculate the final R&D potential
5. Provides detailed breakdown of scoring components

## Integration Strategy

### 1. Create a New Hybrid Function in assessment.py

```python
def calculate_rnd_potential_hybrid(project_id, company_id, request_id, assessment_id=None, project_code=None):
    """
    Enhanced R&D potential calculation that can use either the traditional model or the new fuzzy logic
    based on configuration or project characteristics.
    """
    try:
        debug_log(f"function started", "calculate_rnd_potential_hybrid", request_id)
        init_time = time.time()
        
        # Create request record (same as current implementation)
        qre_gen_request_id = str(uuid.uuid1())
        df = pd.DataFrame({
            "id": [qre_gen_request_id], 
            "service": ["rnd_calculation"], 
            "requestId": [request_id], 
            "companyId": [company_id], 
            "projectId": [project_id], 
            "projectCode": [project_code], 
            "status": ['processing'], 
            "createdby": ["system"]
        }, columns=["id", "service", "requestId", "companyId", "projectId", "projectCode", "status", "createdby"])
        df.to_sql("master_ai_request", sql_db_engine, if_exists="append", index=False)
        
        # Determine which scoring method to use
        use_fuzzy_logic = fetch_ai_configuration("use_fuzzy_logic", cast_type="bool", default=False)
        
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
                return calculate_rnd_potential_traditional(project_id, company_id, request_id, 
                                                          assessment_id, project_code, qre_gen_request_id)
        else:
            # Use the traditional scoring method
            return calculate_rnd_potential_traditional(project_id, company_id, request_id, 
                                                      assessment_id, project_code, qre_gen_request_id)
        
        # Update request status
        final_time = time.time() - init_time
        request_status = "processed"
        query = f"""UPDATE certaintimaster.master_ai_request 
                   SET status = '{request_status}', timetaken = {float(final_time)} 
                   WHERE id = '{qre_gen_request_id}'"""
        db.run_query(query, sql_db_engine)
        
        return True
        
    except Exception as e:
        error_log(400, f"exception occurred: {str(e)}", "calculate_rnd_potential_hybrid", request_id)
        # Error handling similar to current implementation
        return False
```

### 2. Refactor the Current Implementation as a Fallback

```python
def calculate_rnd_potential_traditional(project_id, company_id, request_id, assessment_id=None, 
                                        project_code=None, qre_gen_request_id=None):
    """
    Traditional R&D potential calculation using the decision tree model.
    Extracted from the original calculate_rnd_potential function.
    """
    # This would contain the current implementation logic
    # ...
```

### 3. Modify the predict_fl.py File

1. Add the missing `fetch_stage_data` function:
```python
def fetch_stage_data(project_id, stage):
    """
    Fetch relevant data for a specific project stage.
    """
    try:
        # Define queries based on stage
        if stage == 1:
            query = f"""SELECT p.projectName, p.projectDescription 
                       FROM certaintimaster.projects p 
                       WHERE p.projectId = '{project_id}'"""
        elif stage == 2:
            query = f"""SELECT t.role, t.totalHours, p.projectDescription 
                       FROM certaintimaster.teammembers t 
                       JOIN certaintimaster.projects p ON t.projectId = p.projectId 
                       WHERE t.projectId = '{project_id}'"""
        # Add queries for other stages...
        
        status, df = fetch_df(query, sql_engine)
        if status and not df.empty:
            return df
        return None
    except Exception as e:
        error_log(400, f"Error fetching stage data: {str(e)}", "fetch_stage_data", project_id)
        return None
```

2. Update the import in `predict_fl.py`:
```python
from fuzzy_scoring_db import predict_rnd_from_assessment_answers
```
to
```python
from src.rnd_model.fuzzy_scoring_db import predict_rnd_from_assessment_answers
```

3. Enhance the `ask_llm_yes_no_maybe` function to use the actual LLM integration:
```python
def ask_llm_yes_no_maybe(prompt, request_id):
    """
    Ask the LLM a yes/no/maybe question.
    """
    try:
        from src.llm.llm import request_mistral
        
        data = {
            "temperature": 0.6,
            "max_new_tokens": 200,
            "prompt": prompt + "\nAnswer with only 'Yes', 'No', or 'Maybe'."
        }
        
        generated_text, response, data, llm_response_status, llm_time_taken, other_time, model = request_mistral(data, request_id)
        
        if generated_text:
            text_lower = generated_text.lower()
            if "yes" in text_lower:
                return "Yes"
            elif "no" in text_lower:
                return "No"
            else:
                return "Maybe"
        return "Maybe"  # Default fallback
    except Exception as e:
        error_log(400, f"LLM call failed: {str(e)}", "ask_llm_yes_no_maybe", request_id)
        return "Maybe"  # Default fallback on error
```

### 4. Update the API Endpoint in app.py

```python
@app.post("/rnd_calculate")
def rnd_calculate(data: RndCalculateData, request: Request, background_task: BackgroundTasks):
    try:
        request_id = str(uuid.uuid1())
        debug_log(f"request started with id: {request_id}", "rnd_calculate", request_id)
        debug_log(f"data in /rnd_calculate: {str(data)}", "rnd_calculate", request_id)
        projectId = data.projectId
        companyId = data.companyId
        if projectId is None or companyId is None:
            debug_log(f"Need both projectId and companyId", "rnd_calculate", request_id)
            return JSONResponse(content={"status": f"Need projectId or a companyId"}, status_code=401)
        debug_log(f"starting rnd_calculate thread for project:{projectId} and company:{companyId}","rnd_calculate",request_id)
        
        # Use the new hybrid function instead of the original
        background_task.add_task(calculate_rnd_potential_hybrid, projectId, companyId, request_id)
        
        return JSONResponse(content={"status": f"process started with id: {str(request_id)}"}, status_code=200)
    except Exception as e:
        error_log(400,f"exception occured in rnd_calculate: {str(e)}","rnd_calculate",request_id)
        return JSONResponse(content={"status": f"process started with id: {str(request_id)}"}, status_code=500)
```

### 5. Add Configuration Option

Add a new configuration parameter to control which scoring method to use:

```sql
INSERT INTO certaintimaster.env_configurations (param_key, param_value, description)
VALUES ('use_fuzzy_logic', 'false', 'Whether to use fuzzy logic scoring for R&D potential calculation');
```

## Implementation Plan

1. **Phase 1: Development and Testing**
   - Implement the changes in a development environment
   - Create unit tests for the new fuzzy logic scoring
   - Test with sample projects at different stages
   - Compare results with the traditional method

2. **Phase 2: Parallel Running**
   - Deploy the changes with `use_fuzzy_logic` set to `false`
   - Add logging to record what the fuzzy logic would have calculated
   - Compare results between both methods
   - Analyze differences and adjust weights if needed

3. **Phase 3: Gradual Rollout**
   - Enable fuzzy logic for a subset of projects
   - Monitor results and gather feedback
   - Make adjustments as needed
   - Gradually increase the percentage of projects using fuzzy logic

4. **Phase 4: Full Deployment**
   - Set `use_fuzzy_logic` to `true` for all projects
   - Monitor system performance
   - Maintain the traditional method as a fallback

## Benefits of This Approach

1. **Gradual Migration**: The hybrid approach allows for a controlled transition from the traditional model to the fuzzy logic system.

2. **Fallback Mechanism**: If the fuzzy logic system encounters issues, the system can fall back to the traditional method.

3. **Configuration Control**: The use of a configuration parameter allows for easy switching between methods.

4. **Enhanced Accuracy**: The fuzzy logic system can provide more nuanced R&D potential calculations by considering the project's stage and context.

5. **Detailed Breakdown**: The fuzzy logic system provides a detailed breakdown of how the R&D potential was calculated, improving transparency.

6. **LLM Integration**: Leveraging LLM capabilities allows for more sophisticated analysis of project data.

## Conclusion

This integration strategy provides a path to enhance the R&D potential calculation with the new fuzzy logic scoring system while maintaining compatibility with the existing system. The gradual rollout approach minimizes risk and allows for fine-tuning based on real-world results.