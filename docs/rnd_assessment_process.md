# R&D Assessment Process: Technical Documentation

## Overview

This document provides a comprehensive explanation of the R&D assessment process implemented in `predict_fl.py`. The process evaluates projects for Research & Development (R&D) qualification by analyzing project data through a staged approach, using LLM-based assessment and fuzzy logic scoring.

## Process Flow

1. **Stage Determination**: The system determines the current stage of a project based on available data
2. **Data Retrieval**: Relevant data is fetched from database tables based on the project stage
3. **LLM Assessment**: The data is formatted and sent to an LLM with specific questions for each criterion
4. **Fuzzy Logic Scoring**: The LLM's responses are processed using fuzzy logic to calculate an R&D score
5. **Database Storage**: The assessment results are stored in the database for reporting and tracking

## Project Stages

The system defines six progressive stages for projects, with different data requirements and assessment criteria:

### Stage 1: Basic Project Information

**Data Sources**:
- `certaintimaster.projects` table
  - `projectName`
  - `description`

**Applicable Criteria**:
- Project Type R&D Signal (weight: 2)
- Language Flags in Description (weight: 2)
- Absence of Disqualifying Work (weight: -5)

**LLM Questions**:
- "Does the project description indicate that it involves research or development activities?"
- "Do the project documents explicitly mention research, prototyping, experimentation, or innovation keywords?"
- "Is there any indication of routine work that might disqualify the project from being considered R&D?"

### Stage 2: Team Composition

**Data Sources**:
- `certaintimaster.projects` table
  - `description`
  - `projectName`
- `certaintimaster.teammembers` table
  - `projectRole`
  - `totalHours`

**Applicable Criteria**:
- Role-Weighted Effort (weight: 5)
- Absence of Disqualifying Work (weight: -5)

**LLM Questions**:
- "Is a significant portion of effort allocated to technical or scientific roles (engineers, researchers, architects)?"
- "Is there any indication of routine or commercial work that might disqualify the project from being considered R&D?"

### Stage 3: Technical Documentation

**Data Sources**:
- `certaintimaster.master_project_ai_summary_sections` table
  - `summary` (where field='summary' and section='Research & Development (R&D) Involvement')
- `certaintimaster.projects` table
  - `projectName`
  - `description`
- `certaintimaster.teammembers` table
  - `projectRole`
  - `totalHours`

**Applicable Criteria**:
- Scope Breadth from Technical Document (weight: 2)
- Language Flags in Description (weight: 2)
- Absence of Disqualifying Work (weight: -5)

**LLM Questions**:
- "Does the available technical documentation show a broad or complex scope that suggests novel work?"
- "Do the project documents explicitly mention research, prototyping, experimentation, or innovation keywords?"
- "Is there any indication of routine or commercial work that might disqualify the project from being considered R&D?"

### Stage 4: Questionnaire Responses

**Data Sources**:
- Same as Stage 3

**Applicable Criteria**:
- Uncertainty from Questionnaire (weight: 4)
- Absence of Disqualifying Work (weight: -5)

**LLM Questions**:
- "Do answers in the questionnaire indicate technical uncertainty or unknown outcomes?"
- "Is there any indication of routine or commercial work that might disqualify the project from being considered R&D?"

### Stage 5: Technical Advancement Evidence

**Data Sources**:
- Same as Stage 3

**Applicable Criteria**:
- Technical Advancement Evidence (weight: 3)
- Experiments or Trials (weight: 2)
- Technical Barriers Solved (weight: 3)
- Absence of Disqualifying Work (weight: -5)

**LLM Questions**:
- "Is there evidence that the project aims to advance technology beyond current capabilities?"
- "Are planned or ongoing experiments or trials documented for the project?"
- "Does the project address or overcome meaningful technical barriers?"
- "Is there any indication of routine or commercial work that might disqualify the project from being considered R&D?"

### Stage 6: Interview Information

**Data Sources**:
- Same as Stage 3

**Applicable Criteria**:
- Innovation in Interview (weight: 3)
- Technical Barriers Solved (weight: 3)
- Absence of Disqualifying Work (weight: -5)

**LLM Questions**:
- "Do interview notes or transcripts reveal innovative methods or unique approaches?"
- "Does the project address or overcome meaningful technical barriers?"
- "Is there any indication of routine or commercial work that might disqualify the project from being considered R&D?"

## Data Retrieval Process

The `fetch_stage_data` function retrieves data based on the project stage:

### Stage 1
```sql
SELECT p.projectName, p.description 
FROM certaintimaster.projects p 
WHERE p.projectId = '{project_id}'
```

### Stage 2
```sql
-- Project data
SELECT p.description, p.projectName
FROM certaintimaster.projects p 
WHERE p.projectId = '{project_id}'

-- Employee data
SELECT t.projectRole, t.totalHours
FROM certaintimaster.teammembers t
WHERE t.projectId = '{project_id}'
```

### Stages 3-6
```sql
-- Summary and project data
SELECT s.summary, p.projectName, p.description
FROM certaintimaster.master_project_ai_summary_sections s
JOIN certaintimaster.projects p ON s.projectId = p.projectId
WHERE s.projectId = '{project_id}'
AND s.field = 'summary'
AND s.section = 'Research & Development (R&D) Involvement'

-- Employee data
SELECT t.projectRole, t.totalHours
FROM certaintimaster.teammembers t
WHERE t.projectId = '{project_id}'
```

## LLM Interaction

The system uses the `assessment_qa` function to interact with the LLM:

1. **Prompt Creation**: The system creates a prompt using the `prompt_assessment_qa_template` template, which includes:
   - The context (project data)
   - The question for the specific criterion
   - Keywords describing the criterion

2. **LLM Call**: The system calls the LLM using the `request_mistral` function with:
   - Temperature: 0.6 (configurable)
   - Max tokens: 200
   - The rendered prompt

3. **Response Parsing**: The system parses the JSON response using the `get_response_json` function to extract:
   - The answer ("yes", "no", or "na")
   - The reasoning behind the answer

4. **Answer Normalization**: The system normalizes the answer to "Yes", "No", or "Maybe" for fuzzy scoring

## Fuzzy Logic Scoring

The fuzzy logic scoring mechanism is implemented in the `predict_rnd_from_assessment_answers` function:

1. **Fuzzy Mapping**:
   - "Yes" → 1.0
   - "Maybe" → 0.5
   - "No", "NA", None → 0.0

2. **Score Calculation**:
   - For each criterion, the system calculates: `contribution = fuzzy_score * weight`
   - The total score is the sum of all contributions
   - The final QRE (Qualified Research Expenditure) percentage is calculated by multiplying the total score by the stage multiplier

3. **Stage Multipliers** (calculated as max_qre_potential / max_achievable_score):
   - Stage 1: 2.5 (max score 4, max QRE 10%)
   - Stage 2: 2.86 (max score 7, max QRE 20%)
   - Stage 3: 3.125 (max score 8, max QRE 25%)
   - Stage 4: 3.18 (max score 11, max QRE 35%)
   - Stage 5: 3.08 (max score 13, max QRE 40%)
   - Stage 6: 6.25 (max score 8, max QRE 50%)

4. **R&D Potential Classification**:
   - High: score ≥ 50
   - Medium: 20 ≤ score < 50
   - Low: score < 20

## Database Tables Updated

The system updates the following database tables:

### 1. master_project_ai_assessment
```sql
INSERT INTO certaintimaster.master_project_ai_assessment
(id, projectId, companyId, projectCode, stage, rd_score, rd_potential, status, createdby, 
 assessment_date, createdtime, intent_framework_id)
VALUES (
    '{assessment_id}', '{project_id}', '{company_id}', '{project_code}', 
    {stage}, {rd_score}, '{rd_potential}', 'active', 'system',
    NOW(), NOW(), NULL
)
```

### 2. master_project_assessment_details
```sql
INSERT INTO certaintimaster.master_project_assessment_details
(id, projectId, companyId, projectCode, intent_framework_id, intent, tier, 
 intent_response, score, missing_info, createdby, status, reason, 
 project_ai_assessment_id, createdtime, intent_id, yes_weight, no_weight, reference)
VALUES (
    '{detail_id}', '{project_id}', '{company_id}', '{project_code}', 
    NULL, '{crit}', 'Auto', '{breakdown['answer']}',
    {breakdown['contribution']}, FALSE, 'system', 'active', '', 
    '{assessment_id}', NOW(), NULL, NULL, NULL, '{reference_json}'
)
```

### 3. master_ai_llm_logs
```sql
INSERT INTO certaintimaster.master_ai_llm_logs
(id, llm_model, projectId, companyId, projectCode, request_id, 
 service, service_id, prompt, temperature, max_tokens, 
 response_text, response_length, prompt_length, response_status, 
 llm_time_taken, createdby) 
VALUES (
    '{log_id}', 
    '{log_entry["llm_model"]}', 
    '{project_id}', 
    '{company_id}', 
    '{project_code}', 
    '{request_id}',
    'fuzzy_score_stage',
    '{assessment_id}',
    $${log_entry["prompt"]}$$, 
    {log_entry["temperature"]}, 
    {log_entry["max_tokens"]},
    '{log_entry["response_text"]}', 
    {response_len}, 
    {prompt_len}, 
    '{log_entry["response_status"]}',
    {log_entry["llm_time_taken"]}, 
    'system'
)
```

## Mock Assessment Scenarios

This section demonstrates how different combinations of LLM responses affect the final R&D score. For each stage, we present three scenarios: optimistic (mostly "Yes" responses), moderate (mixed responses), and pessimistic (mostly "No" responses).

### Stage 1 Scenarios

**Criteria for Stage 1:**
- Project Type R&D Signal (weight: 2)
- Language Flags in Description (weight: 2)
- Absence of Disqualifying Work (weight: -5)

#### Scenario 1A: Optimistic Assessment
| Criterion | Response | Fuzzy Score | Weight | Contribution |
|-----------|----------|-------------|--------|--------------|
| Project Type R&D Signal | Yes | 1.0 | 2 | 2.0 |
| Language Flags in Description | Yes | 1.0 | 2 | 2.0 |
| Absence of Disqualifying Work | No | 0.0 | -5 | 0.0 |
| **Total** | | | | **4.0** |

**Final QRE Percentage:** 10.0% (4.0 * 2.5)  
**R&D Potential:** Low

#### Scenario 1B: Moderate Assessment
| Criterion | Response | Fuzzy Score | Weight | Contribution |
|-----------|----------|-------------|--------|--------------|
| Project Type R&D Signal | Maybe | 0.5 | 2 | 1.0 |
| Language Flags in Description | Yes | 1.0 | 2 | 2.0 |
| Absence of Disqualifying Work | Maybe | 0.5 | -5 | -2.5 |
| **Total** | | | | **0.5** |

**Final QRE Percentage:** 1.25% (0.5 * 2.5)  
**R&D Potential:** Low

#### Scenario 1C: Pessimistic Assessment
| Criterion | Response | Fuzzy Score | Weight | Contribution |
|-----------|----------|-------------|--------|--------------|
| Project Type R&D Signal | No | 0.0 | 2 | 0.0 |
| Language Flags in Description | No | 0.0 | 2 | 0.0 |
| Absence of Disqualifying Work | Yes | 1.0 | -5 | -5.0 |
| **Total** | | | | **-5.0** |

**Final QRE Percentage:** 0.0% (negative scores are clamped at 0)  
**R&D Potential:** Low

### Stage 2 Scenarios

**Criteria for Stage 2:**
- Role-Weighted Effort (weight: 5)
- Absence of Disqualifying Work (weight: -5)

#### Scenario 2A: Optimistic Assessment
| Criterion | Response | Fuzzy Score | Weight | Contribution |
|-----------|----------|-------------|--------|--------------|
| Role-Weighted Effort | Yes | 1.0 | 5 | 5.0 |
| Absence of Disqualifying Work | No | 0.0 | -5 | 0.0 |
| **Total** | | | | **5.0** |

**Final QRE Percentage:** 14.3% (5.0 * 2.86)  
**R&D Potential:** Low

#### Scenario 2B: Moderate Assessment
| Criterion | Response | Fuzzy Score | Weight | Contribution |
|-----------|----------|-------------|--------|--------------|
| Role-Weighted Effort | Maybe | 0.5 | 5 | 2.5 |
| Absence of Disqualifying Work | Maybe | 0.5 | -5 | -2.5 |
| **Total** | | | | **0.0** |

**Final QRE Percentage:** 0.0% (0.0 * 20%)  
**R&D Potential:** Low

#### Scenario 2C: Pessimistic Assessment
| Criterion | Response | Fuzzy Score | Weight | Contribution |
|-----------|----------|-------------|--------|--------------|
| Role-Weighted Effort | No | 0.0 | 5 | 0.0 |
| Absence of Disqualifying Work | Yes | 1.0 | -5 | -5.0 |
| **Total** | | | | **-5.0** |

**Final QRE Percentage:** 0.0% (negative scores are clamped at 0)  
**R&D Potential:** Low

### Stage 5 Scenarios (Most Complex Stage)

**Criteria for Stage 5:**
- Technical Advancement Evidence (weight: 3)
- Experiments or Trials (weight: 2)
- Technical Barriers Solved (weight: 3)
- Absence of Disqualifying Work (weight: -5)

#### Scenario 5A: Optimistic Assessment
| Criterion | Response | Fuzzy Score | Weight | Contribution |
|-----------|----------|-------------|--------|--------------|
| Technical Advancement Evidence | Yes | 1.0 | 3 | 3.0 |
| Experiments or Trials | Yes | 1.0 | 2 | 2.0 |
| Technical Barriers Solved | Yes | 1.0 | 3 | 3.0 |
| Absence of Disqualifying Work | No | 0.0 | -5 | 0.0 |
| **Total** | | | | **8.0** |

**Final QRE Percentage:** 24.64% (8.0 * 3.08)  
**R&D Potential:** Medium

#### Scenario 5B: Moderate Assessment
| Criterion | Response | Fuzzy Score | Weight | Contribution |
|-----------|----------|-------------|--------|--------------|
| Technical Advancement Evidence | Yes | 1.0 | 3 | 3.0 |
| Experiments or Trials | Maybe | 0.5 | 2 | 1.0 |
| Technical Barriers Solved | Maybe | 0.5 | 3 | 1.5 |
| Absence of Disqualifying Work | Maybe | 0.5 | -5 | -2.5 |
| **Total** | | | | **3.0** |

**Final QRE Percentage:** 9.24% (3.0 * 3.08)  
**R&D Potential:** Low

#### Scenario 5C: Pessimistic Assessment
| Criterion | Response | Fuzzy Score | Weight | Contribution |
|-----------|----------|-------------|--------|--------------|
| Technical Advancement Evidence | No | 0.0 | 3 | 0.0 |
| Experiments or Trials | No | 0.0 | 2 | 0.0 |
| Technical Barriers Solved | No | 0.0 | 3 | 0.0 |
| Absence of Disqualifying Work | Yes | 1.0 | -5 | -5.0 |
| **Total** | | | | **-5.0** |

**Final QRE Percentage:** 0.0% (negative scores are clamped at 0)  
**R&D Potential:** Low

### Full Assessment Scenario (All Stages)

If a project progresses through all stages and receives positive assessments for all criteria, the maximum possible score would be:

| Criterion | Response | Fuzzy Score | Weight | Contribution |
|-----------|----------|-------------|--------|--------------|
| Project Type R&D Signal | Yes | 1.0 | 2 | 2.0 |
| Language Flags in Description | Yes | 1.0 | 2 | 2.0 |
| Role-Weighted Effort | Yes | 1.0 | 5 | 5.0 |
| Scope Breadth from Technical Document | Yes | 1.0 | 2 | 2.0 |
| Uncertainty from Questionnaire | Yes | 1.0 | 4 | 4.0 |
| Technical Advancement Evidence | Yes | 1.0 | 3 | 3.0 |
| Experiments or Trials | Yes | 1.0 | 2 | 2.0 |
| Technical Barriers Solved | Yes | 1.0 | 3 | 3.0 |
| Innovation in Interview | Yes | 1.0 | 3 | 3.0 |
| Absence of Disqualifying Work | No | 0.0 | -5 | 0.0 |
| **Total** | | | | **26.0** |

**Final QRE Percentage:** 162.5% (26.0 * 6.25)  
**R&D Potential:** High

This demonstrates that with all positive responses, the total score is 26.0, which when multiplied by the Stage 6 multiplier (6.25) results in a final QRE percentage of 162.5%. This corresponds to a "High" R&D potential. This high percentage reflects the fact that this scenario includes all criteria from all stages, which would not occur in a real assessment where only the criteria applicable to the current stage would be used. The presence of disqualifying work (a "Yes" response to that criterion) would significantly reduce the score due to its negative weight.

## Conclusion

The R&D assessment process uses a staged approach to evaluate projects for R&D qualification. By combining project data, LLM-based assessment, and fuzzy logic scoring, the system provides a comprehensive evaluation of a project's R&D potential. The results are stored in the database for reporting and tracking purposes.

The stage multipliers (2.5 for Stage 1, 2.86 for Stage 2, 3.125 for Stage 3, 3.18 for Stage 4, 3.08 for Stage 5, and 6.25 for Stage 6) are calculated as the maximum QRE potential divided by the maximum achievable score for each stage. For example, in Stage 1, the maximum achievable score is 4 and the maximum QRE potential is 10%, so the multiplier is 2.5 (10/4 = 2.5). These multipliers are used to convert the raw score to a final QRE percentage. As a project progresses through the stages and more data becomes available for assessment, the maximum QRE potential increases, allowing for higher potential QRE percentages. This progressive approach rewards projects that have more comprehensive documentation and evidence of R&D activities.

The mock scenarios demonstrate how different response patterns affect the final score and highlight the importance of each criterion in the overall assessment. The negative weight of the "Absence of Disqualifying Work" criterion serves as a significant penalty for projects that exhibit characteristics incompatible with R&D classification.
