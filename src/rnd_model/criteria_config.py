"""
Configuration file for R&D assessment criteria.
This file combines criteria weights, stage mapping, and question text.
"""

# Combined criteria configuration with weights, applicable stages, and question text
RND_CRITERIA = {
    "Project Type R&D Signal": {
        "weight": 2,
        "stage_1": 1,
        "stage_2": 0,
        "stage_3": 0,
        "stage_4": 0,
        "stage_5": 0,
        "stage_6": 0,
        "question": "Does the project description indicate that it involves research or development activities?"
    },
    "Language Flags in Description": {
        "weight": 2,
        "stage_1": 1,
        "stage_2": 1,
        "stage_3": 1,
        "stage_4": 1,
        "stage_5": 1,
        "stage_6": 1,
        "question": "Do the project documents explicitly mention research, prototyping, experimentation, or innovation keywords?"
    },
    "Role-Weighted Effort": {
        "weight": 5,
        "stage_1": 0,
        "stage_2": 1,
        "stage_3": 0,
        "stage_4": 0,
        "stage_5": 0,
        "stage_6": 0,
        "question": "Is a significant portion of effort allocated to technical  roles (engineers, architects, scientists, etc)?"
    },
    "Technical Documentation": {
        "weight": 2,
        "stage_1": 0,
        "stage_2": 0,
        "stage_3": 1,
        "stage_4": 0,
        "stage_5": 0,
        "stage_6": 0,
        "question": "Does the summary cover broad or complex technical suggesting novel work?"
    },
    "Uncertainty": {
        "weight": 4,
        "stage_1": 0,
        "stage_2": 0,
        "stage_3": 1,
        "stage_4": 1,
        "stage_5": 0,
        "stage_6": 0,
        "question": "Do the summary indicate technical uncertainty being addressed?"
    },
    "Technical Advancement": {
        "weight": 3,
        "stage_1": 0,
        "stage_2": 0,
        "stage_3": 0,
        "stage_4": 1,
        "stage_5": 1,
        "stage_6": 0,
        "question": "Is there evidence that the project aims to advance technology beyond current capabilities?"
    },
    "Experiments or Trials": {
        "weight": 2,
        "stage_1": 0,
        "stage_2": 0,
        "stage_3": 0,
        "stage_4": 1,
        "stage_5": 1,
        "stage_6": 0,
        "question": "Are planned or ongoing experiments or trials documented for the project?"
    },
    "Technical Barriers Solved": {
        "weight": 3,
        "stage_1": 0,
        "stage_2": 0,
        "stage_3": 0,
        "stage_4": 0,
        "stage_5": 1,
        "stage_6": 1,
        "question": "Does the project address or overcome meaningful technical barriers?"
    },
    "Innovation": {
        "weight": 3,
        "stage_1": 0,
        "stage_2": 0,
        "stage_3": 0,
        "stage_4": 0,
        "stage_5": 1,
        "stage_6": 1,
        "question": "Does the content reveal innovative methods or unique approaches?"
    },
    "Absence of Disqualifying Work": {
        "weight": -5,
        "stage_1": 1,
        "stage_2": 1,
        "stage_3": 1,
        "stage_4": 1,
        "stage_5": 1,
        "stage_6": 1,
        "question": "Is there any indication of routine work that might disqualify the project from being considered R&D?"
    }
}

# Helper function to get criteria weights
def get_criteria_weights():
    """
    Returns a dictionary of criteria names and their weights.
    """
    return {criterion: config["weight"] for criterion, config in RND_CRITERIA.items()}

# Helper function to get stage criteria
def get_stage_criteria():
    """
    Returns a dictionary mapping stages to lists of applicable criteria.
    """
    stage_criteria = {}
    for criterion, config in RND_CRITERIA.items():
        for stage_num in range(1, 7):
            stage_key = f"stage_{stage_num}"
            if config.get(stage_key, 0) == 1:
                if stage_num not in stage_criteria:
                    stage_criteria[stage_num] = []
                stage_criteria[stage_num].append(criterion)
    return stage_criteria

# Helper function to get question text for a criterion
def get_question_for_criterion(criterion):
    """
    Returns the question text for a given criterion.
    """
    return RND_CRITERIA.get(criterion, {}).get("question", "")

# For backward compatibility
CRITERIA_WEIGHTS = get_criteria_weights()
STAGE_CRITERIA = get_stage_criteria()
