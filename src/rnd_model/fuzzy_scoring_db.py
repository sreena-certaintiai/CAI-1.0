from src.rnd_model.criteria_config import CRITERIA_WEIGHTS

# Maximum achievable scores for each stage (extracted from STAGE_MULTIPLIERS comments)
MAX_SCORES_BY_STAGE = {
    1: 4,   # Stage 1: max score 4
    2: 7,   # Stage 2: max score 7
    3: 8,   # Stage 3: max score 8
    4: 11,  # Stage 4: max score 11
    5: 13,  # Stage 5: max score 13
    6: 8    # Stage 6: max score 8
}

# Maximum QRE percentages for each stage (extracted from STAGE_MULTIPLIERS comments)
MAX_QRE_BY_STAGE = {
    1: 10,  # Stage 1: max QRE 10%
    2: 20,  # Stage 2: max QRE 20%
    3: 25,  # Stage 3: max QRE 25%
    4: 35,  # Stage 4: max QRE 35%
    5: 40,  # Stage 5: max QRE 40%
    6: 50   # Stage 6: max QRE 50%
}

def max_score_for_stage(stage):
    """
    Returns the maximum achievable score for a given stage.
    """
    return MAX_SCORES_BY_STAGE.get(stage, 4)  # Default to stage 1 max score if stage not found

FUZZY_MAPPING = {
    "Yes": 1.0,
    "Maybe": 0.5,
    "No": 0.0,
    "NA": 0.0,
    None: 0.0
}

# Stage multipliers calculated as max_qre_potential / max_achievable_score for each stage
STAGE_MULTIPLIERS = {
    1: 3.75,  # Stage 1: max score 4, max QRE 10% -> 15/4 = 3.75
    2: 3.5714, # Stage 2: max score 7, max QRE 20% -> 25/7 = 3.5714
    3: 4.375,# Stage 3: max score 8, max QRE 25% -> 35/8 = 4.375
    4: 3.636, # Stage 4: max score 11, max QRE 35% -> 40/11 = 3.636
    5: 3.461, # Stage 5: max score 13, max QRE 40% -> 45/13 = 3.461
    6: 7.5  # Stage 6: max score 8, max QRE 50% -> 60/8 = 7.5
}

def predict_rnd_from_assessment_answers(assessment_answers):
    try:
        total_score = 0
        detailed_breakdown = {}

        # Determine the stage from the first criterion's info
        # Default to stage 1 if no stage information is available
        stage = 1
        if assessment_answers:
            first_criterion = next(iter(assessment_answers))
            stage = assessment_answers[first_criterion].get("stage", 1)

        # Get the maximum QRE percentage for this stage
        max_qre = MAX_QRE_BY_STAGE.get(stage, 10)  # Default to 10% if stage not found

        for criterion, info in assessment_answers.items():
            answer = info.get("answer", "NA")
            weight = CRITERIA_WEIGHTS.get(criterion, 0)
            fuzzy_score = FUZZY_MAPPING.get(answer, 0.0)
            contribution = fuzzy_score * weight
            total_score += contribution
            # Extract stage fields from info
            stage_fields = {}
            for stage_num in range(1, 7):
                stage_key = f"stage_{stage_num}"
                stage_fields[stage_key] = info.get(stage_key, 0)

            detailed_breakdown[criterion] = {
                "stage": info.get("stage", None),  # Keep for backward compatibility
                "answer": answer,
                "fuzzy_score": fuzzy_score,
                "weight": weight,
                "contribution": round(contribution, 2),
                **stage_fields  # Add individual stage fields
            }

        # Account for the minimum score of -5 by normalizing the score range
        # Then scale to the maximum QRE percentage for this stage
        normalized_score = (total_score + 5) / (5 + max_score_for_stage(stage))  # Normalize to [0,1]
        final_qre = max(0, normalized_score * max_qre)  # Scale to max QRE percentage for this stage

        return {
            "final_qre_percent": round(final_qre),
            "detailed_breakdown": detailed_breakdown,
            "stage": stage,
            "max_qre_percent": max_qre
        }
    except Exception as e:
        print(f"Error in fuzzy scoring: {e}")
        return None
