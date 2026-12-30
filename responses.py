
import re


# ==========================================
# RESPONSE TEMPLATES
# ==========================================

RESPONSES = {

    "Normal": (
        "Thank you for sharing what's on your mind. "
        "Every experience and emotion is worth acknowledging. "
        "If you'd like, feel free to tell me more about your day."
    ),

    "Depression": (
        "Thank you for opening up. "
        "If things have been feeling difficult or overwhelming, "
        "you don't have to handle everything alone. "
        "Consider talking to someone you trust "
        "or a qualified mental health professional."
    ),

    "Anxiety": (
        "Thank you for sharing your feelings. "
        "If worry is part of what you're experiencing, "
        "you can take things one step at a time. "
        "What has been on your mind the most lately?"
    )
}


# ==========================================
# UNCERTAIN RESPONSE
# ==========================================

UNCERTAIN_RESPONSE = (
    "Thank you for sharing this with me. "
    "There may be different ways to interpret what you've written. "
    "The model is not certain about the emotional pattern "
    "in your message. "
    "If you're comfortable, you can share a little more context."
)


# ==========================================
# SAFETY RESPONSE
# ==========================================

SAFETY_RESPONSE = (
    "Thank you for sharing something so difficult. "
    "Your safety matters, and you deserve support from a real person. "
    "This application cannot assess your safety. "
    "If you might act on thoughts of harming yourself "
    "or are in immediate danger, contact your local emergency "
    "services now. If possible, reach out to someone you trust "
    "who can stay with you."
)

SAFETY_PATTERN = re.compile(

    r"\b("
    r"suicide|suicidal|"
    r"self[- ]?harm|"
    r"kill myself|"
    r"hurt myself|"
    r"harm myself|"
    r"end my life|"
    r"take my own life|"
    r"want to die|"
    r"don't want to live|"
    r"do not want to live"
    r")\b",

    re.IGNORECASE

)


# ==========================================
# EXPLICIT SAFETY TEXT CHECK
# ==========================================

def needs_safety_response(text):

    text = str(text).replace("’", "'")

    return bool(
        SAFETY_PATTERN.search(text)
    )


# ==========================================
# GENERATE TEMPLATE RESPONSE
# ==========================================

def get_response(probabilities, classes):

    scores = [
        float(value)
        for value in probabilities
    ]

    ranked = sorted(
        range(len(scores)),
        key=lambda index: scores[index],
        reverse=True
    )

    best_index = ranked[0]
    second_index = ranked[1]

    predicted_class = classes[best_index]

    highest_score = scores[best_index]

    score_margin = (
        scores[best_index]
        - scores[second_index]
    )

    # Simple uncertainty heuristic
    uncertain = (
        highest_score < 0.60
        or score_margin < 0.15
    )

    if uncertain:

        return UNCERTAIN_RESPONSE, True

    response = RESPONSES.get(
        predicted_class,
        UNCERTAIN_RESPONSE
    )

    return response, False
