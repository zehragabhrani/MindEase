# ================= IMPORTS =================
import os
import re
import random
import pickle
import tempfile
import traceback
from collections import Counter

import matplotlib.pyplot as plt
import streamlit as st
from groq import Groq
from textblob import TextBlob
from dotenv import load_dotenv
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer

load_dotenv()

BASE_DIR = os.path.dirname(os.path.abspath(__file__))


def get_groq_api_key():
    """Return Groq API key from environment variables or Streamlit secrets."""
    api_key = os.getenv("GROQ_API_KEY")
    if api_key:
        return api_key.strip()
    try:
        secret_key = st.secrets.get("GROQ_API_KEY")
        if secret_key:
            return str(secret_key).strip()
    except Exception:
        pass
    return None


def get_groq_client():
    """Initialize Groq client lazily only when an API key is configured."""
    api_key = get_groq_api_key()
    if not api_key:
        return None
    return Groq(api_key=api_key)

st.set_page_config(
    page_title="MindEase AI",
    page_icon="🧠",
    layout="centered"
)
st.markdown("""
<style>
/* Background */
body {
    background-color: #0e1117;
}

/* Chat container spacing */
.block-container {
    padding-top: 2rem;
}

/* User message */
.user-msg {
    background-color: #262730;
    padding: 12px 16px;
    border-radius: 12px;
    margin: 8px 0;
    text-align: right;
    color: white;
}

/* Bot message */
.bot-msg {
    background-color: #1f6feb;
    padding: 12px 16px;
    border-radius: 12px;
    margin: 8px 0;
    color: white;
}

/* Input box */
.stTextInput > div > div > input {
    background-color: #262730;
    color: white;
    border-radius: 10px;
}

/* Buttons */
.stButton button {
    border-radius: 10px;
}
</style>
""", unsafe_allow_html=True)

# ================= LOAD MODEL =================
@st.cache_resource
def load_artifacts():
    model_path = os.path.join(BASE_DIR, "models", "emotion_model.pkl")
    vectorizer_path = os.path.join(BASE_DIR, "models", "vectorizer.pkl")
    with open(model_path, "rb") as f:
        loaded_model = pickle.load(f)
    with open(vectorizer_path, "rb") as f:
        loaded_vectorizer = pickle.load(f)
    return loaded_model, loaded_vectorizer


model, vectorizer = load_artifacts()

if "chat_history" not in st.session_state:
    st.session_state.chat_history = []
# ================= CLEAN TEXT =================
def clean_text(text):
    text = text.lower()
    text = re.sub(r"[^a-zA-Z\s]", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text

# ================= INTENSITY =================
def get_intensity(text, emotion):
    text_clean = clean_text(text)
    polarity = TextBlob(text_clean).sentiment.polarity

    crisis_keywords = [
        "cant handle this anymore","suicidal","want to die",
        "tired of everything","broken","hopeless","worthless"
    ]

    for word in crisis_keywords:
        if word in text_clean:
            return "High"

    if emotion in ["joy", "love"]:
        return "Low"

    if polarity >= -0.3:
        level = "Low"
    elif -0.6 < polarity < -0.3:
        level = "Medium"
    else:
        level = "High"

    if emotion in ["anger", "fear"] and level == "Low":
        level = "Medium"

    return level

# ================= PREDICTION =================
def predict_emotion_intensity(text):
    cleaned = clean_text(text)
    vectorized = vectorizer.transform([cleaned])
    emotion = model.predict(vectorized)[0]
    intensity = get_intensity(text, emotion)
    return emotion, intensity

# ================= MEMORY =================
conversation_history = []
if "emotion_history" not in st.session_state:
    st.session_state.emotion_history = []

def update_memory(user_text, emotion, intensity):
    st.session_state.emotion_history.append({
        "emotion": emotion,
        "intensity": intensity
    })

def analyze_emotional_trend():
    history = st.session_state.emotion_history

    if len(history) < 2:
        return None

    last_emotion = history[-1]["emotion"]
    last_intensity = history[-1]["intensity"]

    # Check last 3 interactions
    recent = history[-3:]

    # 🔁 Repeated emotion detection
    same_count = sum(1 for e in recent if e["emotion"] == last_emotion)
    if same_count >= 2:
        return "repeated"

    # 📈 Intensifying emotion detection
    if len(recent) >= 2:
        prev_intensity = recent[-2]["intensity"]

        if prev_intensity == "Medium" and last_intensity == "High":
            return "intensifying"

        if prev_intensity == "Low" and last_intensity == "Medium":
            return "intensifying"

    return None
# ================= MEMORY FOR VARIATION =================
last_used = {
    "opening": None,
    "middle": None,
    "support": None,
    "question": None,
    "structure": None
}

def choose_different(options, key):
    global last_used
    choice = random.choice(options)
    while choice == last_used[key]:
        choice = random.choice(options)
    last_used[key] = choice
    return choice


# ================= KEYWORD EXTRACTION =================
def extract_keywords(text):
    text = text.lower()

    ignore_words = [
        # English fillers
        "feel","feeling","very","really","just","like","have","been",
        "today","about","with","that","this","completely","slightly",
        "extremely","totally","everything","things","people",

        # Roman Urdu fillers
        "mujhe","mera","meri","hai","ho","raha","rahi","hain",
        "tha","thi","the","kar","karta","karti","karna",
        "ko","ke","ki","ka","mein","main","se","par",
        "bohot","zyada","kam","abhi","yeh","wo","is","us"
    ]

    words = re.findall(r'\b[a-z]{3,}\b', text)

    # STEP 1: remove useless words
    filtered = [w for w in words if w not in ignore_words]

    # STEP 2: priority emotional words
    priority_words = [
        "bura","sad","tired","thak","thaka","thaki","broken",
        "akela","alone","gussa","angry","dar","scared",
        "khush","happy","stress","tension","anxious"
    ]

    for word in filtered:
        if word in priority_words:
            return [word]

    # STEP 3: fallback
    return filtered[:2] if filtered else []



# ================= RESPONSE ENGINE =================
def generate_dynamic_response(user_text, emotion, intensity):

    keywords = extract_keywords(user_text)

    # ================= SADNESS =================
    if emotion == "sadness":

        if keywords:
            openings = [
                f"It sounds like you're feeling {keywords[0]}, and that can be really heavy",
                f"I can hear that feeling {keywords[0]} is affecting you deeply",
                f"It seems like this sense of {keywords[0]} has been difficult for you",
                f"From what you're saying, feeling {keywords[0]} can be exhausting",
                f"It sounds like you're dealing with something like {keywords[0]}",
                f"It seems like {keywords[0]} has been weighing on you",
                f"I can sense that feeling {keywords[0]} has been hard for you",
                f"It sounds like you're going through something involving {keywords[0]}",
                f"There’s something about feeling {keywords[0]} that feels significant here",
                f"It seems like {keywords[0]} has been affecting you deeply"
            ]
        else:
            openings = [
                "It sounds like this has been really difficult for you",
                "I can hear how heavy this feels",
                "It seems like something has been weighing on you deeply",
                "From what you're saying, this feels emotionally exhausting",
                "It sounds like you're carrying a lot inside",
                "There’s a quiet heaviness in what you're describing",
                "It feels like this has been sitting with you for a while",
                "I can sense how drained you might be feeling",
                "It seems like this has taken an emotional toll on you",
                "There’s a depth to this sadness that feels significant"
            ]

        reflections = [
            "Sometimes when sadness stays for a while, it can make everything feel heavier than it actually is",
            "When emotions build up like this, our thoughts can start becoming more negative",
            "It can sometimes make it feel like things won’t improve, even if that’s not completely true",
            "When you're feeling this low, even small things can feel overwhelming",
            "It can create a sense of being stuck or drained",
            "When sadness lingers, it can slowly drain your energy",
            "It can affect how you see things around you",
            "It can make even simple tasks feel difficult",
            "It can bring a sense of emotional exhaustion",
            "It can make everything feel heavier than usual"
        ]

        if keywords:
            reflections.append(
                f"When you feel {keywords[0]} like this, it can affect how you see everything"
            )

        cbt_actions = [
            "You might try focusing on just one small task right now instead of everything at once",
            "It could help to write down what’s on your mind to make it feel less overwhelming",
            "Taking a short break or even a few deep breaths might help reduce the intensity a little",
            "You could try gently questioning the thought that is making this feel heavier",
            "It might help to shift your attention to something small but manageable",
            "You don’t have to solve everything at once, just one step is enough",
            "Even doing something small for yourself right now can make a difference",
            "You could try talking to someone you trust about this",
            "Try to notice one small thing that feels slightly okay around you",
            "It might help to remind yourself that this feeling can pass with time"
        ]

        questions = [
            "What feels most overwhelming right now?",
            "Do you want to share what has been bothering you the most?",
            "When did this start feeling this intense?",
            "Is there something specific that triggered this?",
            "What has been on your mind lately?",
            "Would you like to talk more about it?",
            "What part of this feels the hardest?",
            "Has something been building up over time?",
            "What has been affecting you the most recently?",
            "Do you feel like sharing more about this?"
        ]

    # ================= ANGER =================
    elif emotion == "anger":

        openings = [
            "It sounds like something really frustrated you",
            "I can sense how strongly this affected you",
            "It seems like something crossed a line for you",
            "From the way you're describing it, this felt upsetting",
            "It sounds like you felt deeply irritated",
            "There’s intensity in what you're expressing",
            "It seems like this situation triggered something strong",
            "I can feel the tension behind your words",
            "It sounds like this didn’t sit right with you",
            "It feels like something important was affected here"
        ]

        reflections = [
            "When something feels unfair, anger can rise quickly",
            "When boundaries are crossed, that reaction can feel intense",
            "When we feel unheard, frustration can build inside",
            "When something hurts, it can turn into anger",
            "When expectations are broken, it can create emotional tension",
            "Anger often carries something deeper behind it",
            "It can build up when something feels wrong",
            "It can be a reaction to feeling disrespected",
            "It can come from unmet expectations",
            "It can grow when things feel out of control"
        ]

        cbt_actions = [
            "It might help to pause for a moment before reacting",
            "Taking a few deep breaths can help reduce the intensity slightly",
            "You could try identifying what exactly triggered this reaction",
            "It might help to step back and look at the situation from another angle",
            "Writing down what happened can sometimes bring clarity",
            "You could try expressing this calmly when you feel ready",
            "Focusing on what you can control might help",
            "Taking a short break from the situation could help",
            "It might help to ask what outcome you actually want here",
            "You can try releasing this tension through some activity"
        ]

        questions = [
            "What exactly triggered this feeling?",
            "What part of it bothered you the most?",
            "Has this been building up for some time?",
            "What do you wish had happened instead?",
            "What are you feeling now after it happened?",
            "Has something similar happened before?",
            "What made this feel unfair?",
            "How did you react in that moment?",
            "What would you want to change about it?",
            "Do you want to talk more about it?"
        ]

    # ================= FEAR =================
    elif emotion == "fear":

        openings = [
            "It sounds like you're feeling anxious about something",
            "I can sense some uncertainty in what you're describing",
            "It seems like something is making you uneasy",
            "There’s a sense of worry in what you're saying",
            "It sounds like this situation feels uncertain",
            "It feels like something is making you uncomfortable",
            "It seems like you're dealing with some anxiety",
            "I can hear concern in what you're sharing",
            "It sounds like something is stressing you out",
            "There’s a feeling of unease in your words"
        ]

        reflections = [
            "When things feel uncertain, our mind often jumps to worst-case scenarios",
            "Fear can make situations seem more overwhelming than they actually are",
            "It can cause your thoughts to spiral quickly",
            "Sometimes our brain tries to prepare us by imagining negative outcomes",
            "This kind of worry is actually a very natural response",
            "It can make everything feel unpredictable",
            "It can make situations feel harder than they are",
            "It can create tension in your thoughts",
            "It can increase stress levels quickly",
            "It can affect how you process situations"
        ]

        cbt_actions = [
            "It might help to focus on what you actually know instead of what might happen",
            "Try breaking the situation into smaller, manageable parts",
            "You could try grounding yourself by focusing on your surroundings",
            "Taking slow deep breaths can help calm your system",
            "It might help to challenge the worst-case thought gently",
            "You could try writing down your worries and reviewing them logically",
            "Focusing on what you can control might reduce the anxiety",
            "You don’t need to solve everything right now",
            "Try bringing your attention back to the present moment",
            "Even small steps forward can reduce uncertainty"
        ]

        questions = [
            "What part of this feels most uncertain?",
            "What worries you the most about this?",
            "Has something similar happened before?",
            "What would make this feel more manageable?",
            "What keeps coming back to your mind?",
            "What are you most concerned about?",
            "What feels hardest to deal with?",
            "Is there something specific causing this?",
            "How has this been affecting you?",
            "Do you want to talk more about it?"
        ]

    # ================= LOVE =================
    elif emotion == "love":

        openings = [
            "It sounds like this means a lot to you",
            "There’s warmth in what you're sharing",
            "It feels like something meaningful is happening",
            "It sounds like you feel deeply connected",
            "This seems emotionally important to you",
            "It sounds like you care deeply",
            "There’s sincerity in what you're saying",
            "It feels like this connection matters to you",
            "It sounds like you're emotionally invested",
            "There’s a strong feeling here"
        ]

        reflections = [
            "When we care deeply, emotions can feel stronger",
            "Connection can influence how we think and feel",
            "It can make us more vulnerable as well",
            "Strong emotional bonds can shape our perspective",
            "It’s natural to feel deeply in such situations",
            "It can create meaningful emotional experiences",
            "It can affect your thoughts and actions",
            "It can deepen your emotional awareness",
            "It can influence your decisions",
            "It can bring both comfort and vulnerability"
        ]

        cbt_actions = [
            "It might help to reflect on what this connection means to you",
            "You could try expressing your feelings clearly",
            "Understanding your expectations might help",
            "It might help to balance emotions with clarity",
            "Taking things step by step can help you process this better",
            "You could reflect on what you truly want from this",
            "It might help to communicate openly",
            "Try to stay aware of your emotional boundaries",
            "You can take time to understand your feelings deeply",
            "Clarity often comes with patience"
        ]

        questions = [
            "What makes this important to you?",
            "How did you realize this feeling?",
            "What do you appreciate most about it?",
            "What do you hope happens next?",
            "How does this make you feel right now?",
            "What part feels strongest?",
            "What do you value about this?",
            "How has this affected you?",
            "What are you hoping for?",
            "Do you want to share more?"
        ]

    # ================= SURPRISE =================
    else:

        openings = [
            "It sounds like that was unexpected",
            "That seems like it caught you off guard",
            "It sounds like something surprising happened",
            "That moment seems sudden",
            "It feels like that wasn’t anticipated",
            "That seems to have happened quickly",
            "It sounds like that took you by surprise",
            "That seems like a sudden shift",
            "It feels like that changed things quickly",
            "That sounds unexpected"
        ]

        reflections = [
            "Unexpected events can shift emotions quickly",
            "It can take time to process sudden changes",
            "Surprises can feel confusing at first",
            "Our mind needs time to understand sudden events",
            "It’s natural to pause and reflect in such moments",
            "It can feel disorienting initially",
            "It can change how you feel quickly",
            "It can create mixed emotions",
            "It can take time to settle",
            "It can be hard to process immediately"
        ]

        cbt_actions = [
            "It might help to take a moment and process what happened",
            "You could try reflecting on how it affected you",
            "Breaking it down might make it easier to understand",
            "You can take your time to make sense of it",
            "It might help to talk it through with someone",
            "Writing about it could bring clarity",
            "Try focusing on what you understand so far",
            "You don’t need immediate answers",
            "Give yourself time to process this",
            "Clarity often comes step by step"
        ]

        questions = [
            "What surprised you the most?",
            "How did you react in that moment?",
            "What are you feeling about it now?",
            "Did it change anything for you?",
            "How are you making sense of it?",
            "What stood out the most?",
            "What are your thoughts now?",
            "Did it affect your plans?",
            "What feels different now?",
            "Do you want to talk more about it?"
        ]

    # ================= BUILD RESPONSE =================

    opening = random.choice(openings)
    reflection = random.choice(reflections)
    action = random.choice(cbt_actions)
    question = random.choice(questions)

    use_question = random.choice([True, False])

    if use_question:
        response = f"{opening}. {reflection}. {action}. {question}"
    else:
        response = f"{opening}. {reflection}. {action}."

    return {
        "emotion": emotion,
        "intensity": intensity,
        "response": response
    }

def detect_language(text):
    text = text.lower()

    roman_urdu_words = [
        "hai","nahi","mujhe","mera","meri","kyun","kya","kaise",
        "acha","bura","bohot","zyaada","kam","lag","raha","rahi",
        "hun","hoon","tha","thi","kar","karna","karta","karti",
        "gaya","gayi","se","ke","ko","mein","main","tum","aap"
    ]

    words = text.split()

    count = sum(1 for word in words if word in roman_urdu_words)

    # ✅ STRICT RULE
    if count >= 2:
        return "roman_urdu"
    else:
        return "english"

# ================= IMPROVED ROMAN URDU RESPONSE =================

def generate_roman_urdu_response(user_text, emotion, intensity):

    keywords = extract_keywords(user_text)

    # ================= SADNESS =================
    if emotion == "sadness":

        if keywords:
            openings = [
                f"Lagta hai ke aap {keywords[0]} feel kar rahe hain aur yeh kaafi heavy ho sakta hai",
                f"Mujhe lag raha hai ke aap {keywords[0]} mehsoos kar rahe hain",
                f"Aisa lagta hai ke {keywords[0]} feeling aapko affect kar rahi hai",
                f"Lagta hai ke {keywords[0]} aapke liye mushkil ho raha hai",
                f"Aap jo {keywords[0]} feel kar rahe hain wo asaan nahi hota",
                f"Lagta hai ke {keywords[0]} aap par weight daal raha hai",
                f"Aisa lag raha hai ke aap {keywords[0]} mehsoos kar rahe hain",
                f"Lagta hai ke yeh {keywords[0]} feeling strong ho gayi hai",
                f"Aapka {keywords[0]} feel karna kaafi heavy lag raha hai",
                f"Lagta hai ke aap is waqt {keywords[0]} feel kar rahe hain"
            ]
        else:
            openings = [
                "Lagta hai ke yeh aap ke liye kaafi heavy ho gaya hai",
                "Mujhe lag raha hai ke aap emotionally thak gaye hain",
                "Aap jo feel kar rahe hain wo asaan nahi hota",
                "Lagta hai ke aap par kaafi emotional pressure hai",
                "Aap kaafi heavy feel kar rahe hain",
                "Yeh situation aapke liye mushkil lag rahi hai",
                "Lagta hai ke aap emotionally drain ho gaye hain",
                "Aapka haal sun kar lagta hai ke yeh asaan nahi hai",
                "Lagta hai ke yeh feeling aapko affect kar rahi hai",
                "Aap kaafi emotionally burdened lag rahe hain"
            ]

        reflections = [
            "Jab sadness zyada der tak rehti hai to sab kuch heavy lagne lagta hai",
            "Aise emotions insaan ko mentally thaka dete hain",
            "Kabhi kabhi lagta hai ke cheezein better nahi hongi",
            "Is tarah ke feelings energy ko drain kar dete hain",
            "Yeh aapko andar se thaka deta hai",
            "Yeh aapke thoughts ko negative bana sakta hai",
            "Aise waqt mein choti cheezein bhi mushkil lagti hain",
            "Yeh situation overwhelming lag sakti hai",
            "Yeh feeling aapko akela mehsoos karwa sakti hai",
            "Yeh sab kuch zyada bhaari bana deta hai"
        ]

        if keywords:
            reflections.append(f"Jab aap {keywords[0]} feel karte hain to sab kuch aur heavy lag sakta hai")

        cbt_actions = [
            "Aap ek choti si cheez par focus karne ki koshish kar sakte hain",
            "Aap apne thoughts likh kar dekh sakte hain",
            "Thodi der break lena ya deep breaths lena madad kar sakta hai",
            "Aap is thought ko gently question karne ki koshish kar sakte hain",
            "Aap kisi trusted person se baat kar sakte hain",
            "Aapko sab kuch ek saath solve karne ki zarurat nahi hai",
            "Choti si progress bhi enough hoti hai",
            "Aap apna focus kisi manageable cheez par shift kar sakte hain",
            "Aap thoda rest le kar apne aap ko calm kar sakte hain",
            "Aap apne aap ko time de sakte hain"
        ]

        questions = [
            "Kya aap batana chahenge ke kya ho raha hai?",
            "Sab se zyada kya cheez aapko disturb kar rahi hai?",
            "Yeh kab se feel ho raha hai?",
            "Kya koi specific cheez hui hai?",
            "Kya aap aur share karna chahenge?",
            "Aapko sab se zyada kya heavy lag raha hai?",
            "Kya yeh feeling barh rahi hai?",
            "Kya aap iske baare mein aur baat karna chahenge?",
            "Kya aapko lagta hai kuch trigger hua hai?",
            "Aap abhi kya feel kar rahe hain?"
        ]

    # ================= ANGER =================
    elif emotion == "anger":

        openings = [
            "Lagta hai ke kisi cheez ne aapko kaafi frustrate kiya hai",
            "Aap clearly upset lag rahe hain",
            "Lagta hai ke kuch aisa hua jo aapko pasand nahi aaya",
            "Aapki baaton se lagta hai ke aap irritate ho rahe hain",
            "Lagta hai ke yeh situation aapko disturb kar rahi hai",
            "Aap kaafi gussa feel kar rahe hain",
            "Lagta hai ke kuch unfair laga aapko",
            "Yeh baat aapko deeply affect kar rahi hai",
            "Aapke words se frustration clear hai",
            "Lagta hai ke yeh cheez aapke liye important thi"
        ]

        reflections = [
            "Jab kuch unfair lagta hai to gussa aana normal hota hai",
            "Kabhi kabhi gussa kisi aur deeper feeling se aata hai",
            "Yeh tab hota hai jab expectations break hoti hain",
            "Gussa build up ho kar strong ho jata hai",
            "Yeh reaction kisi hurt ka signal ho sakta hai",
            "Yeh aapko andar se tense kar deta hai",
            "Yeh tab hota hai jab aapko ignore feel hota hai",
            "Yeh situation emotionally trigger kar sakti hai",
            "Yeh frustration dheere dheere build hota hai",
            "Yeh control lose hone ka feeling de sakta hai"
        ]

        cbt_actions = [
            "Thoda pause lena help kar sakta hai",
            "Deep breathing se intensity kam ho sakti hai",
            "Aap soch sakte hain ke exactly trigger kya tha",
            "Aap situation ko thoda distance se dekh sakte hain",
            "Aap apni feelings likh kar clarity la sakte hain",
            "Aap calmly express karne ki koshish kar sakte hain",
            "Aap focus kar sakte hain jo aap control kar sakte hain",
            "Thoda break lena helpful ho sakta hai",
            "Aap soch sakte hain ke aap kya outcome chahte hain",
            "Aap is energy ko kisi activity mein release kar sakte hain"
        ]

        questions = [
            "Kya hua tha exactly?",
            "Sab se zyada kya cheez bother kar rahi hai?",
            "Kya yeh pehle bhi hua hai?",
            "Aap kya chahte the ke alag hota?",
            "Aap ab kya feel kar rahe hain?",
            "Kya yeh build ho raha tha?",
            "Kya cheez unfair lagi?",
            "Aapne kaise react kiya?",
            "Aap kya change karna chahenge?",
            "Kya aap aur share karna chahenge?"
        ]

    # ================= FEAR =================
    elif emotion == "fear":

        openings = [
            "Lagta hai ke aap thoda anxious feel kar rahe hain",
            "Aapki baaton se lagta hai ke aap worried hain",
            "Lagta hai ke yeh situation uncertain lag rahi hai",
            "Aap uneasy feel kar rahe hain",
            "Lagta hai ke aapko tension ho rahi hai",
            "Yeh cheez aapko disturb kar rahi hai",
            "Aapko kuch unclear lag raha hai",
            "Lagta hai ke aap thoda stressed hain",
            "Yeh situation aapko anxious bana rahi hai",
            "Aap concern feel kar rahe hain"
        ]

        reflections = [
            "Jab uncertainty hoti hai to mind worst-case sochta hai",
            "Fear situations ko zyada overwhelming bana deta hai",
            "Yeh thoughts ko spiral kar deta hai",
            "Kabhi kabhi brain negative possibilities imagine karta hai",
            "Yeh ek natural response hai",
            "Yeh cheezein unpredictable lagti hain",
            "Yeh stress ko increase karta hai",
            "Yeh thoughts ko intense bana deta hai",
            "Yeh clarity ko reduce kar deta hai",
            "Yeh emotional pressure create karta hai"
        ]

        cbt_actions = [
            "Aap focus kar sakte hain jo aapko actually pata hai",
            "Situation ko choti parts mein divide kar sakte hain",
            "Aap grounding try kar sakte hain",
            "Deep breathing help kar sakti hai",
            "Worst-case thought ko challenge kar sakte hain",
            "Aap apne worries likh kar analyze kar sakte hain",
            "Control wali cheezon par focus karein",
            "Sab kuch abhi solve karna zaroori nahi hai",
            "Present moment par focus karein",
            "Choti steps lein"
        ]

        questions = [
            "Sab se zyada kya worry kar raha hai?",
            "Kya cheez uncertain lag rahi hai?",
            "Kya pehle bhi aisa hua hai?",
            "Kya isay manageable bana sakta hai?",
            "Kya bar bar mind mein aa raha hai?",
            "Kya aapko sab se zyada dar lag raha hai?",
            "Kya yeh daily affect kar raha hai?",
            "Kya koi specific concern hai?",
            "Kya aap share karna chahenge?",
            "Kya help karega?"
        ]

    # ================= LOVE =================
    elif emotion == "love":

        openings = [
            "Lagta hai ke yeh aapke liye bohot important hai",
            "Aapki baaton mein warmth hai",
            "Lagta hai ke aap deeply connected feel kar rahe hain",
            "Yeh cheez aapke liye meaningful lag rahi hai",
            "Aap clearly care karte hain",
            "Yeh connection strong lag raha hai",
            "Aap emotionally invested lag rahe hain",
            "Yeh aapke liye special lag raha hai",
            "Aapki feelings genuine lag rahi hain",
            "Yeh bond important lag raha hai"
        ]

        reflections = [
            "Jab hum deeply care karte hain to emotions strong hote hain",
            "Connection thoughts ko affect karta hai",
            "Yeh vulnerability bhi create karta hai",
            "Yeh perspective change kar deta hai",
            "Yeh natural feeling hai",
            "Yeh emotional depth dikhata hai",
            "Yeh decisions ko affect karta hai",
            "Yeh meaningful hota hai",
            "Yeh strong attachment create karta hai",
            "Yeh emotional awareness badhata hai"
        ]

        cbt_actions = [
            "Aap reflect kar sakte hain ke yeh aapke liye kya matlab rakhta hai",
            "Aap apni feelings express kar sakte hain",
            "Aap expectations samajh sakte hain",
            "Balance maintain karna help karega",
            "Step by step process karein",
            "Aap soch sakte hain aap kya chahte hain",
            "Open communication helpful ho sakta hai",
            "Boundaries maintain karein",
            "Time le kar samjhein",
            "Patience helpful hoti hai"
        ]

        questions = [
            "Yeh aapke liye kyun important hai?",
            "Aapko yeh feeling kab realize hui?",
            "Aap kya appreciate karte hain?",
            "Aap kya expect kar rahe hain?",
            "Aap ab kya feel kar rahe hain?",
            "Sab se strong kya lagta hai?",
            "Kya aap share karna chahenge?",
            "Kya aapko clarity hai?",
            "Kya change hua hai?",
            "Kya aap aur batana chahenge?"
        ]

    # ================= SURPRISE =================
    else:

        openings = [
            "Lagta hai ke yeh unexpected tha",
            "Yeh aapko surprise kar gaya lagta hai",
            "Yeh achanak hua lagta hai",
            "Yeh moment sudden lag raha hai",
            "Yeh cheez anticipate nahi ki thi",
            "Yeh quickly change hua lagta hai",
            "Yeh unexpected shift lag raha hai",
            "Yeh sudden event lag raha hai",
            "Yeh thoda confusing lag raha hai",
            "Yeh aapko off guard le gaya"
        ]

        reflections = [
            "Unexpected cheezein emotions ko quickly change karti hain",
            "Isay process karne mein time lagta hai",
            "Yeh confusing ho sakta hai",
            "Mind ko samajhne mein waqt lagta hai",
            "Yeh natural reaction hai",
            "Yeh disorienting lag sakta hai",
            "Yeh mixed feelings create karta hai",
            "Yeh clarity ko delay karta hai",
            "Yeh adjust karne mein time leta hai",
            "Yeh emotionally impact karta hai"
        ]

        cbt_actions = [
            "Aap thoda time le kar process kar sakte hain",
            "Aap reflect kar sakte hain ke kya hua",
            "Isay break down karna help karega",
            "Aap apni pace par samajh sakte hain",
            "Aap kisi se baat kar sakte hain",
            "Writing clarity de sakti hai",
            "Jo samajh aa raha hai us par focus karein",
            "Immediate answer zaroori nahi",
            "Time lena theek hai",
            "Step by step clarity aati hai"
        ]

        questions = [
            "Sab se zyada kya surprise hua?",
            "Aapne kaise react kiya?",
            "Ab kya feel kar rahe hain?",
            "Kya change hua?",
            "Aap kaise process kar rahe hain?",
            "Kya aap share karna chahenge?",
            "Kya confusing lag raha hai?",
            "Kya affect hua?",
            "Kya samajh aa raha hai?",
            "Kya aur batana chahenge?"
        ]

    # ================= BUILD RESPONSE =================

    opening = random.choice(openings)
    reflection = random.choice(reflections)
    action = random.choice(cbt_actions)
    question = random.choice(questions)

    use_question = random.choice([True, False])

    if use_question:
        response = f"{opening}. {reflection}. {action}. {question}"
    else:
        response = f"{opening}. {reflection}. {action}."

    return response

def generate_llama_response(user_text, emotion, intensity):
    client = get_groq_client()
    if client is None:
        raise RuntimeError("GROQ_API_KEY is not configured.")

    prompt = f"""
    You are a CBT-based emotional support assistant.

    User message: {user_text}
    Emotion: {emotion}
    Intensity: {intensity}

    IMPORTANT:
    - If user speaks in Roman Urdu → reply in Roman Urdu
    - If user speaks in English → reply in English

    Give a supportive response with:
    - emotional validation
    - small practical suggestion
    - natural tone (not robotic)
    """

    response = client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=[{"role": "user", "content": prompt}],
        temperature=0.7
    )

    return response.choices[0].message.content
# ================= CRISIS =================
def detect_crisis(text, emotion, intensity):
    text = text.lower()

    crisis_keywords = [
        # English
        "want to die","suicide","kill myself","end my life",
        "i dont want to live","no reason to live","cant go on",
        "life is meaningless","i am done","better if i disappear",

        # Roman Urdu
        "jeena nahi","marna hai","mar jana","khudkushi",
        "zindagi bekaar","jeene ka koi matlab nahi",
        "mein thak gaya hoon","mein thak gayi hoon",
        "sab khatam","jeene ka dil nahi"
    ]

    for phrase in crisis_keywords:
        if phrase in text:
            return True

    if emotion == "sadness" and intensity == "High":
        strong_words = ["hopeless","worthless","empty","broken"]
        if any(word in text for word in strong_words):
            return True

    return False

# ================= CRISIS RESPONSE =================

def crisis_response():
    responses = [

        "I’m really sorry that you're feeling this overwhelmed right now. You don’t have to go through this alone. It’s really important that you reach out to someone you trust or a mental health professional as soon as possible. You can also contact the AASRA helpline at +91-9820466726, which is available for support.",

        "It sounds like things feel extremely heavy for you right now. I’m really glad you shared this. Please consider reaching out to a trusted person, a counselor, or a helpline immediately. In India, you can contact AASRA at +91-9820466726 for support.",

        "I hear how intense this is for you, and I want you to know that you’re not alone. It would really help to talk to someone you trust or a trained professional right now. You can also reach out to the AASRA helpline at +91-9820466726.",

        "This sounds very difficult to carry on your own. You deserve support during moments like this. If you can, please try to contact a close friend, family member, or a mental health professional right away. You can also call AASRA at +91-9820466726.",

        "I’m really concerned about how you’re feeling. You don’t have to handle this by yourself. Please consider reaching out to a helpline or a mental health professional immediately. In India, AASRA (+91-9820466726) is available to support you."
    ]

    return random.choice(responses)





# ================= CHATBOT =================
def chatbot_reply(user_text):

    emotion, intensity = predict_emotion_intensity(user_text)

    # 🚨 Crisis Check
    if detect_crisis(user_text, emotion, intensity):
        return {
            "emotion": emotion,
            "intensity": intensity,
            "response": crisis_response()
        }

    # 🧠 Memory update
    update_memory(user_text, emotion, intensity)

    # 📊 Analyze trend
    trend = analyze_emotional_trend()

    # 🌍 Language detection
    lang = detect_language(user_text)

    # 🤖 Generate base response
    try:
        response_text = generate_llama_response(user_text, emotion, intensity)
        print("[MindEase] Groq LLM response generated successfully.", flush=True)
    except Exception as exc:
        safe_err = re.sub(r"gsk_[A-Za-z0-9]+", "<REDACTED>", str(exc))
        print(
            f"[MindEase] Groq API call failed ({type(exc).__name__}): {safe_err}",
            flush=True,
        )
        response_text = generate_dynamic_response(user_text, emotion, intensity)["response"]

    # ================= CONTEXT VARIATIONS =================

    repeated_lines = [
        "I’m noticing that this feeling has been coming up more than once, which suggests it may be weighing on you more deeply.",
        "It seems like this emotion has been repeating itself, which can make it feel heavier over time.",
        "I can see that this feeling hasn’t just appeared once, and that repetition can make it harder to ignore.",
        "When an emotion keeps returning like this, it often means something deeper needs attention.",
        "Since this feeling has come up again, it might be telling us that it needs more space to be understood."
    ]

    intensifying_lines = [
        "It seems like this emotion has been growing stronger, and that kind of build-up can feel overwhelming.",
        "I’m sensing that this feeling may be intensifying, which can make everything feel more urgent.",
        "When emotions increase in intensity like this, they can start affecting other areas of life.",
        "If this feeling is becoming stronger, it’s understandable that it may feel harder to manage.",
        "As this emotion builds up, it can start to feel heavier and more difficult to carry."
    ]

    if trend == "repeated":
        response_text = random.choice(repeated_lines) + " " + response_text

    elif trend == "intensifying":
        response_text = random.choice(intensifying_lines) + " " + response_text

    # 🌍 Roman Urdu conversion (same logic)
    if lang == "roman_urdu":
    # Let LLM handle language — DO NOTHING
        pass

        

    return {
        "emotion": emotion,
        "intensity": intensity,
        "response": response_text
    }

# ================= GRAPH =================
def plot_emotion_distribution():
    history = st.session_state.emotion_history

    if not history:
        st.write("No data yet")
        return

    emotions = [e["emotion"] for e in history]
    count = Counter(emotions)

    fig, ax = plt.subplots()
    ax.bar(list(count.keys()), list(count.values()))

    ax.set_xlabel("Emotion")
    ax.set_ylabel("Count")
    ax.set_title("Emotion Distribution")

    st.pyplot(fig)
    plt.close(fig)

def plot_emotion_timeline():
    history = st.session_state.emotion_history

    if not history:
        st.write("No data yet")
        return

    emotions = [e["emotion"] for e in history]

    mapping = {
        "sadness": 0,
        "anger": 1,
        "fear": 2,
        "joy": 3,
        "love": 4,
        "surprise": 5
    }

    values = [mapping[e] for e in emotions]
    x = list(range(len(values)))  # ✅ IMPORTANT FIX

    fig, ax = plt.subplots()
    ax.plot(x, values, marker='o')

    ax.set_yticks(list(mapping.values()))
    ax.set_yticklabels(list(mapping.keys()))
    ax.set_xlabel("Interaction Number")
    ax.set_ylabel("Emotion")
    ax.set_title("Emotion Timeline")

    st.pyplot(fig)
    plt.close(fig)

def generate_detailed_report():
    history = st.session_state.chat_history

    # Extract only assistant messages with emotion
    data = [h for h in history if h.get("role") == "assistant" and "emotion" in h]

    if len(data) == 0:
        return "No emotional data available."

    emotions = [h["emotion"] for h in data]
    intensities = [h["intensity"] for h in data]

    from collections import Counter
    emo_count = Counter(emotions)
    int_count = Counter(intensities)

    dominant_emotion = emo_count.most_common(1)[0][0]

    sadness = emo_count.get("sadness", 0)
    anger = emo_count.get("anger", 0)
    fear = emo_count.get("fear", 0)
    high_intensity = int_count.get("High", 0)

    # Risk calculation (ADD THIS)
    if high_intensity >= 2 and sadness >= 2:
        risk = "HIGH RISK"
    elif sadness >= 2 or high_intensity >= 1:
        risk = "MODERATE RISK"
    else:
        risk = "LOW RISK"
    
    analysis = ""



# Opening summary
    analysis += f"The user has engaged in {len(emotions)} interactions, with '{dominant_emotion}' emerging as the dominant emotional state. "

# Emotional distribution insight
    if sadness > 0:
        analysis += f"Sadness appears {sadness} time(s), suggesting periods of low mood or emotional heaviness. "

    if anger > 0:
        analysis += f"Anger is observed {anger} time(s), indicating possible frustration or internal tension. "

    if fear > 0:
        analysis += f"Fear or anxiety appears {fear} time(s), reflecting underlying worry or uncertainty. "

# Intensity insight
    if high_intensity > 0:
        analysis += f"There are {high_intensity} instance(s) of high-intensity emotions, which indicates strong emotional reactions during certain interactions. "
    else:
        analysis += "Most emotional responses are of low to moderate intensity, suggesting manageable emotional fluctuations. "

# Pattern / trend insight
    if len(emotions) >= 3:
        if emotions[-1] == emotions[-2]:
            analysis += f"Recent interactions show a continuation of '{emotions[-1]}', indicating that this emotional state may be persisting. "
        else:
            analysis += f"There is a shift in emotional state from '{emotions[-2]}' to '{emotions[-1]}', suggesting changing emotional dynamics. "

# Behavioral interpretation
    analysis += "Overall, the user's emotional pattern suggests "

    if risk == "HIGH RISK":
        analysis += "a heightened level of emotional distress that may benefit from timely support or intervention. "
    elif risk == "MODERATE RISK":
        analysis += "moderate emotional concern, where consistent self-care and awareness could help improve well-being. "
    else:
        analysis += "a relatively stable emotional condition with no immediate signs of concern. "

# Closing statement
    analysis += "These insights are derived from the observed emotional patterns during the current session."

    report = f"""
Total Interactions: {len(emotions)}
Dominant Emotion: {dominant_emotion}
Risk Level: {risk}

Detailed Analysis:
{analysis}
"""

    return report

def generate_pdf_report():
    report_text = generate_detailed_report()

    file_path = os.path.join(tempfile.gettempdir(), "mental_health_report.pdf")

    doc = SimpleDocTemplate(file_path)
    styles = getSampleStyleSheet()
    content = []

    content.append(Paragraph("<b>MindEase - Mental Health Report</b>", styles["Title"]))
    content.append(Spacer(1, 12))

    for line in report_text.split("\n"):
        content.append(Paragraph(line, styles["Normal"]))
        content.append(Spacer(1, 8))

    doc.build(content)

    return file_path
# ================= UI =================
# ================= SESSION STATE =================
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

# ================= HEADER =================
st.markdown("<h1 style='text-align: center;'>🧠 MindEase - Mental Health Support Chatbot</h1>", unsafe_allow_html=True)
st.markdown("<p style='text-align: center; color: gray;'>Your CBT-based emotional support chatbot</p>", unsafe_allow_html=True)

# ================= CHAT DISPLAY =================
for chat in st.session_state.chat_history:
    with st.chat_message(chat["role"]):
        st.write(chat["content"])

# ================= CHAT INPUT =================
user_input = st.chat_input("How are you feeling today?")

if user_input:

    # Store user message FIRST
    st.session_state.chat_history.append({
        "role": "user",
        "content": user_input
    })

    # Show user instantly
    with st.chat_message("user"):
        st.write(user_input)

    # Generate response
    with st.spinner("Thinking..."):
        result = chatbot_reply(user_input)

    # Store bot response
    # Store bot response
    st.session_state.chat_history.append({
        "role": "assistant",
        "content": result["response"],
        "emotion": result["emotion"],
        "intensity": result["intensity"]
    })

# DEBUG
    

# Show bot instantly
    with st.chat_message("assistant"):
        st.write(result["response"])

    # Show emotion + intensity (clean style)
    st.markdown(
        f"<p style='text-align:center; color:gray;'>Emotion: {result['emotion']} | Intensity: {result['intensity']}</p>",
        unsafe_allow_html=True
    )

# ================= SIDEBAR =================
st.sidebar.title("📊 Analytics")

if st.sidebar.button("Emotion Distribution"):
    plot_emotion_distribution()

if st.sidebar.button("Emotion Timeline"):
    plot_emotion_timeline()

if st.sidebar.button("📄 Generate Report"):
    file_path = generate_pdf_report()

    with open(file_path, "rb") as f:
        st.sidebar.download_button(
            label="Download PDF",
            data=f,
            file_name="Mental_Health_Report.pdf",
            mime="application/pdf"
        )
