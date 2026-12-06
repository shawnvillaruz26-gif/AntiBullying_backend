import os
import json
import re
import traceback
from typing import Literal
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from google import genai
from google.genai import types
from supabase import create_client, Client
from dotenv import load_dotenv

load_dotenv()

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
SUPABASE_URL = os.getenv("SUPABASE_URL")
SUPABASE_KEY = os.getenv("SUPABASE_SERVICE_ROLE_KEY")

if not GEMINI_API_KEY or not SUPABASE_URL or not SUPABASE_KEY:
    raise RuntimeError("Missing GEMINI_API_KEY, SUPABASE_URL, or SUPABASE_SERVICE_ROLE_KEY in .env")

ai_client = genai.Client(api_key=GEMINI_API_KEY)
supabase: Client = create_client(SUPABASE_URL, SUPABASE_KEY)
MODEL_ID = "gemini-3.6-flash"

app = FastAPI(title="Tindig PH Ethical AI API", version="2.2.0")

origins = [o.strip() for o in os.getenv("ALLOWED_ORIGINS", "http://localhost:5173").split(",") if o.strip()]
app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# --- Schemas ---
PersonaType = Literal["survivor", "bystander", "changer"]
LanguageType = Literal["en", "tl"]

LOW_EFFORT_TEST_PATTERNS = (
    r"^test(ing)?[.!?\s]*$",
    r"^what\??$",
    r"^asdf+$",
    r"^qwerty+$",
    r"^(hi|hello|hey|test123)[.!?\s]*$",
)

class CheckInEvent(BaseModel):
    knows_about_bullying: bool
    persona: PersonaType

class ReflectionRequest(BaseModel):
    persona: PersonaType
    message: str = Field(..., min_length=3, max_length=1000)
    publish_to_wall: bool = False
    language: LanguageType = "en"

class AIAnalysisSchema(BaseModel):
    is_safe: bool
    safety_reason: str
    empathy_response: str
    ethical_principle: str

class ReflectionResponse(BaseModel):
    is_safe: bool
    safety_reason: str
    empathy_response: str
    ethical_principle: str
    published: bool

PERSONA_DIRECTIVES = {
    "survivor": (
        "The user has experienced bullying. Validate their pain warmly without toxic positivity or minimizing "
        "what they went through. Remind them it is never their fault. Gently encourage reaching out to a "
        "trusted person, counselor, or crisis helpline (such as NCMH 1553 or 911 in emergencies) if they feel "
        "overwhelmed or unsafe. Ground the ethical_principle in 'Ethics of Care' (human dignity, emotional "
        "safety, and supportive community care)."
    ),
    "bystander": (
        "The user has witnessed bullying. Affirm their awareness and empower them to shift from passive "
        "observer to safe Upstander. Ground the ethical_principle in 'Virtue Ethics' (Aristotle: moral courage "
        "is built through small, consistent right actions)."
    ),
    "changer": (
        "The user admits to hurting someone and wants to change. Do NOT shame, lecture, or humiliate them; "
        "recognize the honesty and courage of accountability while helping them reflect on triggers, genuine "
        "repair without excuses, and respecting boundaries without demanding instant forgiveness. Ground the "
        "ethical_principle in 'Kantian Deontology' (treating every person as an end in themselves, never as a "
        "tool for clout, amusement, or status)."
    ),
}

def _is_low_effort_or_test(text: str) -> bool:
    normalized = " ".join(text.strip().lower().split())
    if len(normalized) < 3:
        return True
    if any(re.match(pattern, normalized, flags=re.IGNORECASE) for pattern in LOW_EFFORT_TEST_PATTERNS):
        return True
    # Reject single-word trivial inputs unless they are meaningful emotional words
    words = [w for w in re.split(r"\s+", normalized) if w]
    if len(words) == 1 and len(words[0]) <= 6:
        return True
    return False

# --- Endpoints ---
@app.get("/")
def health_check():
    return {"status": "online", "service": "Tindig PH Ethical AI API", "model": MODEL_ID}

@app.get("/api/stats")
def get_stats():
    try:
        checkins_res = supabase.table("campaign_checkins").select("knows_about_bullying, persona").execute()
        rows = checkins_res.data or []

        knows_yes = sum(1 for r in rows if r["knows_about_bullying"])
        knows_no = len(rows) - knows_yes
        personas = {"survivor": 0, "bystander": 0, "changer": 0}
        for r in rows:
            p = r["persona"]
            if p in personas:
                personas[p] += 1

        wall_res = (
            supabase.table("empathy_wall")
            .select("id, persona, message, created_at")
            .order("created_at", desc=True)
            .limit(24)
            .execute()
        )

        return {
            "metrics": {
                "total_checkins": len(rows),
                "knows_yes": knows_yes,
                "knows_no": knows_no,
                "personas": personas,
            },
            "wall": wall_res.data or [],
        }
    except Exception as e:
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=f"Database read error: {str(e)}")

@app.post("/api/checkin")
def record_checkin(payload: CheckInEvent):
    try:
        supabase.table("campaign_checkins").insert({
            "knows_about_bullying": payload.knows_about_bullying,
            "persona": payload.persona,
        }).execute()
        return {"status": "recorded"}
    except Exception as e:
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=f"Database insert error: {str(e)}")

@app.post("/api/reflect", response_model=ReflectionResponse)
async def analyze_reflection(payload: ReflectionRequest):
    cleaned_message = " ".join(payload.message.strip().split())
    if len(cleaned_message) < 3:
        raise HTTPException(status_code=422, detail="Reflection message must be at least 3 characters.")

    if _is_low_effort_or_test(cleaned_message):
        if payload.language == "tl":
            raise HTTPException(
                status_code=422,
                detail="Pakisulat ng mas kumpletong saloobin o pagninilay (hindi lang test o maikling salita) bago i-post.",
            )
        raise HTTPException(
            status_code=422,
            detail="Please share a brief, genuine reflection rather than a test or single-word entry.",
        )

    lang_directive = (
        "Respond in natural, warm, conversational Filipino (Tagalog) that feels empathetic and easy to read."
        if payload.language == "tl"
        else "Respond in warm, natural English (or match the user's language naturally if mixed)."
    )

    system_instruction = (
        "You are Tindig PH AI, an ethical counseling companion for an anti-bullying campaign.\n"
        f"Context: {PERSONA_DIRECTIVES[payload.persona]}\n"
        "Rules:\n"
        "1. Set is_safe=false if the message contains hate speech, slurs, self-harm encouragement, threats, "
        "or names/handles/identifies real individuals (doxxing/witch-hunting).\n"
        f"2. {lang_directive}\n"
        "3. Keep empathy_response concise (2-4 sentences) and deeply human.\n"
        "4. Keep ethical_principle concise (1-2 sentences) linking their reflection to applied ethics.\n"
        "5. If is_safe=false, keep safety_reason clear, respectful, and non-judgmental."
    )

    try:
        response = await ai_client.aio.models.generate_content(
            model=MODEL_ID,
            contents=f"User reflection: {cleaned_message}",
            config=types.GenerateContentConfig(
                system_instruction=system_instruction,
                response_mime_type="application/json",
                response_schema=AIAnalysisSchema,
                temperature=0.6,
            ),
        )
        if not response.text:
            raise ValueError("Empty response from AI model.")
        result = json.loads(response.text)
    except Exception as e:
        traceback.print_exc()
        raise HTTPException(status_code=502, detail=f"AI service unavailable: {str(e)}")

    is_safe = bool(result.get("is_safe", False))
    published = False
    if is_safe and payload.publish_to_wall:
        try:
            supabase.table("empathy_wall").insert({
                "persona": payload.persona,
                "message": cleaned_message,
            }).execute()
            published = True
        except Exception as e:
            traceback.print_exc()
            raise HTTPException(status_code=500, detail=f"Failed to save to Empathy Wall: {str(e)}")

    return ReflectionResponse(
        is_safe=is_safe,
        safety_reason=result.get("safety_reason", ""),
        empathy_response=result.get("empathy_response", ""),
        ethical_principle=result.get("ethical_principle", ""),
        published=published,
    )