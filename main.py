import os
import json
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

app = FastAPI(title="Tindig PH Ethical AI API", version="2.0.0")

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

class CheckInEvent(BaseModel):
    knows_about_bullying: bool
    persona: PersonaType

class ReflectionRequest(BaseModel):
    persona: PersonaType
    message: str = Field(..., min_length=3, max_length=600)
    publish_to_wall: bool = False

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
        "The user has experienced bullying. Validate their pain warmly without toxic positivity. "
        "Remind them it is never their fault. Ground the ethical_principle in 'Ethics of Care' "
        "(human dignity, emotional safety, and community support)."
    ),
    "bystander": (
        "The user has witnessed bullying. Affirm their awareness and empower them to shift from passive "
        "observer to safe Upstander. Ground the ethical_principle in 'Virtue Ethics' (Aristotle: moral courage "
        "is built through small, consistent right actions)."
    ),
    "changer": (
        "The user admits to hurting someone and wants to change. Do NOT shame or lecture them; recognize "
        "the courage of accountability while emphasizing genuine repair without expecting instant forgiveness. "
        "Ground the ethical_principle in 'Kantian Deontology' (treating every person as an end in themselves, "
        "never as a tool for clout or amusement)."
    ),
}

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
    system_instruction = (
        "You are Tindig PH AI, an ethical counseling companion for an anti-bullying campaign.\n"
        f"Context: {PERSONA_DIRECTIVES[payload.persona]}\n"
        "Rules:\n"
        "1. Set is_safe=false if the message contains hate speech, slurs, self-harm encouragement, threats, "
        "or names/identifies real individuals (doxxing/witch-hunting).\n"
        "2. Match the user's language (English, Tagalog, or Taglish) naturally and empathetically.\n"
        "3. Keep empathy_response concise (2-4 sentences) and deeply human.\n"
        "4. Keep ethical_principle concise (1-2 sentences) linking their reflection to applied ethics."
    )

    try:
        response = await ai_client.aio.models.generate_content(
            model=MODEL_ID,
            contents=f"User reflection: {payload.message}",
            config=types.GenerateContentConfig(
                system_instruction=system_instruction,
                response_mime_type="application/json",
                response_schema=AIAnalysisSchema,
                temperature=0.6,
            ),
        )
        result = json.loads(response.text)
    except Exception as e:
        traceback.print_exc()
        raise HTTPException(status_code=502, detail=f"AI service unavailable: {str(e)}")

    published = False
    if result["is_safe"] and payload.publish_to_wall:
        try:
            supabase.table("empathy_wall").insert({
                "persona": payload.persona,
                "message": payload.message.strip(),
            }).execute()
            published = True
        except Exception as e:
            traceback.print_exc()
            raise HTTPException(status_code=500, detail=f"Failed to save to Empathy Wall: {str(e)}")

    return ReflectionResponse(
        is_safe=result["is_safe"],
        safety_reason=result["safety_reason"],
        empathy_response=result["empathy_response"],
        ethical_principle=result["ethical_principle"],
        published=published,
    )