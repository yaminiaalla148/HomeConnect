import os
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

app = FastAPI(title="HomeConnect AI", version="1.0.0")


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=4000)
    language: str = Field(default="en", pattern=r"^[a-z]{2}(?:-[A-Z]{2})?$")
    authorized_tools: list[str] = Field(default_factory=list)
    context: dict = Field(default_factory=dict)


class ChatResponse(BaseModel):
    answer: str
    citations: list[str] = Field(default_factory=list)
    grounded: bool


@app.get("/health")
async def health():
    return {"status": "ok", "geminiConfigured": bool(os.getenv("GEMINI_API_KEY"))}


@app.post("/v1/chat", response_model=ChatResponse)
async def chat(request: ChatRequest):
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise HTTPException(status_code=503, detail="AI provider is not configured")

    allowed = set(request.authorized_tools)
    if allowed - {"project_status", "requirement_summary", "catalog_search"}:
        raise HTTPException(status_code=403, detail="Tool not allowlisted")

    model = os.getenv("GEMINI_MODEL", "gemini-2.0-flash")
    endpoint = (
        f"https://generativelanguage.googleapis.com/v1beta/models/"
        f"{model}:generateContent?key={api_key}"
    )
    prompt = (
        "You are HomeConnect's construction and home-design assistant. "
        "Provide practical, multilingual guidance. "
        "Never present conceptual estimates or visualizations as engineering plans. "
        "Do not invent project, order, catalog, or personal data.\n"
        f"Language: {request.language}\n"
        f"Authorized context: {request.context}\n"
        f"User: {request.message}\n"
        "End with a brief recommendation to consult a licensed professional for "
        "structural, electrical, plumbing, or legal decisions."
    )
    try:
        import httpx
        async with httpx.AsyncClient(timeout=20.0) as client:
            provider_response = await client.post(
                endpoint,
                json={
                    "contents": [{"role": "user", "parts": [{"text": prompt}]}],
                    "generationConfig": {"temperature": 0.2, "maxOutputTokens": 1200},
                },
            )
            provider_response.raise_for_status()
            provider_payload = provider_response.json()
    except Exception as exc:
        raise HTTPException(status_code=502, detail="Gemini request failed") from exc

    candidates = provider_payload.get("candidates", [])
    parts = candidates[0].get("content", {}).get("parts", []) if candidates else []
    answer = "".join(part.get("text", "") for part in parts).strip()
    if not answer:
        raise HTTPException(status_code=502, detail="Gemini returned no answer")
    return ChatResponse(answer=answer, citations=[], grounded=bool(request.context))
