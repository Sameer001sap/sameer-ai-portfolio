from pathlib import Path
from fastapi import FastAPI
from fastapi.responses import HTMLResponse
from pydantic import BaseModel
from agent import ask_sameer_bot

app = FastAPI(title="Sameer Hussain • AI Portfolio Bot")
BASE_DIR = Path(__file__).resolve().parent


class ChatRequest(BaseModel):
    question: str


@app.api_route("/", methods=["GET", "HEAD"], response_class=HTMLResponse)
def serve_home():
    return (BASE_DIR / "index.html").read_text(encoding="utf-8")


@app.post("/api/chat")
def chat(req: ChatRequest):
    q = req.question.strip()
    if not q:
        return {
            "answer": "Ask me anything about Sameer's SAP HANA architecture, Forward Deployed AI work, or Vectra Quant Pro!",
            "mood": "wave",
            "intent": "greeting",
        }
    try:
        return ask_sameer_bot(q)
    except Exception as e:
        return {
            "answer": f"Quick hiccup connecting to the AI brain ({type(e).__name__}). Please double-check GEMINI_API_KEY and try again.",
            "mood": "chat",
            "intent": "error",
        }