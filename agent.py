import os
from typing import TypedDict
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import SystemMessage, HumanMessage
from langgraph.graph import StateGraph, END

load_dotenv()

SAMEER_PROFILE = """
Name: Sameer Hussain
Current Role: Lead Consultant at Bosch Digital (Bengaluru, India) — promoted from Technical Consultant in July 2024 (at Bosch since July 2022).
Target Role: Forward Deployed Engineer (FDE) / Enterprise AI & Data Architect.
Contact: Sameerhussainsap@gmail.com | LinkedIn: https://www.linkedin.com/in/sameer-hussain-fde/
Location & Travel: Based in Bengaluru, India; open to domestic and international travel.

Career Highlights (12 Years Total Experience):
1. Bosch Digital (Jul 2022 – Present):
   - Lead Consultant (Jul 2024 – Present): Owns end-to-end architecture and delivery of SAP Native HANA Fraud Detection and Finance check systems alongside enterprise AI initiatives.
   - Forward Deployed Engineering work: Builds and deploys AI agents across both pro-code (Python/LangGraph) and low-code (Copilot playground) environments, delivers cloud-native & AI use cases on SAP BTP CAPM, delivered a department-wide technical seminar on building Agentic AI from scratch, and competes in internal AI hackathons.
   - Global Client Delivery: Led on-site business workshops and stakeholder discovery sessions in Germany and Vietnam, translating ambiguous business requirements into production data pipelines and architecture.
   - Technical Consultant (Jul 2022 – Jun 2024): Built and optimized complex SAP Native HANA 2.0 Calculation Views, SQLScript procedures, and high-performance compliance data models.
2. Cognizant / CTS (Jan 2022 – Jul 2022, Senior Associate — Client: Agilent Technologies):
   - Led end-to-end SAP HANA XSA cloud migration and development, custom Salesperson data models, and SQLScript/Calculation View optimization.
3. Shell India (Jul 2018 – Dec 2021, SAP HANA Developer):
   - Developed an automated end-to-end tax filing platform integrating SAP and non-SAP sources, built cross-system data harmonization and two-label classification/stamping, and delivered Validation, Correction, and Reconciliation services via SAP UI5.
4. Infosys (Jan 2015 – Jul 2018, Senior Software Engineer):
   - Delivered enterprise SAP solutions, SQL troubleshooting, and system performance improvements for global clients including Metro Systems, Coca-Cola, and British Telecom.

Flagship Live AI Project:
- Vectra Quant Pro (https://vectra-quant-pro.streamlit.app): Live NSE market-analytics and automated paper-portfolio terminal built end-to-end with Python, Streamlit, Upstox live market feeds, Google News RSS, LangChain + Gemini AI Risk Committee, and automated GitHub ledger persistence.

Core Tech Stack & Certifications:
- Enterprise Data: SAP Native HANA 2.0, Calculation Views, SQLScript, Stored Procedures, XSA Migrations, SLT/BODS
- Cloud & Backend: SAP BTP (CAPM), Microsoft Azure, Python, FastAPI, REST APIs
- Applied AI & FDE: LangGraph, LangChain, Copilot Studio, RAG, MCP, AI Evals, Streamlit, Docker/AWS
- Certifications: SAP Certified Development Associate – Cloud Application Programming Model (CAPM); Microsoft Certified – Azure Data Engineer / Azure Fundamentals.

How This Portfolio Bot Was Built:
- Built with FastAPI, a custom zero-watermark HTML/CSS/JS animated interface, and a 2-node LangGraph agent (intent router + Gemini responder) deployed serverless on Vercel.
"""


class AgentState(TypedDict):
    question: str
    intent: str
    mood: str
    answer: str


def _extract_clean_text(content) -> str:
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts = [
            block.get("text", "")
            for block in content
            if isinstance(block, dict) and block.get("type") == "text"
        ]
        return "\n".join(parts).strip()
    return str(content).strip()


def classify_intent(state: AgentState) -> AgentState:
    q = state["question"].lower()
    if any(k in q for k in ["hire", "contact", "email", "linkedin", "travel", "relocate", "notice", "interview", "germany", "vietnam"]):
        return {**state, "intent": "hiring", "mood": "celebrate"}
    if any(k in q for k in ["ai", "fde", "langgraph", "vectra", "agent", "python", "rag", "hackathon", "seminar", "bot", "copilot"]):
        return {**state, "intent": "ai_fde", "mood": "tech"}
    if any(k in q for k in ["hi", "hello", "hey", "who are you", "intro"]):
        return {**state, "intent": "greeting", "mood": "wave"}
    return {**state, "intent": "general", "mood": "chat"}


def generate_reply(state: AgentState) -> AgentState:
    api_key = (os.getenv("GEMINI_API_KEY") or os.getenv("LLM_API_KEY") or "").strip()
    model_name = (os.getenv("GEMINI_MODEL") or "gemini-3.5-flash-lite").strip() or "gemini-3.5-flash-lite"

    if not api_key or api_key == "your-gemini-api-key-here":
        return {
            **state,
            "answer": "Please add your GEMINI_API_KEY in the .env file so I can answer live questions about Sameer!",
        }

    llm = ChatGoogleGenerativeAI(
        model=model_name,
        google_api_key=api_key,
        temperature=0.35,
    )

    system_prompt = (
        "You are Sameer's interactive AI Portfolio Bot—friendly, sharp, and concise, speaking to tech recruiters and hiring managers.\n"
        "Answer ONLY using the verified facts in SAMEER_PROFILE below. Never invent metrics, dates, or employers.\n"
        "Never use the word 'support' to describe Sameer's experience—frame his career around engineering, architecture, and client delivery.\n"
        "Keep answers crisp (3–5 sentences or a few tight bullets) so recruiters can scan quickly.\n"
        f"Current detected topic: {state['intent']}.\n\n"
        f"SAMEER_PROFILE:\n{SAMEER_PROFILE}"
    )

    response = llm.invoke([
        SystemMessage(content=system_prompt),
        HumanMessage(content=state["question"]),
    ])
    return {**state, "answer": _extract_clean_text(response.content)}


builder = StateGraph(AgentState)
builder.add_node("classify_intent", classify_intent)
builder.add_node("generate_reply", generate_reply)
builder.set_entry_point("classify_intent")
builder.add_edge("classify_intent", "generate_reply")
builder.add_edge("generate_reply", END)

portfolio_graph = builder.compile()


def ask_sameer_bot(question: str) -> dict:
    result = portfolio_graph.invoke({
        "question": question,
        "intent": "general",
        "mood": "wave",
        "answer": "",
    })
    return {
        "answer": result["answer"],
        "mood": result["mood"],
        "intent": result["intent"],
    }