
import json
import os
import re
import sqlite3
from pathlib import Path

import numpy as np
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from google import genai


# ==========================================
# 1. CONFIGURATION
# ==========================================

BASE = Path(__file__).resolve().parent
DATA = BASE / "data"

load_dotenv(BASE / ".env")

KEY = os.getenv("GEMINI_API_KEY", "").strip()
MODEL = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
EMBED_MODEL = os.getenv(
    "EMBEDDING_MODEL",
    "gemini-embedding-001"
)

client = (
    genai.Client(api_key=KEY)
    if KEY and "PASTE_YOUR" not in KEY
    else None
)


# ==========================================
# 2. LOAD PRODUCTS AND DEMO ORDERS
# ==========================================

PRODUCTS = json.loads(
    (DATA / "products.json").read_text(encoding="utf-8")
)

ORDERS = {
    "NX-123456": {
        "order_id": "NX-123456",
        "status": "Shipped",
        "item": "Everyday Backpack",
        "estimated_delivery": "3–5 business days"
    },
    "NX-654321": {
        "order_id": "NX-654321",
        "status": "Processing",
        "item": "Wireless Headphones",
        "estimated_delivery": "3–5 business days"
    }
}


# ==========================================
# 3. DATABASE AND SUPPORT TICKETS
# ==========================================

DB = BASE / "nexacart.db"


def init_db():
    with sqlite3.connect(DB) as con:
        con.execute("""
            CREATE TABLE IF NOT EXISTS tickets (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                customer_name TEXT,
                email TEXT,
                issue TEXT NOT NULL,
                status TEXT DEFAULT 'Open',
                created_at DATETIME DEFAULT CURRENT_TIMESTAMP
            )
        """)


init_db()


# ==========================================
# 4. FASTAPI APPLICATION AND CORS
# ==========================================

app = FastAPI(
    title="NexaCart AI Customer Support Agent",
    version="1.0"
)

# Allow the frontend development addresses.
# Add your frontend IP here if it changes.

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "http://192.168.100.11:5173"
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ==========================================
# 5. AI AGENT TOOLS
# ==========================================

def search_products(query: str) -> dict:
    """Search NexaCart products by name, category or keyword."""

    q = query.lower()

    found = [
        p for p in PRODUCTS
        if q in (
            p["name"] + " " +
            p["category"] + " " +
            p["description"]
        ).lower()
        or any(
            word in (
                p["name"] + " " +
                p["category"] + " " +
                p["description"]
            ).lower()
            for word in q.split()
            if len(word) > 2
        )
    ]

    return {
        "count": len(found),
        "products": found[:8]
    }


def get_order_status(order_id: str) -> dict:
    """Look up a NexaCart demo order."""

    return ORDERS.get(
        order_id.upper().strip(),
        {
            "found": False,
            "message": "No demo order found. Please check the order ID."
        }
    )


def create_support_ticket(
    issue: str,
    customer_name: str = "Website visitor",
    email: str = ""
) -> dict:
    """Create a support ticket for a customer issue."""

    with sqlite3.connect(DB) as con:
        cur = con.execute(
            """
            INSERT INTO tickets(customer_name, email, issue)
            VALUES (?, ?, ?)
            """,
            (
                customer_name[:100],
                email[:150],
                issue[:1500]
            )
        )

        number = cur.lastrowid

    return {
        "created": True,
        "ticket_id": f"NC-{number:05d}",
        "status": "Open",
        "message": "Your support request has been recorded for review."
    }


# ==========================================
# 6. KNOWLEDGE BASE AND EMBEDDINGS
# ==========================================

KB = (
    DATA / "knowledge_base.md"
).read_text(encoding="utf-8")

CHUNKS = [
    chunk.strip()
    for chunk in re.split(r"\n(?=## )", KB)
    if chunk.strip()
]

VECTORS = None


def embed(texts):
    """Convert text into numerical embeddings."""

    return np.array(
        [
            client.models.embed_content(
                model=EMBED_MODEL,
                contents=text
            ).embeddings[0].values
            for text in texts
        ],
        dtype=np.float32
    )


def retrieve(question):
    """Retrieve relevant knowledge using vector similarity."""

    global VECTORS

    if client:
        try:
            if VECTORS is None:
                VECTORS = embed(CHUNKS)

            question_vector = embed([question])[0]

            scores = (
                VECTORS @ question_vector
            ) / (
                np.linalg.norm(VECTORS, axis=1)
                * np.linalg.norm(question_vector)
                + 1e-10
            )

            ids = np.argsort(scores)[::-1][:3]

            return "\n\n".join(
                CHUNKS[int(i)]
                for i in ids
                if scores[int(i)] > 0.15
            )

        except Exception as error:
            print("Embedding error:", error)

    # Keyword-based fallback
    terms = set(
        re.findall(r"[a-z0-9]+", question.lower())
    )

    ranked_chunks = sorted(
        CHUNKS,
        key=lambda chunk: len(
            terms & set(
                re.findall(r"[a-z0-9]+", chunk.lower())
            )
        ),
        reverse=True
    )

    return "\n\n".join(ranked_chunks[:3])


# ==========================================
# 7. RESTRICT CHAT TO NEXACART TOPICS
# ==========================================

STORE_TERMS = set("""
nexacart product products price cost stock available availability
order delivery shipping return refund payment checkout cart website
store brand support ticket headphones backpack watch mug organizer
tote bag category categories track tracking buy purchase item items
""".split())


def in_scope(question):
    words = set(
        re.findall(r"[a-z0-9-]+", question.lower())
    )

    greetings = {
        "hi",
        "hello",
        "hey",
        "good morning",
        "good afternoon",
        "good evening",
        "thanks",
        "thank you"
    }

    return (
        bool(words & STORE_TERMS)
        or question.lower().strip() in greetings
    )


# ==========================================
# 8. REQUEST MODELS
# ==========================================

class ChatBody(BaseModel):
    message: str = Field(
        min_length=1,
        max_length=1500
    )


class TicketBody(BaseModel):
    issue: str = Field(
        min_length=3,
        max_length=1500
    )

    customer_name: str = "Website visitor"
    email: str = ""


# ==========================================
# 9. BASIC API ROUTES
# ==========================================

@app.get("/")
def root():
    return {
        "message": "NexaCart API is running",
        "docs": "/docs"
    }


@app.get("/api/health")
def health():
    return {
        "ok": True,
        "gemini_configured": bool(client),
        "product_count": len(PRODUCTS)
    }


@app.get("/api/products")
def products():
    return {
        "products": PRODUCTS,
        "count": len(PRODUCTS)
    }


# ==========================================
# 10. SUPPORT TICKET ROUTES
# ==========================================

@app.post("/api/tickets")
def ticket(body: TicketBody):
    return create_support_ticket(
        body.issue,
        body.customer_name,
        body.email
    )


@app.get("/api/tickets")
def tickets():
    with sqlite3.connect(DB) as con:
        con.row_factory = sqlite3.Row

        rows = con.execute(
            """
            SELECT id, customer_name, issue, status, created_at
            FROM tickets
            ORDER BY id DESC
            """
        ).fetchall()

    return {
        "tickets": [dict(row) for row in rows]
    }


# ==========================================
# 11. AI CUSTOMER SUPPORT CHAT
# ==========================================

@app.post("/api/chat")
def chat(body: ChatBody):

    question = body.message.strip()

    # Restrict unrelated questions
    if not in_scope(question):
        return {
            "reply": (
                "I'm Nexa, the NexaCart shopping assistant. "
                "I can only help with NexaCart-related questions, "
                "including our brand, website, products, orders, "
                "delivery, returns, payments, and customer support."
            ),
            "scope": "restricted",
            "tool_used": []
        }

    # Handle greetings without calling Gemini
    if question.lower() in {
        "hi",
        "hello",
        "hey",
        "good morning",
        "good afternoon",
        "good evening"
    }:
        return {
            "reply": (
                "Hello! I'm Nexa, your NexaCart shopping assistant. "
                "I can help you explore products, check availability, "
                "track a demo order, or answer questions about our store policies."
            ),
            "scope": "store",
            "tool_used": []
        }

    # Check Gemini API configuration
    if not client:
        raise HTTPException(
            status_code=503,
            detail="Gemini API key is missing. Add it to backend/.env and restart the backend."
        )

    # Retrieve relevant knowledge
    context = retrieve(question)

    instructions = f"""
You are Nexa, the NexaCart customer-support assistant.

SCOPE:
Answer ONLY questions about NexaCart brand, website, products,
orders, delivery, returns, payments and customer support.
Politely refuse unrelated questions.

LANGUAGE:
Always answer in clear professional ENGLISH.

ACCURACY:
Use the knowledge context and tool results.
Never invent prices, stock, policies, order status or commitments.
If information is unavailable, say you do not have that information.

TOOLS:
Use search_products for product catalogue, product count,
price or stock questions.

Use get_order_status for order tracking.

Use create_support_ticket when a customer asks to report
an issue or request support.

Creating a ticket does not mean a refund has been approved.

SECURITY:
Never ask for card numbers, passwords or OTPs.

KNOWLEDGE BASE CONTEXT:
{context}
"""

    try:
        response = client.models.generate_content(
            model=MODEL,
            contents=question,
            config={
                "system_instruction": instructions,
                "tools": [
                    search_products,
                    get_order_status,
                    create_support_ticket
                ],
                "temperature": 0.2
            }
        )

        used = []

        try:
            used = [
                call.name
                for call in (response.function_calls or [])
            ]
        except Exception:
            pass

        answer = (
            response.text or ""
        ).strip()

        if not answer:
            answer = (
                "I could not find a reliable answer "
                "in the available NexaCart information."
            )

        return {
            "reply": answer,
            "scope": "store",
            "tool_used": used
        }

    except Exception as error:
        print("Gemini request error:", error)

        raise HTTPException(
            status_code=502,
            detail=f"Gemini request failed: {str(error)[:250]}"
        )
