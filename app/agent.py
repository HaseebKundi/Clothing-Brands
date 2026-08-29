"""
LangGraph graph: product_inquiry, order_request, faq, complaint, chitchat
routing + notification logic.

Core engine: classify -> confidence gate -> route to intent node -> respond
Domain: a Pakistani unstitched/ready-to-wear clothing brand selling on
Instagram. What matters for this business:
  - product_inquiry and order_request are multi-turn slot-filling flows
    (collect fields across turns, not one lookup) — customers on Instagram
    rarely give everything in one DM.
  - notify_new_lead() / notify_complaint() fire on *every* inquiry/order,
    not just complaints, so the team never misses a sale sitting in DMs.
"""
import json
from typing import TypedDict

from groq import Groq
from langgraph.graph import StateGraph, END

from app.config import settings
from app.database import SessionLocal
from app.models import Lead, SupportTicket
from app import memory, rag, notify

_client = Groq(api_key=settings.GROQ_API_KEY) if settings.GROQ_API_KEY else None

INTENTS = ["product_inquiry", "order_request", "faq", "complaint", "chitchat"]

REQUIRED_FIELDS = {
    # Someone asking "how much is this / is this in stock" — we just need to
    # know which piece and what size so the team can confirm availability.
    "product_inquiry": ["product_name", "size"],
    # Someone ready to buy — this is the full set the team needs to pack,
    # confirm, and dispatch an order.
    "order_request": ["product_name", "size", "color", "quantity", "name", "phone", "address"],
}

# Fields worth capturing opportunistically even when not required to complete
# the lead — e.g. a customer often volunteers their city or preferred payment
# method mid-conversation even though it isn't asked for directly. We still
# only ever *ask* for the REQUIRED_FIELDS; this just stops us from throwing
# away useful info the customer already gave us unprompted.
OPTIONAL_FIELDS = ["name", "phone", "email", "city", "payment_method"]

FIELD_QUESTIONS = {
    "product_name": "Which piece are you asking about — do you have a name, or can you describe it (e.g. 'the maroon embroidered 3pc lawn suit')?",
    "size": "What size do you need — S, M, L, XL, XXL, or is it an unstitched piece?",
    "color": "Which color/colorway would you like?",
    "quantity": "How many pieces would you like to order?",
    "name": "Can I grab your name for the order?",
    "phone": "What's the best phone number (WhatsApp is fine) to reach you at?",
    "address": "What's the full delivery address — house/street, area, and city?",
}


class AgentState(TypedDict):
    session_id: str
    message: str
    history: list[dict]
    intent: str
    confidence: float
    fields: dict
    response: str
    lead_saved: bool


# ---------------------------------------------------------------------------
# LLM helpers
# ---------------------------------------------------------------------------

def _chat(system: str, user: str, json_mode: bool = False) -> str:
    if _client is None:
        # No API key configured — fail loudly in a way that's obvious during a demo,
        # rather than silently returning garbage.
        return '{"error": "GROQ_API_KEY not set"}' if json_mode else (
            "(Demo mode: no GROQ_API_KEY configured, so the assistant can't respond yet.)"
        )
    kwargs = {}
    if json_mode:
        kwargs["response_format"] = {"type": "json_object"}
    resp = _client.chat.completions.create(
        model=settings.GROQ_MODEL,
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
        temperature=0.3,
        **kwargs,
    )
    return resp.choices[0].message.content


def classify_intent(message: str, history: list[dict]) -> tuple[str, float]:
    history_text = "\n".join(f"{h['role']}: {h['content']}" for h in history[-6:])
    system = (
        "You classify messages for a Pakistani clothing brand's Instagram/web chat assistant "
        f"(unstitched and ready-to-wear lawn, chiffon, and khaddar suits). "
        f"Pick exactly one intent from: {', '.join(INTENTS)}.\n\n"
        "- product_inquiry: asking about a specific item's price, fabric, stock, or size availability\n"
        "- order_request: ready to place an order / wants to buy right now\n"
        "- faq: general question (delivery, sizing, exchange policy, payment methods, fabric care)\n"
        "- complaint: unhappy existing customer — wrong size/item, damaged, delayed, refund\n"
        "- chitchat: greetings, thanks, casual talk, questions about the conversation itself\n\n"
        'Respond ONLY as JSON: {"intent": "...", "confidence": 0.0-1.0}. No other text.'
    )
    user = f"Recent conversation:\n{history_text}\n\nLatest message: {message}"
    raw = _chat(system, user, json_mode=True)
    try:
        data = json.loads(raw)
        intent = data.get("intent", "faq")
        confidence = float(data.get("confidence", 0.5))
        if intent not in INTENTS:
            intent = "faq"
        return intent, confidence
    except (json.JSONDecodeError, ValueError):
        return "faq", 0.4


def extract_fields(lead_type: str, message: str, history: list[dict], existing: dict) -> dict:
    history_text = "\n".join(f"{h['role']}: {h['content']}" for h in history[-6:])
    # Always try to capture required fields, plus any optional fields
    # (name/phone/city/payment_method) not already required for this
    # lead_type — so a customer volunteering their city during a product
    # inquiry doesn't get lost.
    required = REQUIRED_FIELDS[lead_type]
    fields = required + [f for f in OPTIONAL_FIELDS if f not in required]
    system = (
        f"Extract these fields from the conversation if present: {', '.join(fields)}. "
        f"Already known: {json.dumps(existing)}. "
        "Only extract new information from the latest message and recent context. "
        "Only fill a field if the customer actually stated it — never guess or infer. "
        'Respond ONLY as JSON with those exact keys, using null for anything not mentioned. '
        'Example: {"product_name": "maroon embroidered 3pc lawn suit", "size": "M", "color": null}'
    )
    user = f"Recent conversation:\n{history_text}\n\nLatest message: {message}"
    raw = _chat(system, user, json_mode=True)
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        return {}


def generate_reply(system: str, message: str, history: list[dict]) -> str:
    history_text = "\n".join(f"{h['role']}: {h['content']}" for h in history[-6:])
    user = f"Recent conversation:\n{history_text}\n\nLatest message: {message}"
    return _chat(system, user)


# ---------------------------------------------------------------------------
# Graph nodes
# ---------------------------------------------------------------------------

def node_classify(state: AgentState) -> AgentState:
    intent, confidence = classify_intent(state["message"], state["history"])
    state["intent"] = intent
    state["confidence"] = confidence
    return state


def node_slot_filling(state: AgentState) -> AgentState:
    """Shared logic for product_inquiry and order_request."""
    intent = state["intent"]
    session_id = state["session_id"]

    extracted = extract_fields(intent, state["message"], state["history"], state["fields"])
    fields = memory.update_lead_fields(session_id, extracted)
    state["fields"] = fields

    required = REQUIRED_FIELDS[intent]
    missing = [f for f in required if f not in fields]

    if missing:
        next_field = missing[0]
        business = settings.BUSINESS_NAME
        system = (
            f"You are the Instagram/web chat assistant for {business}, a Pakistani clothing brand "
            "selling unstitched and ready-to-wear lawn, chiffon and khaddar suits. "
            "Reply warmly and briefly (1-2 sentences), acknowledge what the customer just said, "
            f"then ask this specific question naturally: '{FIELD_QUESTIONS[next_field]}' "
            "Do not ask for anything else in this turn."
        )
        state["response"] = generate_reply(system, state["message"], state["history"])
        state["lead_saved"] = False
        return state

    # All required fields present — save the lead and notify the owner.
    db = SessionLocal()
    try:
        lead = Lead(
            session_id=session_id,
            lead_type=intent,
            name=fields.get("name"),
            phone=fields.get("phone"),
            email=fields.get("email"),
            product_name=fields.get("product_name"),
            size=fields.get("size"),
            color=fields.get("color"),
            quantity=fields.get("quantity"),
            city=fields.get("city"),
            address=fields.get("address"),
            payment_method=fields.get("payment_method"),
            notes=fields.get("notes"),
            status="new",
        )
        db.add(lead)
        db.commit()
        db.refresh(lead)
        notify.notify_new_lead(lead)
    finally:
        db.close()

    memory.clear_lead_fields(session_id)
    kind = "product inquiry" if intent == "product_inquiry" else "order"
    business = settings.BUSINESS_NAME
    system = (
        f"You are the chat assistant for {business}. The customer's {kind} is now complete "
        "and has been sent to the team. Thank them warmly, confirm the team will follow up "
        "shortly on WhatsApp/Instagram to confirm details and payment, and keep it to 1-2 sentences."
    )
    state["response"] = generate_reply(system, state["message"], state["history"])
    state["lead_saved"] = True
    return state


def node_faq(state: AgentState) -> AgentState:
    hits = rag.search_faq(state["message"], n_results=3)
    context = "\n\n".join(h["text"] for h in hits) if hits else "No matching FAQ content found."
    business = settings.BUSINESS_NAME
    system = (
        f"You are the chat assistant for {business}, a Pakistani clothing brand. "
        "Answer the customer's question using ONLY the FAQ context below. "
        "If the context doesn't cover it, say you're not sure and offer to have the "
        "team follow up directly. Keep answers short and friendly.\n\n"
        f"FAQ CONTEXT:\n{context}"
    )
    state["response"] = generate_reply(system, state["message"], state["history"])
    return state


def node_complaint(state: AgentState) -> AgentState:
    db = SessionLocal()
    try:
        ticket = SupportTicket(
            session_id=state["session_id"],
            message=state["message"],
            status="open",
        )
        db.add(ticket)
        db.commit()
        db.refresh(ticket)
        notify.notify_complaint(ticket)
    finally:
        db.close()

    business = settings.BUSINESS_NAME
    system = (
        f"You are the chat assistant for {business}. The customer has a complaint or issue "
        "(wrong size/item, damaged piece, delayed order, or refund) needing a real person. "
        "Acknowledge it with genuine empathy, tell them you've flagged it for the team to reach "
        "out directly and soon, and do NOT attempt to resolve it yourself. Keep it to 1-2 sentences."
    )
    state["response"] = generate_reply(system, state["message"], state["history"])
    return state


def node_chitchat(state: AgentState) -> AgentState:
    business = settings.BUSINESS_NAME
    system = (
        f"You are the friendly Instagram/web chat assistant for {business}, a Pakistani clothing "
        "brand. Respond naturally and briefly to greetings/thanks/small talk. If it fits, gently "
        "mention you can help find a piece or take an order."
    )
    state["response"] = generate_reply(system, state["message"], state["history"])
    return state


def node_low_confidence(state: AgentState) -> AgentState:
    """Confidence-gated fallback."""
    state["response"] = (
        "Just to make sure I point you the right way — are you asking about a piece we sell, "
        "ready to place an order, or do you have a question about delivery/sizing/returns?"
    )
    return state


def route_after_classify(state: AgentState) -> str:
    if state["confidence"] < settings.CONFIDENCE_THRESHOLD:
        return "low_confidence"
    return state["intent"]


# ---------------------------------------------------------------------------
# Graph assembly
# ---------------------------------------------------------------------------

def build_graph():
    graph = StateGraph(AgentState)

    graph.add_node("classify", node_classify)
    graph.add_node("product_inquiry", node_slot_filling)
    graph.add_node("order_request", node_slot_filling)
    graph.add_node("faq", node_faq)
    graph.add_node("complaint", node_complaint)
    graph.add_node("chitchat", node_chitchat)
    graph.add_node("low_confidence", node_low_confidence)

    graph.set_entry_point("classify")
    graph.add_conditional_edges(
        "classify",
        route_after_classify,
        {
            "product_inquiry": "product_inquiry",
            "order_request": "order_request",
            "faq": "faq",
            "complaint": "complaint",
            "chitchat": "chitchat",
            "low_confidence": "low_confidence",
        },
    )
    for node in ["product_inquiry", "order_request", "faq", "complaint", "chitchat", "low_confidence"]:
        graph.add_edge(node, END)

    return graph.compile()


_graph = build_graph()


def run_agent(session_id: str, message: str) -> dict:
    history = memory.get_history(session_id)
    fields = memory.get_lead_fields(session_id)
    active_intent = memory.get_active_intent(session_id)

    state: AgentState = {
        "session_id": session_id,
        "message": message,
        "history": history,
        "intent": active_intent or "",
        "confidence": 1.0 if active_intent else 0.0,
        "fields": fields,
        "response": "",
        "lead_saved": False,
    }

    if active_intent:
        # Already mid-way through a product inquiry or order — keep going
        # with that same intent instead of re-classifying every short reply.
        # (A bare 'M' or 'maroon' has too little context alone and can
        # otherwise get misread as a different intent, flipping the flow.)
        result = node_slot_filling(state)
    else:
        result = _graph.invoke(state)
        if result["intent"] in REQUIRED_FIELDS and not result["lead_saved"]:
            memory.set_active_intent(session_id, result["intent"])

    if result["lead_saved"]:
        memory.clear_active_intent(session_id)

    memory.add_message(session_id, "user", message)
    memory.add_message(session_id, "assistant", result["response"])

    return {
        "reply": result["response"],
        "intent": result["intent"] if result["confidence"] >= settings.CONFIDENCE_THRESHOLD else "clarifying",
        "confidence": result["confidence"],
    }
