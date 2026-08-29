# Rivaaj Studio — Instagram/Web Chat Assistant (Demo)

A lead-and-order-taking chatbot for a Pakistani clothing brand, built the same
way as the original house-cleaning chatbot: FastAPI + LangGraph + Groq for the
brain, Chroma + FastEmbed for FAQ answers, and a lightweight in-memory session
store so it feels like a real assistant across turns — not just single Q&A.

"Rivaaj Studio" and everything in `data/faq.json` is placeholder demo content.
Swap the `.env` branding and the FAQ file and this same codebase runs for any
clothing brand.

## What it does

- **product_inquiry** — customer asks about a piece (price, fabric, stock,
  size). The bot asks for the item + size, then logs a lead and pings the
  team so a real reply follows fast.
- **order_request** — customer is ready to buy. The bot collects product,
  size, color, quantity, name, phone, and address one question at a time
  (natural for Instagram DMs, where people rarely give everything at once),
  then saves the order and notifies the team.
- **faq** — delivery, sizing, fabric, payment, exchange policy — answered
  from `data/faq.json` via retrieval, not made up.
- **complaint** — wrong size/item, damaged piece, delayed order, refund.
  Logged as a support ticket and escalated to a human, never auto-resolved.
- **chitchat** — greetings/small talk.

Every new lead, order, or complaint fires a notification (SMS, Slack, or
email — whichever you've configured in `.env`; if none are set it just logs
to the console, so the demo still works with zero setup).

## Quick start

```bash
python -m venv venv
source venv/bin/activate   # Windows: venv\Scripts\activate
pip install -r requirements.txt

cp .env.example .env
# Add your GROQ_API_KEY (free at https://console.groq.com) to actually get replies.
# Everything else in .env is optional.

python seed_data.py   # creates the DB tables + builds the FAQ index (one-time)
python main.py         # starts the server AND opens the chat widget in your browser
```

That's it — `python main.py` opens `http://127.0.0.1:8000/widget/` for you
automatically, so it's a one-command demo when you're showing a brand owner.

Without a `GROQ_API_KEY` set, the widget still opens and the flow still
works, but replies will say "(Demo mode: no GROQ_API_KEY configured...)"
instead of a real answer — set the key for a live demo.

## Project structure

```
app/
  config.py     — env-based settings (branding, DB, notification channels)
  database.py   — SQLAlchemy engine/session + lightweight auto-migrations
  models.py     — Lead, SupportTicket tables
  schemas.py    — request/response models
  memory.py     — per-session chat history + in-progress order fields
  rag.py        — Chroma + FastEmbed FAQ retrieval
  notify.py     — SMS/Slack/Email alerts on every lead/order/complaint
  agent.py      — the LangGraph graph: classify -> route -> respond
main.py         — FastAPI app (/chat, /chat/stream, /leads, /tickets, /health)
seed_data.py    — one-time DB + FAQ index setup
data/faq.json   — the brand's FAQ knowledge base (swap per client)
static/index.html — the chat widget (swap branding/colors per client)
```

## Useful endpoints

- `GET /widget/` — the chat UI
- `POST /chat` — non-streaming reply (`{"session_id": "...", "message": "..."}`)
- `POST /chat/stream` — streamed reply, what the widget uses
- `GET /leads` — every product inquiry / order captured so far
- `GET /tickets` — every complaint captured so far
- `GET /health` — health check

## Adapting this for a real client

1. Update `BUSINESS_NAME`, `BUSINESS_TAGLINE`, `BUSINESS_INSTAGRAM`,
   `CURRENCY_SYMBOL` in `.env`.
2. Replace `data/faq.json` with the brand's real delivery/sizing/return/
   payment policies, then re-run `python seed_data.py`.
3. Recolor `static/index.html` (CSS variables at the top of the `<style>`
   block) to match the brand's palette/logo.
4. Add real Twilio/Slack/Resend or SMTP credentials in `.env` so leads land
   in the team's actual phone/Slack/inbox instead of just the console log.
5. Swap `DATABASE_URL` for Postgres and lock `ALLOWED_ORIGINS` down before
   putting this on a real domain.
