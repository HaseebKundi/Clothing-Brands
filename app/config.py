"""
Env-based settings. Same pattern as the cleaning-business version:
everything client-specific (branding, notification channel, DB) is an env var,
so the same codebase serves any Pakistani clothing brand without code edits —
just swap the .env and data/faq.json.
"""
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    # --- LLM ---
    GROQ_API_KEY: str = ""
    GROQ_MODEL: str = "openai/gpt-oss-120b"

    # --- Database ---
    # SQLite for local dev / demos. Swap for a Postgres URL in production.
    DATABASE_URL: str = "sqlite:///./rivaaj_chatbot.db"

    # --- Branding (per client) ---
    BUSINESS_NAME: str = "Rivaaj Studio"
    BUSINESS_TAGLINE: str = "Unstitched & ready-to-wear lawn, chiffon and khaddar — made in Pakistan."
    BUSINESS_INSTAGRAM: str = "@rivaaj.studio"
    BUSINESS_TIMEZONE: str = "Asia/Karachi"
    CURRENCY_SYMBOL: str = "Rs."

    # --- CORS ---
    # Comma-separated list. Lock this to the client's real domain before going live.
    ALLOWED_ORIGINS: str = "*"

    # --- Notifications (app/notify.py) ---
    # Any of these can be left blank; notify.py degrades gracefully and logs instead.
    TWILIO_ACCOUNT_SID: str = ""
    TWILIO_AUTH_TOKEN: str = ""
    TWILIO_FROM_NUMBER: str = ""
    OWNER_PHONE_NUMBER: str = ""  # E.164 format, e.g. +923001234567

    SLACK_WEBHOOK_URL: str = ""

    SMTP_HOST: str = ""
    SMTP_PORT: int = 587
    SMTP_USER: str = ""
    SMTP_PASSWORD: str = ""
    OWNER_EMAIL: str = ""

    # HTTP-based email fallback (Resend). Use this instead of SMTP_* when the
    # host blocks outbound SMTP ports — Resend sends over plain HTTPS.
    RESEND_API_KEY: str = ""
    RESEND_FROM_EMAIL: str = "onboarding@resend.dev"

    # --- Agent behavior ---
    CONFIDENCE_THRESHOLD: float = 0.55  # below this, ask a clarifying question instead of guessing

    @property
    def cors_origins(self) -> list[str]:
        if self.ALLOWED_ORIGINS.strip() == "*":
            return ["*"]
        return [o.strip() for o in self.ALLOWED_ORIGINS.split(",") if o.strip()]


settings = Settings()
