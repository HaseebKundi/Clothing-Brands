"""
Request/response models for chat, leads, and tickets.
"""
import datetime

from pydantic import BaseModel


class ChatRequest(BaseModel):
    session_id: str
    message: str


class ChatResponse(BaseModel):
    session_id: str
    reply: str
    intent: str
    confidence: float


class LeadOut(BaseModel):
    id: str
    created_at: datetime.datetime
    session_id: str
    name: str | None = None
    phone: str | None = None
    email: str | None = None
    lead_type: str
    product_name: str | None = None
    size: str | None = None
    color: str | None = None
    quantity: str | None = None
    city: str | None = None
    address: str | None = None
    payment_method: str | None = None
    notes: str | None = None
    status: str

    class Config:
        from_attributes = True


class TicketOut(BaseModel):
    id: str
    created_at: datetime.datetime
    session_id: str
    message: str
    status: str

    class Config:
        from_attributes = True
