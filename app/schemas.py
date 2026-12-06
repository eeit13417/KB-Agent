from typing import Annotated

from pydantic import BaseModel, EmailStr, Field

Question = Annotated[str, Field(min_length=1, max_length=500)]


class ChatRequest(BaseModel):
    question: Question
    # The conversation's earlier questions, oldest first (docs/specs/multi-turn.md)
    previous_questions: list[Question] = Field(default_factory=list, max_length=10)


class Citation(BaseModel):
    title: str
    article_no: str
    chapter: str | None
    source_url: str
    distance: float

class UserCreate(BaseModel):
    email: EmailStr
    password: str = Field(min_length=8, max_length=72)


class Token(BaseModel):
    access_token: str
    token_type: str = "bearer"
