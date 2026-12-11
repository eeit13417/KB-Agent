from collections.abc import Iterator

from sqlalchemy.orm import Session

from app.db import SessionLocal
from fastapi import Depends, HTTPException, status
from fastapi.security import OAuth2PasswordBearer

from app.auth import decode_access_token
from app.config import settings
from app.models import User

oauth2_scheme = OAuth2PasswordBearer(tokenUrl="auth/login")
oauth2_scheme = OAuth2PasswordBearer(tokenUrl="api/auth/login")


def get_db() -> Iterator[Session]:
    with SessionLocal() as session:
        yield session


def get_current_user(
    token: str = Depends(oauth2_scheme),
    session: Session = Depends(get_db),
) -> User:
    user_id = decode_access_token(token)
    user = session.get(User, user_id) if user_id else None
    if user is None:
        raise HTTPException(
            status.HTTP_401_UNAUTHORIZED,
            "Invalid or expired token",
            {"WWW-Authenticate": "Bearer"},
        )
    return user

def is_admin(email: str) -> bool:
    """Whether the email is listed in ADMIN_EMAILS (docs/specs/agent-actions.md)."""
    admins = {entry.strip().lower() for entry in settings.admin_emails.split(",")}
    admins.discard("")
    return email.strip().lower() in admins


def get_admin_user(user: User = Depends(get_current_user)) -> User:
    if not is_admin(user.email):
        raise HTTPException(status.HTTP_403_FORBIDDEN, "Admin access required")
    return user
