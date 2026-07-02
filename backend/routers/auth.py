"""Email-only auth router.

POST /login → {email} → JWT. GET /me → current user from the bearer token.
No password, no email verification — see shared/auth.py for the rationale.
"""
import os
from fastapi import APIRouter, Depends, Request, HTTPException
from pydantic import BaseModel, EmailStr
from google.oauth2 import id_token
from google.auth.transport import requests as google_requests

from sqlalchemy.orm import Session
from models.database import UserDB
from shared.auth import create_token, get_current_user, user_id_for_email, verify_password, get_password_hash
from shared.db_session import get_db
from shared.ratelimit import limiter

router = APIRouter(prefix="/api/auth", tags=["auth"])


class RegisterRequest(BaseModel):
    email: EmailStr
    password: str

class LoginRequest(BaseModel):
    email: EmailStr
    password: str


class LoginResponse(BaseModel):
    token: str
    user_id: str
    email: str

class GoogleLoginRequest(BaseModel):
    credential: str

@router.post("/google", response_model=LoginResponse)
@limiter.limit("10/minute")
def google_login(request: Request, body: GoogleLoginRequest, db: Session = Depends(get_db)):
    client_id = os.getenv("GOOGLE_CLIENT_ID")
    if not client_id:
        raise HTTPException(status_code=500, detail="Google Client ID not configured on server.")
    try:
        idinfo = id_token.verify_oauth2_token(body.credential, google_requests.Request(), client_id)
        email = idinfo.get("email")
        if not email:
            raise HTTPException(status_code=400, detail="Google token does not contain email.")
        email = str(email).strip().lower()
        user_id = user_id_for_email(email)
        
        # Upsert user
        user = db.query(UserDB).filter(UserDB.id == user_id).first()
        if not user:
            user = UserDB(id=user_id, email=email, password_hash=None)
            db.add(user)
            db.commit()

        return LoginResponse(
            token=create_token(email),
            user_id=user_id,
            email=email,
        )
    except ValueError:
        raise HTTPException(status_code=401, detail="Invalid Google token")

@router.post("/register", response_model=LoginResponse)
@limiter.limit("5/minute")
def register(request: Request, body: RegisterRequest, db: Session = Depends(get_db)):
    email = str(body.email).strip().lower()
    user_id = user_id_for_email(email)
    
    if db.query(UserDB).filter(UserDB.id == user_id).first():
        raise HTTPException(status_code=400, detail="Email đã được đăng ký.")
        
    hashed_password = get_password_hash(body.password)
    user = UserDB(id=user_id, email=email, password_hash=hashed_password)
    db.add(user)
    db.commit()
    
    return LoginResponse(
        token=create_token(email),
        user_id=user_id,
        email=email,
    )

@router.post("/login", response_model=LoginResponse)
@limiter.limit("10/minute")
def login(request: Request, body: LoginRequest, db: Session = Depends(get_db)):
    email = str(body.email).strip().lower()
    user_id = user_id_for_email(email)
    
    user = db.query(UserDB).filter(UserDB.id == user_id).first()
    if not user:
        raise HTTPException(status_code=404, detail="Email chưa được đăng ký.")
        
    if not user.password_hash or not verify_password(body.password, user.password_hash):
        raise HTTPException(status_code=401, detail="Mật khẩu không chính xác.")
        
    return LoginResponse(
        token=create_token(email),
        user_id=user_id,
        email=email,
    )


@router.get("/me")
def me(user=Depends(get_current_user)):
    return user
