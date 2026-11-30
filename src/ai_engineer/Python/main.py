from contextlib import asynccontextmanager
from fastapi import FastAPI, HTTPException, Cookie, Depends, Response
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, EmailStr, ConfigDict
from pwdlib import PasswordHash
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select
import jwt
from datetime import datetime, timedelta, timezone
from uuid import uuid4

from database import get_db, engine, Base
from models import User


# =====================================================
# PYDANTIC SCHEMAS
# =====================================================

class UserRegister(BaseModel):
    name: str
    email: EmailStr
    password: str

class UserLogin(BaseModel):
    email: EmailStr
    password: str

class UserResponse(BaseModel):
    id: int
    name: str
    email: str
    role: str

    model_config = ConfigDict(from_attributes=True)


# =====================================================
# APP SETUP & LIFESPAN
# =====================================================

@asynccontextmanager
async def lifespan(app: FastAPI):
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    yield

app = FastAPI(
    title="Auth API",
    description="JWT auth with access + refresh token rotation.",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

password_hash = PasswordHash.recommended()


# =====================================================
# AUTH CONFIG
# =====================================================

# Minimum 32 bytes for HS256 to comply with RFC 7518
ACCESS_SECRET_KEY             = "test123_access_secret_key_32bytes_long"
REFRESH_SECRET_KEY            = "test123_refresh_secret_key_32bytes_long"
ALGORITHM                     = "HS256"
ACCESS_TOKEN_EXPIRE_MINUTES   = 30
REFRESH_TOKEN_EXPIRE_DAYS     = 7
COOKIE_SECURE                 = False

refresh_sessions: dict[str, int] = {}  # jti → user_id


# =====================================================
# TOKEN HELPERS
# =====================================================

def create_access_token(user_id: int) -> str:
    payload = {
        "sub":  str(user_id),
        "type": "access",
        "exp":  datetime.now(timezone.utc) + timedelta(minutes=ACCESS_TOKEN_EXPIRE_MINUTES),
    }
    return jwt.encode(payload, ACCESS_SECRET_KEY, algorithm=ALGORITHM)


def create_refresh_token(user_id: int) -> tuple[str, str]:
    jti = str(uuid4())
    payload = {
        "sub":  str(user_id),
        "jti":  jti,
        "type": "refresh",
        "exp":  datetime.now(timezone.utc) + timedelta(days=REFRESH_TOKEN_EXPIRE_DAYS),
    }
    return jwt.encode(payload, REFRESH_SECRET_KEY, algorithm=ALGORITHM), jti


# =====================================================
# DEPENDENCY — authenticated user
# =====================================================

async def get_current_user(
    access_token: str | None = Cookie(default=None),
    db: AsyncSession = Depends(get_db),
) -> User:

    if not access_token:
        raise HTTPException(status_code=401, detail="Access token missing")

    try:
        payload = jwt.decode(access_token, ACCESS_SECRET_KEY, algorithms=[ALGORITHM])

        if payload.get("type") != "access":
            raise HTTPException(status_code=401, detail="Invalid token type")

        user_id = int(payload["sub"])

    except jwt.InvalidTokenError:
        raise HTTPException(status_code=401, detail="Invalid or expired access token")
    except (KeyError, ValueError):
        raise HTTPException(status_code=401, detail="Invalid token payload")

    result = await db.execute(select(User).where(User.id == user_id))
    print("result", result)
    user = result.scalar_one_or_none()

    if user is None:
        raise HTTPException(status_code=401, detail="User not found")

    return user


# =====================================================
# ROUTES
# =====================================================

@app.get("/", summary="Health check")
def home():
    return {"message": "Auth API is running"}


@app.post("/register", status_code=201, summary="Register a new user")
async def register_user(
    body: UserRegister,
    db: AsyncSession = Depends(get_db),
):
    """
    Create a new user account.
    - **email** must be unique
    - **password** stored as bcrypt hash
    """
    result = await db.execute(select(User).where(User.email == body.email))
    if result.scalar_one_or_none():
        raise HTTPException(status_code=409, detail="Email already registered")

    new_user = User(
        name=body.name,
        email=body.email,
        password=password_hash.hash(body.password),
    )
    db.add(new_user)
    await db.commit()
    await db.refresh(new_user)

    return {"message": "Registered successfully", "id": new_user.id}


@app.post("/login", summary="Login and receive auth cookies")
async def login_user(
    body: UserLogin,
    response: Response,
    db: AsyncSession = Depends(get_db),
):
    result = await db.execute(select(User).where(User.email == body.email))
    user = result.scalar_one_or_none()

    if not user or not password_hash.verify(body.password, user.password):
        raise HTTPException(status_code=401, detail="Invalid email or password")

    access_token          = create_access_token(user.id)
    refresh_token, jti    = create_refresh_token(user.id)
    refresh_sessions[jti] = user.id

    response.set_cookie(
        key="access_token", value=access_token,
        httponly=True, secure=COOKIE_SECURE,
        samesite="lax", max_age=ACCESS_TOKEN_EXPIRE_MINUTES * 60, path="/",
    )
    response.set_cookie(
        key="refresh_token", value=refresh_token,
        httponly=True, secure=COOKIE_SECURE,
        samesite="lax", max_age=REFRESH_TOKEN_EXPIRE_DAYS * 24 * 60 * 60, path="/",
    )

    return {"message": "Login successful"}


@app.get("/me", response_model=UserResponse, summary="Get current user profile")
async def get_profile(current_user: User = Depends(get_current_user)):
    """Requires a valid access token cookie."""
    return current_user


@app.post("/refresh", summary="Rotate tokens")
async def refresh_access_token(
    response: Response,
    refresh_token: str | None = Cookie(default=None),
):
    if not refresh_token:
        raise HTTPException(status_code=401, detail="Refresh token missing")

    try:
        payload = jwt.decode(refresh_token, REFRESH_SECRET_KEY, algorithms=[ALGORITHM])

        if payload.get("type") != "refresh":
            raise HTTPException(status_code=401, detail="Invalid token type")

        user_id = int(payload["sub"])
        old_jti = payload["jti"]

    except jwt.InvalidTokenError:
        raise HTTPException(status_code=401, detail="Invalid or expired refresh token")
    except (KeyError, ValueError):
        raise HTTPException(status_code=401, detail="Invalid token payload")

    if refresh_sessions.get(old_jti) != user_id:
        raise HTTPException(status_code=401, detail="Refresh token revoked or already used")

    del refresh_sessions[old_jti]

    new_access_token       = create_access_token(user_id)
    new_refresh_token, jti = create_refresh_token(user_id)
    refresh_sessions[jti]  = user_id

    response.set_cookie(
        key="access_token", value=new_access_token,
        httponly=True, secure=COOKIE_SECURE,
        samesite="lax", max_age=ACCESS_TOKEN_EXPIRE_MINUTES * 60, path="/",
    )
    response.set_cookie(
        key="refresh_token", value=new_refresh_token,
        httponly=True, secure=COOKIE_SECURE,
        samesite="lax", max_age=REFRESH_TOKEN_EXPIRE_DAYS * 24 * 60 * 60, path="/",
    )

    return {"message": "Tokens refreshed successfully"}


@app.post("/logout", summary="Logout and clear cookies")
async def logout_user(
    response: Response,
    refresh_token: str | None = Cookie(default=None),
):
    if refresh_token:
        try:
            payload = jwt.decode(refresh_token, REFRESH_SECRET_KEY, algorithms=[ALGORITHM])
            jti = payload.get("jti")
            if isinstance(jti, str):
                refresh_sessions.pop(jti, None)
        except jwt.InvalidTokenError:
            pass

    response.delete_cookie(key="access_token",  httponly=True, secure=COOKIE_SECURE, samesite="lax", path="/")
    response.delete_cookie(key="refresh_token", httponly=True, secure=COOKIE_SECURE, samesite="lax", path="/")

    return {"message": "Logged out successfully"}