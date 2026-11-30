import http
from fastapi import (
    FastAPI,
    HTTPException,
    Cookie,
    Depends,
    Response
)

from fastapi.middleware.cors import CORSMiddleware

from pydantic import BaseModel, EmailStr
from pwdlib import PasswordHash

import jwt

from datetime import datetime, timedelta, timezone
from uuid import uuid4


# =====================================================
# 1. PYDANTIC MODELS
# =====================================================

# Model used when a new user registers
class User(BaseModel):
    name: str
    email: EmailStr
    password: str


# Model used when an existing user logs in
class UserLogin(BaseModel):
    email: EmailStr
    password: str


# =====================================================
# 2. APPLICATION CONFIGURATION
# =====================================================

app = FastAPI(
    title="Auth API",
    description="JWT authentication with access + refresh token rotation.",
    version="1.0.0",
)


# Allow frontend to communicate with backend.
# Change the origin according to your frontend URL.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"]
)


# Password hashing utility
password_hash = PasswordHash.recommended()


# =====================================================
# 3. AUTHENTICATION CONFIGURATION
# =====================================================

# In production, load these secrets from environment variables.
ACCESS_SECRET_KEY = "test123"
REFRESH_SECRET_KEY = "test123"

ALGORITHM = "HS256"

# Access token expires after 30 minutes
ACCESS_TOKEN_EXPIRE_MINUTES = 30

# Refresh token expires after 7 days
REFRESH_TOKEN_EXPIRE_DAYS = 7

# Cookie configuration
# Use secure=True when running behind HTTPS.
COOKIE_SECURE = False


# =====================================================
# 4. TEMPORARY DATABASE
# =====================================================

# In-memory user database.
# Replace this with PostgreSQL/MySQL in production.

users_db = {
    "shivam@gmail.com": {
        "id": 1,
        "name": "Shivam",
        "email": "shivam@gmail.com",
        # Replace with a real hash before testing login.
        "password": password_hash.hash("password123"),
        "role": "user"
    }
}


# Active refresh token sessions.
#
# Structure:
# {
#     "unique_jti": user_id
# }
#
# A refresh token is considered valid only if
# its jti exists in this dictionary.
#
# In production, use Redis or a database.

refresh_sessions = {}


# =====================================================
# 5. CREATE ACCESS TOKEN
# =====================================================

def create_access_token(user_id: int):

    # JWT payload contains user identification,
    # token type and expiration time.

    payload = {
        "sub": str(user_id),

        # Identifies this as an access token
        "type": "access",

        "exp": datetime.now(timezone.utc)
               + timedelta(minutes=ACCESS_TOKEN_EXPIRE_MINUTES)
    }

    # Sign the JWT using the access token secret
    token = jwt.encode(
        payload,
        ACCESS_SECRET_KEY,
        algorithm=ALGORITHM
    )

    return token


# =====================================================
# 6. CREATE REFRESH TOKEN
# =====================================================

def create_refresh_token(user_id: int):

    # Generate a unique ID for this refresh token.
    # This helps us identify and revoke individual tokens.

    jti = str(uuid4())

    payload = {
        "sub": str(user_id),

        # Unique refresh token identifier
        "jti": jti,

        # Identifies this as a refresh token
        "type": "refresh",

        # Refresh token expires after 7 days
        "exp": datetime.now(timezone.utc)
               + timedelta(days=REFRESH_TOKEN_EXPIRE_DAYS)
    }

    token = jwt.encode(
        payload,
        REFRESH_SECRET_KEY,
        algorithm=ALGORITHM
    )

    # Return both JWT and its unique identifier
    return token, jti


# =====================================================
# 7. GET CURRENT AUTHENTICATED USER
# =====================================================

def get_current_user(
    access_token: str | None = Cookie(default=None)
):

    # Read access token from browser cookie.
    # If it doesn't exist, reject the request.

    if not access_token:
        raise HTTPException(
            status_code=401,
            detail="Access token missing"
        )

    try:

        # Decode JWT and verify its signature and expiry
        payload = jwt.decode(
            access_token,
            ACCESS_SECRET_KEY,
            algorithms=[ALGORITHM]
        )

        # Prevent refresh tokens from being used
        # to access protected endpoints.

        if payload.get("type") != "access":
            raise HTTPException(
                status_code=401,
                detail="Invalid token type"
            )

        # Extract user ID from JWT payload
        user_id = int(payload["sub"])

    except jwt.InvalidTokenError:
        raise HTTPException(
            status_code=401,
            detail="Invalid or expired access token"
        )

    except (KeyError, ValueError):
        raise HTTPException(
            status_code=401,
            detail="Invalid token payload"
        )

    # Find user using their ID
    current_user = next(
        (
            user for user in users_db.values()
            if user["id"] == user_id
        ),
        None
    )

    # Reject request if user no longer exists
    if current_user is None:
        raise HTTPException(
            status_code=401,
            detail="User not found"
        )

    return current_user


# =====================================================
# 8. HOME ENDPOINT
# =====================================================

@app.get("/")
def home():

    return {
        "message": "Authentication API is running"
    }


# =====================================================
# 9. REGISTER USER
# =====================================================

@app.post("/register",summary='summary="Register a new user')
def register_user(user: User):

    # Check whether email is already registered
    if user.email in users_db:

        raise HTTPException(
            status_code=409,
            detail="Email already registered"
        )

    # Hash password before storing it.
    # Never store plain-text passwords.

    hashed_password = password_hash.hash(user.password)

    # Create new user record
    users_db[user.email] = {
        "id": max(
            (u["id"] for u in users_db.values()),
            default=0
        ) + 1,

        "name": user.name,
        "email": user.email,
        "password": hashed_password,
        "role": "user"
    }

    return {
        "message": "Registered successfully"
    }


# =====================================================
# 10. LOGIN USER
# =====================================================

@app.post("/login",summary='summary="Login and receive auth cookies"')
def login_user(
    user: UserLogin,
    response: Response
):

    # Find user by email
    stored_user = users_db.get(user.email)

    if not stored_user:

        raise HTTPException(
            status_code=401,
            detail="Invalid email or password"
        )

    # Verify submitted password against stored hash
    if not password_hash.verify(
        user.password,
        stored_user["password"]
    ):

        raise HTTPException(
            status_code=401,
            detail="Invalid email or password"
        )

    user_id = stored_user["id"]

    # Generate access token
    access_token = create_access_token(user_id)

    # Generate refresh token
    refresh_token, jti = create_refresh_token(user_id)

    # Register refresh token as an active session
    refresh_sessions[jti] = user_id

    # Store access token in HttpOnly cookie
    response.set_cookie(
        key="access_token",
        value=access_token,
        httponly=True,
        secure=COOKIE_SECURE,
        samesite="lax",
        max_age=ACCESS_TOKEN_EXPIRE_MINUTES * 60,
        path="/"
    )

    # Store refresh token in HttpOnly cookie
    response.set_cookie(
        key="refresh_token",
        value=refresh_token,
        httponly=True,
        secure=COOKIE_SECURE,
        samesite="lax",
        max_age=REFRESH_TOKEN_EXPIRE_DAYS * 24 * 60 * 60,
        path="/"
    )

    return {
        "message": "Login successful"
    }


# =====================================================
# 11. PROTECTED PROFILE ENDPOINT
# =====================================================

@app.get("/me",summary='summary="Get current user profile"')
def get_profile(
    current_user: dict = Depends(get_current_user)
):

    # This endpoint can only be accessed
    # when a valid access token is available.

    return {
        "id": current_user["id"],
        "name": current_user["name"],
        "email": current_user["email"],
        "role": current_user["role"]
    }


# =====================================================
# 12. REFRESH ACCESS TOKEN
# =====================================================

@app.post("/refresh")
def refresh_access_token(
    response: Response,
    refresh_token: str | None = Cookie(default=None)
):

    # Step 1: Check whether refresh cookie exists

    if not refresh_token:

        raise HTTPException(
            status_code=401,
            detail="Refresh token missing"
        )

    try:

        # Step 2: Decode refresh token.
        # This verifies signature and expiration.

        payload = jwt.decode(
            refresh_token,
            REFRESH_SECRET_KEY,
            algorithms=[ALGORITHM]
        )

        # Step 3: Verify token type.
        # Access tokens must not be accepted here.

        if payload.get("type") != "refresh":

            raise HTTPException(
                status_code=401,
                detail="Invalid token type"
            )

        # Step 4: Extract user ID and unique token ID

        user_id = int(payload["sub"])
        old_jti = payload["jti"]

    except jwt.InvalidTokenError:

        raise HTTPException(
            status_code=401,
            detail="Invalid or expired refresh token"
        )

    except (KeyError, ValueError):

        raise HTTPException(
            status_code=401,
            detail="Invalid token payload"
        )

    # Step 5: Check whether this refresh token
    # is still registered as an active session.

    if refresh_sessions.get(old_jti) != user_id:

        raise HTTPException(
            status_code=401,
            detail="Refresh token revoked or already used"
        )

    # Step 6: Revoke old refresh token.
    # This is called refresh token rotation.

    del refresh_sessions[old_jti]

    # Step 7: Generate a new access token

    new_access_token = create_access_token(user_id)

    # Step 8: Generate a new refresh token

    new_refresh_token, new_jti = create_refresh_token(user_id)

    # Step 9: Register the new refresh token

    refresh_sessions[new_jti] = user_id

    # Step 10: Replace old access cookie

    response.set_cookie(
        key="access_token",
        value=new_access_token,
        httponly=True,
        secure=COOKIE_SECURE,
        samesite="lax",
        max_age=ACCESS_TOKEN_EXPIRE_MINUTES * 60,
        path="/"
    )

    # Step 11: Replace old refresh cookie

    response.set_cookie(
        key="refresh_token",
        value=new_refresh_token,
        httponly=True,
        secure=COOKIE_SECURE,
        samesite="lax",
        max_age=REFRESH_TOKEN_EXPIRE_DAYS * 24 * 60 * 60,
        path="/"
    )

    return {
        "message": "Tokens refreshed successfully"
    }


# =====================================================
# 13. LOGOUT USER
# =====================================================

@app.post("/logout")
def logout_user(
    response: Response,
    refresh_token: str | None = Cookie(default=None)
):

    # If refresh token exists, try to identify
    # and revoke its active session.

    if refresh_token:

        try:

            payload = jwt.decode(
                refresh_token,
                REFRESH_SECRET_KEY,
                algorithms=[ALGORITHM]
            )

            jti = payload.get("jti")

            # Remove refresh token from active sessions
            refresh_sessions.pop(jti, None)

        except jwt.InvalidTokenError:

            # Even if the token has expired,
            # we still clear the browser cookies.
            pass

    # Delete access token cookie
    response.delete_cookie(
        key="access_token",
        httponly=True,
        secure=COOKIE_SECURE,
        samesite="lax",
        path="/"
    )

    # Delete refresh token cookie
    response.delete_cookie(
        key="refresh_token",
        httponly=True,
        secure=COOKIE_SECURE,
        samesite="lax",
        path="/"
    )

    return {
        "message": "Logged out successfully"
    }


@app.get("/me/avatar", summary="Fetch a Gravatar avatar for the current user")
async def get_avatar(current_user: dict = Depends(get_current_user)):
    """
    Returns the Gravatar profile URL for the authenticated user.
    Demonstrates: async endpoint + non-blocking external HTTP call.
    """
    import httpx
    import hashlib
    email_hash = hashlib.md5(current_user["email"].lower().encode()).hexdigest()

    async with httpx.AsyncClient() as client:
        r = await client.get(
            f"https://www.gravatar.com/avatar/{email_hash}?d=identicon&s=200",
            follow_redirects=True
        )

    return {
        "email": current_user["email"],
        "avatar_url": f"https://www.gravatar.com/avatar/{email_hash}?d=identicon&s=200",
        "reachable": r.status_code == 200,
    }