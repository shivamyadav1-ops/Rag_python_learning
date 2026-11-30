from collections.abc import AsyncGenerator
from sqlalchemy.ext.asyncio import create_async_engine, async_sessionmaker, AsyncSession
from sqlalchemy.orm import DeclarativeBase
import os
from dotenv import load_dotenv

load_dotenv()

DATABASE_URL = os.environ.get(
    "DATABASE_URL",
    "postgresql+asyncpg://rsa_app:test123@localhost:5434/authdb"
)

# The engine = your connection pool to PostgreSQL
engine = create_async_engine(DATABASE_URL, echo=True)

# Session factory — each request gets its own session
AsyncSessionLocal = async_sessionmaker(engine, expire_on_commit=False)

# Base class for all your table models
class Base(DeclarativeBase):
    pass

# Dependency — gives each endpoint a DB session, closes it after
async def get_db() -> AsyncGenerator[AsyncSession, None]:
    async with AsyncSessionLocal() as session:
        yield session
        