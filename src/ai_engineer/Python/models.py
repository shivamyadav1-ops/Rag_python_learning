from sqlalchemy import Integer, String, DateTime, func
from sqlalchemy.orm import Mapped, mapped_column
try:
    from .database import Base
except ImportError:
    from database import Base
from datetime import datetime

class User(Base):
    __tablename__ = "users"

    id:         Mapped[int]      = mapped_column(Integer, primary_key=True, autoincrement=True)
    name:       Mapped[str]      = mapped_column(String(100), nullable=False)
    email:      Mapped[str]      = mapped_column(String(255), nullable=False, unique=True)
    password:   Mapped[str]      = mapped_column(String, nullable=False)
    role:       Mapped[str]      = mapped_column(String(20), nullable=False, default="user")
    created_at: Mapped[datetime] = mapped_column(
                                       DateTime(timezone=True),
                                       server_default=func.now(),
                                       nullable=False
                                   )



