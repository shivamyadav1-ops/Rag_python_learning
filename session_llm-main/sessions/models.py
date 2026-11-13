from dataclasses import dataclass

from datetime import datetime



@dataclass

class Session:
    id:str
    title:str
    created_at:datetime
    updated_at:datetime


@dataclass

class Message:
    id:int|None
    session_id:str
    role:str
    content:str
    created_at:datetime
    