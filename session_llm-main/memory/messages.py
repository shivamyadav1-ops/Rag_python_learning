from datetime import datetime
from sessions.models import Message
from storage.database import Database


class MessageStore:

    def __init__(self,database: Database):
        self.database=database

    def save_message(
            self,
            session_id: str,
            role: str,
            content: str
    )->Message:

        now =datetime.now()

        cursor=self.database.connection.cursor()

       
        cursor.execute(
            """
            INSERT INTO messages (
                session_id,
                role,
                content,
                created_at
            )
            VALUES (?, ?, ?, ?)
            """,
            (
                session_id,
                role,
                content,
                now.isoformat()
            )
        )
        

        self.database.connection.commit()

        message_id=cursor.lastrowid

        return Message(
            id=message_id,
            session_id=session_id,
            role=role,
            content=content,
            created_at=now
        )


    def get_messages(self, session_id: str) -> list[Message]:

        cursor = self.database.connection.cursor()

        cursor.execute(
            """
            SELECT
                id,
                session_id,
                role,
                content,
                created_at
            FROM messages
            WHERE session_id = ?
            ORDER BY id ASC
            """,
            (session_id,)
        )

        rows = cursor.fetchall()

        messages = []

        for row in rows:

            message = Message(
                id=row["id"],
                session_id=row["session_id"],
                role=row["role"],
                content=row["content"],
                created_at=datetime.fromisoformat(
                    row["created_at"]
                )
            )

            messages.append(message)

        return messages