from datetime import datetime
from uuid import uuid4

from .models import Session
from storage.database import Database



class SessionManager:

    def __init__(self,database:Database):
        self.database=database

    def create_session(self,title: str)->Session:
        session_id=str(uuid4())
        now=datetime.now()
        session=Session(
            id=session_id,
            title=title,
            created_at=now,
            updated_at=now

        )

        cursor=self.database.connection.cursor()

        cursor.execute(
            """
        INSERT INTO sessions(
        id,
        title,
        created_at,
        updated_at
        )
        VALUES(?,?,?,?)

        """,

        (session.id,
         session.title,
         session.created_at.isoformat(),
         session.updated_at.isoformat()
         )


        )
        self.database.connection.commit()
        return session


    def add_context_sessions(
        self,
        session_id: str,
        context_session_ids: list[str]
    ):
        cursor = self.database.connection.cursor()

        for context_session_id in context_session_ids:

            if session_id == context_session_id:
                continue

            cursor.execute(
                """
                INSERT OR IGNORE INTO session_context(
                    session_id,
                    context_session_id
                )
                VALUES (?, ?)
                """,
                (
                    session_id,
                    context_session_id
                )
            )

        self.database.connection.commit()



    def list_sessions(self)->list[Session]:

        cursor=self.database.connection.cursor()


        cursor.execute(
            """
            SELECT
            id,
            title,
            created_at,
            updated_at
            FROM sessions ORDER BY updated_at DESC

            """
        )

        rows=cursor.fetchall()

        sessions=[]

        for row in rows:
         session=Session(
            id=row['id'],
            title=row['title'],
            created_at=datetime.fromisoformat(row["created_at"]),
            updated_at=datetime.fromisoformat(row['updated_at'])
        ) 

         sessions.append(session)


        return sessions

    def delete_session(self, session_id: str)-> bool:
       cursor=self.database.connection.cursor()

       cursor.execute("""
        DELETE FROM sessions
        WHERE id=?
        """,(session_id,))

       self.database.connection.commit()

       return cursor.rowcount>0

    def get_context_session_ids(
        self,
        session_id: str
    ) -> list[str]:

        cursor = self.database.connection.cursor()

        cursor.execute(
            """
            SELECT context_session_id
            FROM session_context
            WHERE session_id = ?
            """,
            (session_id,)
        )

        rows = cursor.fetchall()

        return [
            row["context_session_id"]
            for row in rows
        ]