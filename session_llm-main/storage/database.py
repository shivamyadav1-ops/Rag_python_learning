import sqlite3
from pathlib import Path



class Database:
    def __init__(self,db_path: str="data/chat.db"):
        self.db_path=Path(db_path)



        self.db_path.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        self.connection=sqlite3.connect(
        self.db_path,
        check_same_thread=False

         )


        self.connection.row_factory=sqlite3.Row


        self.create_tables()


    def create_tables(self):

        cursor = self.connection.cursor()

        cursor.execute("""
            CREATE TABLE IF NOT EXISTS sessions(
                id TEXT PRIMARY KEY,
                title TEXT NOT NULL,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            )
        """)

        cursor.execute("""
            CREATE TABLE IF NOT EXISTS session_context(
                session_id TEXT NOT NULL,
                context_session_id TEXT NOT NULL,

                PRIMARY KEY (
                    session_id,
                    context_session_id
                ),

                FOREIGN KEY (session_id)
                    REFERENCES sessions(id)
                    ON DELETE CASCADE,

                FOREIGN KEY (context_session_id)
                    REFERENCES sessions(id)
                    ON DELETE CASCADE
            )
        """)
        self.connection.commit()

    def close(self):
        self.connection.close()




if __name__ == "__main__":
    db = Database()

    print("Database initialized successfully.")

    db.close()