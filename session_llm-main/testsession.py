from storage.database import Database
from sessions.manager import SessionManager


database = Database()

manager = SessionManager(database)


# Create sessions

session1 = manager.create_session(
    "Transformer Learning"
)

session2 = manager.create_session(
    "NLP Learning"
)

session3 = manager.create_session(
    "Advanced Transformers"
)


# Connect session3 to session1 and session2

manager.add_context_sessions(
    session3.id,
    [
        session1.id,
        session2.id
    ]
)


# Retrieve context sessions

context_ids = manager.get_context_session_ids(
    session3.id
)


print(
    "Context sessions:"
)

for session_id in context_ids:
    print(session_id)


database.close()