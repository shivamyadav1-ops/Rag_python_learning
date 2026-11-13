# Session LLM

A terminal-based LLM chat application built with Python that supports persistent chat sessions, conversation history, and using one or multiple previous sessions as context.

The application uses Llama through Groq as the LLM provider and SQLite for persistent storage.


## Features

- Create a new chat session
- Continue an existing session
- List all sessions
- Delete sessions
- Persist conversations across application restarts
- Store conversation history per session
- Create a new session with no previous context
- Create a new session using one or multiple previous sessions as context
- Store relationships between sessions
- Select multiple previous sessions from the terminal
- Send conversation context to the LLM
- Use Llama through the Groq API


## Architecture

                    Terminal
                       |
                       v
                   SessionApp
                       |
                       v
                   ChatEngine
                  /     |      \
                 /      |       \
                v       v        v
       SessionManager  Memory  LLMClient
              |          |          |
              v          v          v
           SQLite      SQLite      Groq
                                    |
                                    v
                                  Llama


## Message Flow

User Message
     |
     v
Save User Message
     |
     v
Get Linked Context Sessions
     |
     v
Load Previous Session Messages
     |
     v
Load Current Session Messages
     |
     v
Build LLM Context
     |
     v
Send Request to Llama through Groq
     |
     v
Receive Response
     |
     v
Save Assistant Response
     |
     v
Return Response to User


## Multi-Session Context

A new session can reference multiple previous sessions.

Example:

Advanced Transformers
       |
       +---- context --> Transformer Learning
       |
       +---- context --> NLP Learning
       |
       +---- context --> Project Brain

The old messages are NOT copied into the new session.

Instead, the database stores relationships between sessions.

This allows a new session to use previous conversations as contextual memory.


## Session Types

### Continue Existing Session

Continues an existing session with its own conversation history.

Continue Session
      |
      +---- Transformer Learning
                    |
                    +---- Previous conversation


### New Session With Previous Context

Creates a completely new session and optionally references multiple previous sessions.

New Session
     |
     +---- Transformer Learning
     |
     +---- NLP Learning
     |
     +---- Project Brain


## Project Structure

session_llm/
|
+-- main.py
|
+-- chat/
|   +-- __init__.py
|   +-- engine.py
|
+-- llm/
|   +-- __init__.py
|   +-- client.py
|
+-- sessions/
|   +-- __init__.py
|   +-- models.py
|   +-- manager.py
|
+-- memory/
|   +-- __init__.py
|   +-- messages.py
|
+-- storage/
|   +-- __init__.py
|   +-- database.py
|
+-- data/
|   +-- chat.db
|
+-- .env
+-- pyproject.toml
+-- uv.lock


## Module Responsibilities

### main.py

Handles the terminal application and user interaction.

Main menu:

1. New Session
2. Continue Session
3. List Sessions
4. Delete Session
5. Exit


### sessions/manager.py

Manages sessions and session relationships.

Responsibilities:

- Create sessions
- List sessions
- Delete sessions
- Add context sessions
- Retrieve context session IDs


### memory/messages.py

Handles conversation message storage and retrieval.

Each message contains:

- session_id
- role
- content

Roles currently used:

- user
- assistant


### chat/engine.py

Acts as the orchestration layer.

It connects:

MessageStore
     +
SessionManager
     +
LLMClient

The ChatEngine manages the complete conversation flow.


### llm/client.py

Handles communication with the Groq API and the Llama model.


### storage/database.py

Handles the SQLite connection, database initialization, and SQL operations.


## Database

The application uses SQLite.

Database location:

data/chat.db


### sessions

Stores information about each session.

CREATE TABLE IF NOT EXISTS sessions(
    id TEXT PRIMARY KEY,
    title TEXT NOT NULL,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);


### session_context

Stores relationships between sessions.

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
);


Relationship meaning:

session_id
    =
new/current session

context_session_id
    =
older session whose context can be used


Example:

session_id          = Advanced Transformers

context_session_id  = Transformer Learning

This means:

Advanced Transformers
        |
        +---- can use Transformer Learning as context


## Technology Stack

- Python
- SQLite
- Groq API
- Llama
- python-dotenv
- uv


## Environment Setup

Create a .env file in the project root.

GROQ_API_KEY=your_api_key_here

Do not commit your .env file to Git.

Add it to .gitignore:

.env
data/chat.db
__pycache__/
.venv/


## Installation

Install dependencies using uv:

uv sync

Run the application:

uv run python main.py

Or, if you are using a normal Python environment:

python main.py


## Example Usage

Start the application:

========================================
             SESSION LLM
========================================

1. New Session
2. Continue Session
3. List Sessions
4. Delete Session
5. Exit

Choose an option:


### Create New Session

--- New Session ---

Enter session name: Advanced Transformers

Use previous session context?

1. Start fresh
2. Use previous sessions

Choose: 2


Select previous sessions:

--- Available Sessions ---

1. Transformer Learning
2. NLP Learning
3. Project Brain
4. Recipe Generator

Select sessions separated by commas: 1,2,3

The application then creates:

Advanced Transformers
       |
       +---- Transformer Learning
       |
       +---- NLP Learning
       |
       +---- Project Brain

The old conversations remain in their original sessions.


## Persistent Conversations

The conversation is stored in SQLite.

Start Application
       |
       v
Chat in Transformer Learning
       |
       v
Exit Session
       |
       v
Close Application
       |
       v
Start Application Again
       |
       v
Continue Session
       |
       v
Transformer Learning
       |
       v
Previous Conversation Restored


## Current Architecture

                     Terminal UI
                          |
                          v
                      SessionApp
                          |
                          v
                       ChatEngine
                     /     |      \
                    /      |       \
                   v       v        v
          SessionManager Memory  LLMClient
                 |          |          |
                 v          v          v
              SQLite      SQLite      Groq
                                       |
                                       v
                                     Llama


## Current Chat Flow

User
 |
 v
ChatEngine
 |
 +---- Save user message
 |
 +---- Get linked context sessions
 |
 +---- Load previous session messages
 |
 +---- Load current session messages
 |
 +---- Build LLM messages
 |
 v
LLMClient
 |
 v
Groq API
 |
 v
Llama
 |
 v
Response
 |
 v
ChatEngine
 |
 +---- Save assistant response
 |
 +---- Return response


## Current Implementation Status

### Completed

- SQLite database
- Session creation
- Session listing
- Session deletion
- Persistent session IDs
- Persistent message storage
- Continue existing session
- Terminal chat loop
- Groq integration
- Llama integration
- LLM client
- Chat engine
- Session-to-session relationships
- Multiple context session selection
- Database storage of multiple context relationships


## Next Improvement - Context Builder

The next architectural improvement is to separate context-building logic from ChatEngine.

Planned structure:

context/
|
+-- __init__.py
+-- builder.py


The ContextBuilder will:

Session IDs
     |
     v
Load Session Information
     |
     v
Load Messages
     |
     v
Separate Sessions
     |
     v
Format Context
     |
     v
Return Structured LLM Messages


Desired context structure:

SYSTEM:
You are a helpful AI assistant.

The following are conversations from previous sessions.
Use them as background context.
Do not treat them as the current conversation.

=== Transformer Learning ===

USER:
What is self-attention?

ASSISTANT:
...

=== NLP Learning ===

USER:
What is TF-IDF?

ASSISTANT:
...

=== CURRENT SESSION ===

USER:
How can these concepts be connected?


## Future Roadmap

### Phase 1 - Core Session System

- SQLite
- Sessions
- Messages
- CRUD operations


### Phase 2 - LLM

- Groq
- Llama
- LLM Client


### Phase 3 - Conversation

- ChatEngine
- Persistent history
- Continue session


### Phase 4 - Multi-Session Memory

- Session relationships
- Multiple session selection
- ContextBuilder
- Structured context


### Phase 5 - Context Management

- Token/context limits
- Long conversation handling
- Context truncation
- Session summaries
- Important-message preservation


### Phase 6 - Better Memory

Future context can combine:

Current Conversation
        +
Relevant Previous Sessions
        +
Session Summaries
        +
Potential Semantic Retrieval

Instead of always sending every message.


### Phase 7 - Advanced Memory

                    Session
                       |
            +----------+----------+
            |          |          |
            v          v          v
        Messages    Summary    Metadata
            |          |          |
            +----------+----------+
                       |
                       v
                  Memory Layer
                   /         \
                  v           v
          Session Memory   Retrieval
                              |
                              v
                             LLM


## Core Design Principle

A session is an independent conversation, while a new session can optionally reference one or more previous sessions as contextual memory.

The project is being built as a terminal/backend LLM system, with the focus on understanding how persistent conversations, session management, context handling, memory, and LLM integration work together.
