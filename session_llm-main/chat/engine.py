from memory.messages import MessageStore
from llm.client import LLMClient
from sessions.manager import SessionManager


class ChatEngine:

    def __init__(
        self,
        
        message_store: MessageStore,
        session_manager: SessionManager,
        llm: LLMClient
    ):

        self.message_store = message_store
        self.session_manager = session_manager
        self.llm = llm

    def chat(
    self,
    session_id: str,
    user_message: str   
    ) -> str:

    # --------------------------------
    # 1. Save current user message
    # --------------------------------

        self.message_store.save_message(
            session_id=session_id,
            role="user",
            content=user_message
        )


        # --------------------------------
        # 2. Get linked context sessions
        # --------------------------------

        context_session_ids = (
            self.session_manager.get_context_session_ids(
                session_id
            )
        )


        # --------------------------------
        # 3. Build LLM messages
        # --------------------------------

        messages = []


        # System instruction

        messages.append(
            {
                "role": "system",
                "content": (
                    "You are a helpful AI assistant. "
                    "The conversation may contain context "
                    "from previous sessions. Use that context "
                    "when it is relevant to the user's question."
                )
            }
        )


        # --------------------------------
        # 4. Add previous session context
        # --------------------------------

        for context_session_id in context_session_ids:

            context_messages = (
                self.message_store.get_messages(
                    context_session_id
                )
            )

            for message in context_messages:

                messages.append(
                    {
                        "role": message.role,
                        "content": message.content
                    }
                )


        # --------------------------------
        # 5. Add current session history
        # --------------------------------

        current_messages = (
            self.message_store.get_messages(
                session_id
            )
        )

        for message in current_messages:

            messages.append(
                {
                    "role": message.role,
                    "content": message.content
                }
            )


        # --------------------------------
        # 6. Send everything to Llama
        # --------------------------------

        response = self.llm.generate(
            messages
        )


        # --------------------------------
        # 7. Save assistant response
        # --------------------------------

        self.message_store.save_message(
            session_id=session_id,
            role="assistant",
            content=response
        )


        return response