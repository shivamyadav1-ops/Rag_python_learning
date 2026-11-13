from storage.database import Database
from sessions.manager import SessionManager
from memory.messages import MessageStore
from llm.client import LLMClient
from chat.engine import ChatEngine


class SessionApp:

    def __init__(self):

        self.database = Database()

        self.session_manager = SessionManager(
            self.database
        )

        self.message_store = MessageStore(
            self.database
        )

        self.llm = LLMClient()

        self.chat_engine = ChatEngine(
            message_store=self.message_store,
            session_manager=self.session_manager,
            llm=self.llm
        )

    def run(self):

        while True:

            self.show_menu()

            choice = input(
                "\nChoose an option: "
            ).strip()

            if choice == "1":
                self.create_session()

            elif choice == "2":
                self.continue_session()

            elif choice == "3":
                self.list_sessions()

            elif choice == "4":
                self.delete_session()

            elif choice == "5":
                self.exit()

                break

            else:
                print("\nInvalid option.")

    def show_menu(self):

        print("\n")
        print("=" * 40)
        print("             SESSION LLM")
        print("=" * 40)

        print("\n1. New Session")
        print("2. Continue Session")
        print("3. List Sessions")
        print("4. Delete Session")
        print("5. Exit")

    def create_session(self):

        print("\n--- New Session ---")

        title = input(
            "Enter session name: "
        ).strip()

        if not title:
            print("Session name cannot be empty.")
            return

        # Create the new session

        session = self.session_manager.create_session(
            title
        )

        print("\n✓ Session created")
        print("ID:", session.id)
        print("Title:", session.title)

        # Ask whether to use previous context

        print("\nUse previous session context?")

        print("1. Start fresh")
        print("2. Use previous sessions")

        choice = input(
            "\nChoose: "
        ).strip()

        if choice == "1":

            print("\nStarting fresh session.")

        elif choice == "2":

            selected_sessions = (
                self.select_context_sessions()
            )

            if not selected_sessions:

                print(
                    "\nNo context sessions selected."
                )

                return

            context_ids = [
                session.id
                for session in selected_sessions
            ]

            self.session_manager.add_context_sessions(
                session.id,
                context_ids
            )

            print(
                f"\n✓ Added {len(context_ids)} "
                "context session(s)."
            )

            print("\nSelected sessions:")

            for selected in selected_sessions:

                print(
                    f"  ✓ {selected.title}"
                )

        else:

            print("\nInvalid choice.")
            print("Starting fresh session.")

    def list_sessions(self):

        print("\n--- Available Sessions ---")

        sessions = self.session_manager.list_sessions()

        if not sessions:
            print("No sessions found.")
            return

        for index, session in enumerate(
            sessions,
            start=1
        ):

            print(
                f"{index}. {session.title}"
            )

            print(
                f"   ID: {session.id}"
            )

    def continue_session(self):

        print("\n--- Continue Session ---")

        sessions = self.session_manager.list_sessions()

        if not sessions:
            print("No sessions available.")
            return

        for index, session in enumerate(
            sessions,
            start=1
        ):
            print(
                f"{index}. {session.title}"
            )

        choice = input(
            "\nSelect session number: "
        ).strip()

        if not choice.isdigit():
            print("Invalid selection.")
            return

        index = int(choice)

        if index < 1 or index > len(sessions):
            print("Invalid session number.")
            return

        selected_session = sessions[index - 1]

        self.chat_session(
            selected_session.id,
            selected_session.title
        )
    def delete_session(self):

        print("\n--- Delete Session ---")

        sessions = self.session_manager.list_sessions()

        if not sessions:
            print("No sessions available.")
            return

        for index, session in enumerate(
            sessions,
            start=1
        ):

            print(
                f"{index}. {session.title}"
            )

        choice = input(
            "\nSelect session number: "
        ).strip()

        if not choice.isdigit():
            print("Invalid selection.")
            return

        index = int(choice)

        if index < 1 or index > len(sessions):
            print("Invalid session number.")
            return

        selected_session = sessions[index - 1]

        deleted = self.session_manager.delete_session(
            selected_session.id
        )

        if deleted:
            print(
                f"\n✓ Deleted: {selected_session.title}"
            )

        else:
            print("\nSession could not be deleted.")

    def exit(self):

        print("\nClosing Session LLM...")

        self.database.close()

        print("Goodbye!")


    def chat_session(
        self,
        session_id: str,
        session_title: str
    ):

        print("\n")
        print("=" * 50)
        print(session_title)
        print("=" * 50)

        print("\nType 'exit' to leave the session.")

        # Load previous conversation

        messages = self.message_store.get_messages(
            session_id
        )

        if messages:

            print("\nPrevious conversation:\n")

            for message in messages:

                if message.role == "user":
                    print(
                        f"You: {message.content}"
                    )

                elif message.role == "assistant":
                    print(
                        f"AI: {message.content}"
                    )

            print("\n" + "-" * 50)

        # Chat loop

        while True:

            user_message = input(
                "\nYou: "
            ).strip()

            if not user_message:
                continue

            if user_message.lower() == "exit":
                print("\nLeaving session...")
                break

            try:

                response = self.chat_engine.chat(
                    session_id=session_id,
                    user_message=user_message
                )

                print(
                    f"\nAI: {response}"
                )

            except Exception as e:

                print(
                    f"\nError: {e}"
                )




    def select_context_sessions(self):

        sessions = self.session_manager.list_sessions()

        if not sessions:
            print("\nNo previous sessions available.")
            return []

        print("\n--- Available Sessions ---")

        for index, session in enumerate(
            sessions,
            start=1
        ):

            print(
                f"{index}. {session.title}"
            )

        choice = input(
            "\nSelect sessions separated by commas: "
        ).strip()

        if not choice:
            return []

        selected_sessions = []

        parts = choice.split(",")

        for part in parts:

            part = part.strip()

            if not part.isdigit():

                print(
                    f"Invalid selection: {part}"
                )

                continue

            index = int(part)

            if index < 1 or index > len(sessions):

                print(
                    f"Invalid session number: {index}"
                )

                continue

            selected_session = sessions[index - 1]

            # Avoid duplicates

            if selected_session not in selected_sessions:

                selected_sessions.append(
                    selected_session
                )

        return selected_sessions

if __name__ == "__main__":

    app = SessionApp()

    app.run()