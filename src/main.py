# src/main.py

from app.components.application_manager import ApplicationManager
from app.ui.user_interface import UI


def main():
    # The application manager is the new central hub
    app_manager = ApplicationManager()

    # We pass the manager to the UI so it can communicate with it
    ui = UI(app_manager)

    ui.run()


if __name__ == "__main__":
    main()