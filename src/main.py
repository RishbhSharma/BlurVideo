# src/main.py

from app.ui.user_interface import UI
from src.app.components.application_manager import ApplicationManager


def main():
    """
    Main function to initialize and run the application.
    """

    # Instantiate the UserInterface, passing the VideoProcessor to it.
    ui = UI(ApplicationManager())

    # Start the application
    ui.run()


if __name__ == "__main__":
    main()