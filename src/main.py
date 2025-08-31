# src/main.py

from app.ui.user_interface import UI

def main():
    """
    Main function to initialize and run the application.
    """

    # Instantiate the UserInterface, passing the VideoProcessor to it.
    ui = UI()

    # Start the application
    ui.run()


if __name__ == "__main__":
    main()