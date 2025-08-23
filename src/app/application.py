from config import video_path, logger, chosen_models
from video_processor import VideoProcessor
from user_interface import UserInterfaceTK


class Application:
    """
    Application class for managing the video processing and user interface.

    Attributes:
        video_processor (VideoProcessor): The processor for handling video files.
        user_interface (UserInterfaceTK): The user interface for the application.
    """

    def __init__(self):
        """
        Initializes the Application class.
        """
        logger.info('Program Started')

        # Initialize the video processor with the specified video path and model name
        self.video_processor = VideoProcessor(path_to_video_file=video_path, models=chosen_models)

        # Initialize the user interface with the application interface
        self.user_interface = UserInterfaceTK(application_interface=self)

    def run(self):
        """
        Runs the application by starting the user interface.
        """
        logger.info('App running')
        self.user_interface.run()