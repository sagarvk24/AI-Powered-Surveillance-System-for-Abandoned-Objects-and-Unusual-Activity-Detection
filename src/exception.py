import sys
from src.logger import logger


def error_message_details(error: Exception, error_details: sys) -> str:
    _, _, exc_tb = error_details.exc_info()
    file_name = exc_tb.tb_frame.f_code.co_filename
    error_message = (
        f"Error occurred in script [{file_name}] "
        f"line [{exc_tb.tb_lineno}] "
        f"message [{str(error)}]"
    )
    return error_message


class CustomException(Exception):
    def __init__(self, error_message: Exception, error_details: sys):
        super().__init__(error_message)
        self.error_message = error_message_details(error_message, error_details)

    def __str__(self) -> str:
        return self.error_message
