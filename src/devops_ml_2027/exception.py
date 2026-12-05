from devops_ml_2027.logger import logging
import sys


def error_message_detail(error, error_detail: sys):

    _, _, exc_desc = error_detail.exc_info()

    file_name = exc_desc.tb_frame.f_code.co_filename
    linha = exc_desc.tb_lineno

    error_message = (
        f"Erro ocorreu no script [{file_name}] "
        f"linha [{linha}] "
        f"mensagem [{error}]"
    )

    return error_message


class CustomException(Exception):
    def __init__(self, error_message, error_detail: sys):
        super().__init__(error_message)
        self.error_message = error_message_detail(
            error_message, error_detail=error_detail
        )

    def __str__(self):
        return self.error_message


if __name__ == "__main__":

    try:
        a=1/0
    except Exception as e:
        logging.info("N pode dividir por 0")
        raise CustomException(e,sys)