import logging
import os
#for path 

class MyLogger:
    def  __init__(self , file_name , logger_name):
        self.file_name =f"{file_name}.log"
        self.logger_name= logger_name
        current  = os.getcwd() 
        self.path = os.path.join("LOGS")
        os.makedirs(self.path,exist_ok=True)
        
    def Cli_handler(self):
        formatter =logging.Formatter('%(filename)s - %(asctime)s - %(lineno)d - %(levelname)s : %(message)s')
        cli_handler = logging.StreamHandler()
        cli_handler.setFormatter(formatter)
        return cli_handler
    def File_handler(self):
        file_path = self.path
        
        path = os.path.join(file_path ,self.file_name )
        formatter =logging.Formatter('%(filename)s - %(asctime)s - %(lineno)d - %(levelname)s : %(message)s')
        file_handler = logging.FileHandler(path )
        file_handler.setFormatter(formatter)
        return file_handler
    def custom_logger(self):
        cli = self.Cli_handler()
        file = self.File_handler()
        logger = logging.getLogger(self.logger_name)
        logger.addHandler(file)
        logger.addHandler(cli)
        logger.setLevel("DEBUG")
        
        return logger

k =MyLogger("me","jibnra")
logger = k.custom_logger()

logger.info("hey")