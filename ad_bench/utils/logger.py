"""
Logging module - handles text logging only, not result persistence.
"""

import logging
import os
from datetime import datetime
from typing import Dict, Any


class LoggerModule:
    def __init__(self, log_dir: str = "logs"):
        self.log_dir = log_dir
        os.makedirs(log_dir, exist_ok=True)

        self.logger = logging.getLogger("ad_bench")
        # avoid adding duplicate handlers on repeated instantiation
        if not self.logger.handlers:
            self.logger.setLevel(logging.INFO)

            log_file = os.path.join(
                log_dir, f"ad_bench_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"
            )
            file_handler = logging.FileHandler(log_file)
            file_handler.setLevel(logging.INFO)

            console_handler = logging.StreamHandler()
            console_handler.setLevel(logging.INFO)

            formatter = logging.Formatter(
                '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
            )
            file_handler.setFormatter(formatter)
            console_handler.setFormatter(formatter)

            self.logger.addHandler(file_handler)
            self.logger.addHandler(console_handler)

    def log_training_step(self, info: Dict[str, Any]):
        """Log a training step."""
        self.logger.info(f"Training Step - {info}")

    def log_evaluation_result(self, result: Dict[str, Any]):
        """Log an evaluation result."""
        self.logger.info(f"Evaluation Result - {result}")

    def log_info(self, msg: str):
        """Log an info message."""
        self.logger.info(msg)

    def log_debug(self, msg: str):
        """Log a debug message."""
        self.logger.debug(msg)

    def log_warning(self, warning_msg: str):
        """Log a warning."""
        self.logger.warning(warning_msg)

    def log_error(self, error_msg: str):
        """Log an error."""
        self.logger.error(error_msg)
