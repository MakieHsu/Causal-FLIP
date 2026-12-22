import os
import sys
import time
import datetime
import logging
import csv
from tqdm import tqdm


class _TqdmHandler(logging.Handler):
    def emit(self, record):
        try:
            msg = self.format(record)
            tqdm.write(msg)
        except Exception:
            self.handleError(record)

class ExperimentLogger:
    def __init__(self, base_dir, config_name="default"):
        """
        Initializes the logger.

        Args:
            base_dir (str): The root directory to save experiments (e.g., 'results').
            config_name (str): A tag to identify the experiment type.
        """
        # Generate timestamped run ID: e.g., "20231027_143000_default"
        timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        self.run_id = f"{timestamp}_{config_name}"
        self.save_dir = os.path.join(base_dir, self.run_id)

        # Create directories
        os.makedirs(self.save_dir, exist_ok=True)
        os.makedirs(os.path.join(self.save_dir, "checkpoints"), exist_ok=True)

        # Setup Text Logger
        self.log_file = os.path.join(self.save_dir, "train.log")
        self.logger = logging.getLogger(self.run_id)
        self.logger.setLevel(logging.INFO)
        self.logger.propagate = False

        # File Handler
        fh = logging.FileHandler(self.log_file)
        fh.setFormatter(logging.Formatter('%(asctime)s - %(message)s'))
        self.logger.addHandler(fh)

        # Console Handler
        ch = _TqdmHandler()
        ch.setFormatter(logging.Formatter('%(message)s')) # Cleaner console output
        self.logger.addHandler(ch)

        # Setup CSV Logger
        self.csv_file = os.path.join(self.save_dir, "metrics.csv")
        self.csv_headers = []
        self.csv_file_handle = None
        self.csv_writer = None

        self.info(f"Experiment started: {self.run_id}")
        self.info(f"Saving results to: {self.save_dir}")

    def info(self, msg):
        self.logger.info(msg)

    def log_metrics(self, epoch, metrics_dict):
        """
        Logs a dictionary of metrics to CSV.
        Auto-initializes headers on first call.
        """
        # Add common fields
        data = {'timestamp': datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"), 'epoch': epoch}
        data.update(metrics_dict)

        # The two stages log different columns. Preserve earlier epochs and
        # extend the CSV atomically at a stage transition or on resume.
        if not self.csv_headers and os.path.exists(self.csv_file):
            with open(self.csv_file, newline="") as stream:
                self.csv_headers = next(csv.reader(stream), [])
        fields = self.csv_headers + [k for k in data if k not in self.csv_headers]
        if fields != self.csv_headers:
            temporary = self.csv_file + ".tmp"
            with open(temporary, "w", newline="") as output:
                writer = csv.DictWriter(output, fieldnames=fields)
                writer.writeheader()
                if self.csv_headers:
                    with open(self.csv_file, newline="") as previous:
                        writer.writerows(csv.DictReader(previous))
                writer.writerow(data)
            os.replace(temporary, self.csv_file)
            self.csv_headers = fields
        else:
            with open(self.csv_file, "a", newline="") as output:
                csv.DictWriter(output, fieldnames=fields).writerow(data)

    def close(self):
        for handler in list(self.logger.handlers):
            handler.close()
            self.logger.removeHandler(handler)

    def get_save_dir(self):
        return self.save_dir

    def get_checkpoint_dir(self):
        return os.path.join(self.save_dir, "checkpoints")
