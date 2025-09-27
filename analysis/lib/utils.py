import os
import sys
import logging
import subprocess

from pathlib import Path
from distutils.version import LooseVersion

from mne.utils import logger
from mne.utils._logging import WrapStdOut


def pull_mb_dataset(online, local):
    pass


def _get_git_head(path):
    """Aux function to read HEAD from git"""
    if not path.exists():
        raise ValueError("This path does not exist: {}".format(path))
    command = "git rev-parse --verify HEAD"
    process = subprocess.Popen(
        command, stdout=subprocess.PIPE, shell=True, cwd=str(path)
    )
    proc_stdout = process.communicate()[0].strip()
    del process
    return proc_stdout


def get_versions(sys):
    """Import stuff and get versions if module

    Parameters
    ----------
    sys : module
        The sys module object.

    Returns
    -------
    module_versions : dict
        The module names and corresponding versions.
    """
    module_versions = {}
    module_versions["python"] = sys.version
    for name, module in sys.modules.copy().items():
        if "." in name:
            continue
        if "_curses" == name:
            continue
        module_version = LooseVersion(getattr(module, "__version__", None))
        module_version = getattr(module_version, "vstring", None)
        if module_version is None:
            module_version = None
        # elif "git" in module_version or "dev" in module_version:
        #     git_path = Path(module.__file__).resolve().parent
        #     head = _get_git_head(git_path)
        #     module_version += f"-HEAD:{head}"

        module_versions[name] = module_version
    return module_versions


def log_versions():
    versions = get_versions(sys)
    logger.info("===== Lib Versions =====")
    logger.info(f"Python: {versions['python']}")
    logger.info(f"Numpy: {versions['numpy']}")
    logger.info(f"Scipy: {versions['scipy']}")
    logger.info(f"MNE: {versions['mne']}")
    if "pandas" in versions:
        logger.info(f"Pandas: {versions['pandas']}")
    if "sklearn" in versions:
        logger.info(f"scikit-learn: {versions['sklearn']}")
    if "neurokit2" in versions:
        logger.info(f"Neurokit2: {versions['neurokit2']}")
    if "nice" in versions:
        logger.info(f"nice: {versions['nice']}")
    # TODO: Log nice extensions versions
    logger.info("========================")


def configure_logging():
    """Set format to file logging and add stdout logging
    Log file messages will be: DATE - LEVEL - MESSAGE
    """
    handlers = logger.handlers
    output_format = "%(asctime)s - DAB - %(levelname)s - %(message)s"
    date_format = "%d/%m/%Y %H:%M:%S"
    for h in handlers:
        if not isinstance(h, logging.FileHandler):
            logger.removeHandler(h)
            print(f"Removing handler {h}")
        else:
            h.setFormatter(logging.Formatter(output_format, datefmt=date_format))
    lh = logging.StreamHandler(WrapStdOut())
    lh.setFormatter(logging.Formatter(output_format))
    logger.addHandler(lh)


def remove_file_logging():
    """Close and remove logging to file"""
    handlers = logger.handlers
    for h in handlers:
        if isinstance(h, logging.FileHandler):
            h.close()
            logger.removeHandler(h)
