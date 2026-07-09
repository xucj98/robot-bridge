import logging
import os
import sys


DEFAULT_LOG_FORMAT = "%(asctime)s [%(name)s] %(levelname)s: %(message)s"
PROJECT_LOGGERS = ("robot_bridge", "__main__")


def get_log_level(env_var: str = "RB_LOG_LEVEL", default: str = "INFO") -> int:
    value = os.environ.get(env_var, default).strip().upper()
    if value.isdigit():
        return int(value)

    level = logging.getLevelName(value)
    if isinstance(level, int):
        return level

    print(
        f"Invalid {env_var}={value!r}; using {default}",
        file=sys.stderr,
    )
    return logging.getLevelName(default)


def configure_logging(*, force: bool = True, stream=None) -> None:
    root_level = get_log_level(env_var="RB_ROOT_LOG_LEVEL", default="INFO")
    project_level = get_log_level(env_var="RB_LOG_LEVEL", default=logging.getLevelName(root_level))

    logging.basicConfig(
        level=root_level,
        force=force,
        stream=stream,
        format=DEFAULT_LOG_FORMAT,
    )

    for logger_name in PROJECT_LOGGERS:
        logging.getLogger(logger_name).setLevel(project_level)
