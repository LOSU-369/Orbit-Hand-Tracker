# 统一导出配置层入口，主程序只需要从这里拿运行配置。
# Re-export the config entry points so the main app imports from one place.
from .app_settings import AppConfig, parse_app_config

__all__ = ["AppConfig", "parse_app_config"]
