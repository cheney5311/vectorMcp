"""
内置技能库

提供开箱即用的生产级技能：
- 文本处理技能
- 数据处理技能
- 文件处理技能
- API调用技能
- 数据库技能
- 工具类技能
- AI能力技能
"""

import logging

logger = logging.getLogger(__name__)


async def register_text_skills():
    """注册文本技能"""
    from .text_skills import register_text_skills as _register
    await _register()
    logger.info("Text skills registered")


async def register_data_skills():
    """注册数据技能"""
    from .data_skills import register_data_skills as _register
    await _register()
    logger.info("Data skills registered")


async def register_file_skills():
    """注册文件技能"""
    from .file_skills import register_file_skills as _register
    await _register()
    logger.info("File skills registered")


async def register_utility_skills():
    """注册工具技能"""
    from .utility_skills import register_utility_skills as _register
    await _register()
    logger.info("Utility skills registered")


async def register_api_skills():
    """注册API技能"""
    from .api_skills import register_api_skills as _register
    await _register()
    logger.info("API skills registered")


async def register_database_skills():
    """注册数据库技能"""
    from .database_skills import register_database_skills as _register
    await _register()
    logger.info("Database skills registered")


async def register_ai_skills():
    """注册AI技能"""
    from .ai import register_ai_skills as _register
    await _register()
    logger.info("AI skills registered")


async def register_all_builtin_skills():
    """注册所有内置技能"""
    await register_text_skills()
    await register_data_skills()
    await register_file_skills()
    await register_utility_skills()
    await register_api_skills()
    await register_database_skills()
    await register_ai_skills()
    logger.info("All builtin skills registered")


__all__ = [
    "register_text_skills",
    "register_data_skills",
    "register_file_skills",
    "register_utility_skills",
    "register_api_skills",
    "register_database_skills",
    "register_ai_skills",
    "register_all_builtin_skills",
]
