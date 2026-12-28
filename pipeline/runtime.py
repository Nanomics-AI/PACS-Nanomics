"""将本次命令的解释器选项提供给固定签名的适配器，不修改系统环境。"""
from contextvars import ContextVar
from dataclasses import dataclass
import sys


@dataclass(frozen=True)
class Runtime:
    """运行时路径仅对当前调用有效。未指定时使用当前 Python 和系统 Rscript。"""
    pacs_python: str = sys.executable
    rscript: str = "Rscript"
    mask_rscript: str | None = None
    gmf_library: str | None = None
    gmf_wsl: bool = False

    def r_command(self, *, masks=False):
        """构造 R 命令。指定 masks=True 时可单独使用本机的基础 R。"""
        if masks and self.mask_rscript:
            return [self.mask_rscript]
        prefix = ["wsl.exe", "--exec"] if self.gmf_wsl else []
        return prefix + [self.rscript]


runtime = ContextVar("runtime", default=Runtime())
