"""使用本机 Chromium 浏览器的打印引擎导出离线报告。"""
import os
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory


def browser_path():
    """优先使用系统路径中的浏览器，兼容 Windows 常规安装目录。"""
    for name in ("chrome", "msedge", "chromium", "google-chrome", "chromium-browser"):
        path = shutil.which(name)
        if path:
            return path
    for key in ("ProgramFiles", "ProgramFiles(x86)", "LOCALAPPDATA"):
        if key in os.environ:
            for suffix in ("Google/Chrome/Application/chrome.exe", "Microsoft/Edge/Application/msedge.exe"):
                path = Path(os.environ[key]) / suffix
                if path.is_file():
                    return str(path)
    raise FileNotFoundError("导出 PDF 需要 Chrome、Edge 或 Chromium。仅生成 HTML 可设置 output.report_pdf: false")


def export_pdf(html, filename="PACS_Analysis_Report.pdf"):
    """独立临时配置避免干扰已打开的浏览器，仅在打印成功后替换旧报告。"""
    html = html.resolve()
    target = html.with_name(filename)
    with TemporaryDirectory(dir=html.parent) as temp:
        folder = Path(temp)
        pdf = folder / "report.pdf"
        command = [browser_path(), "--headless", "--no-first-run", "--disable-background-networking",
                   "--no-pdf-header-footer", f"--user-data-dir={folder / 'profile'}",
                   f"--print-to-pdf={pdf}", html.as_uri()]
        result = subprocess.run(command, capture_output=True, timeout=180,
                                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        if result.returncode or not pdf.is_file() or not pdf.stat().st_size:
            raise RuntimeError(f"打印 {html} 失败，{result.stderr.decode(errors='replace')[-1200:]}")
        pdf.replace(target)
