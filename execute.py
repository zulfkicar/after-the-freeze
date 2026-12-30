"""Refresh the saved notebook using the active environment."""
import asyncio
import sys
if sys.platform == "win32":
    asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())

import nbformat
from nbclient import NotebookClient

book = nbformat.read("AfterTheFreeze.ipynb", as_version=4)
NotebookClient(book, kernel_name="python3", timeout=90, record_timing=False).execute()
book.metadata.kernelspec = {"name": "python3", "display_name": "Python 3", "language": "python"}
nbformat.validate(book)
nbformat.write(book, "AfterTheFreeze.ipynb")
