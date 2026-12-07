"""允许用 `python -m st_director` 启动。"""

from .cli import main

if __name__ == "__main__":
    raise SystemExit(main())
