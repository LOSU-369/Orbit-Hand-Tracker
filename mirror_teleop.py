# 兼容旧入口名，内部直接转到新的 main.py。
# Keep the old entry name working by forwarding to the new main.py.
from main import main


if __name__ == "__main__":
    main()
