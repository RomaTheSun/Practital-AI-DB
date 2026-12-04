"""Запускає спільний оцінювач у базовому режимі з одним викликом."""
import sys

from bench.agent import main

if __name__ == "__main__":
    sys.argv.extend(("--mode", "baseline"))
    raise SystemExit(main())
