import argparse
import logging
import os

for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[name] = "1"


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    p = argparse.ArgumentParser(description="KINESIS • Learning to Walk")
    p.add_argument("command", choices=["doctor"])
    p.parse_args()
    import mujoco

    print(mujoco.__version__)


if __name__ == "__main__":
    main()
