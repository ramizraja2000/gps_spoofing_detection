"""Run preprocessing/training, independent testing, and TFLite conversion."""

import config
import train
import test
import deploy_tflite


def run_pipeline():
    print("\n" + "#" * 70)
    print("# STEP 1/3: TRAINING")
    print("#" * 70)
    train.main()

    print("\n" + "#" * 70)
    print("# STEP 2/3: INDEPENDENT TESTING")
    print("#" * 70)
    test.main()

    if config.CONVERT_TO_TFLITE:
        print("\n" + "#" * 70)
        print("# STEP 3/3: TFLITE CONVERSION")
        print("#" * 70)
        deploy_tflite.main()

    print("\nPipeline completed.")
    print("Check outputs/models, outputs/plots, outputs/tflite, and outputs/testing_*.")


if __name__ == "__main__":
    run_pipeline()
