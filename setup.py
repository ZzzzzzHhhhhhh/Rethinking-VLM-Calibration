from setuptools import find_packages, setup


setup(
    name="vlm-calib",
    version="0.1.0",
    description=(
        "Rethinking Calibration for Vision-Language Model Weight Pruning: "
        "Source Selection, Stream Design, and Module-Specific Sensitivity (AAAI 2027)"
    ),
    packages=find_packages(include=["vlm_calib", "vlm_calib.*"]),
    python_requires=">=3.9",
)
