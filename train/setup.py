from setuptools import setup, find_packages

setup(
    name="vint_train",
    version="0.1.0",
    packages=find_packages(include=["vint_train", "vint_train.*"]),
    package_data={"vint_train.data": ["data_config.yaml"]},
)
