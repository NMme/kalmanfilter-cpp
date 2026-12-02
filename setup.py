from setuptools import setup
from pybind11.setup_helpers import Pybind11Extension, build_ext

ext_modules = [
    Pybind11Extension(
        "kalmanfilter",
        ["kalman.cpp", "kalman_pybind.cpp"],
        include_dirs=["/usr/include/eigen3"],  # pybind11/eigen.h includes <Eigen/Core>
    ),
]

setup(name="kalmanfilter", cmdclass={"build_ext": build_ext}, ext_modules=ext_modules)
