# Kalman filter (C++ / Eigen, with Python bindings)

A small linear Kalman filter in C++ on top of Eigen, exposed to Python via pybind11.

- `kalman.hpp`, `kalman.cpp`: the filter (predict, update, `filter_step`, optional control input `B u`)
- `kalman_pybind.cpp`, `setup.py`: Python module `kalmanfilter`
- `test_filter.cpp`: assert-based C++ test
- `sim.py`, `sim_frequency_response.py`, `sim_oscillator.py`: simulations with plots
- `art/`: generative art sketches built on the filter idea (open in a browser)

## Requirements

```bash
sudo apt install libeigen3-dev
```

## C++ test

```bash
g++ -std=c++17 test_filter.cpp kalman.cpp -o test_filter && ./test_filter
```

## Python module

```bash
python3 -m venv .venv/py312 && source .venv/py312/bin/activate
pip install pybind11 numpy matplotlib setuptools
python setup.py build_ext --inplace
python sim.py
```

`setup.py` expects Eigen in `/usr/include/eigen3`.

## License

MIT, see [LICENSE](LICENSE).
