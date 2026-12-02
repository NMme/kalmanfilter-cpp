#include <pybind11/pybind11.h>
#include <pybind11/eigen.h>
#include "kalman.hpp"

/*
Create python bindings for kalman filter class, in order to use a python environment
for testing the filter.
*/

namespace py = pybind11;

PYBIND11_MODULE(kalmanfilter, m) {
    py::class_<KalmanFilter>(m, "KalmanFilter")
        .def(py::init<const double,
                      const Eigen::MatrixXd&,   // F
                      const Eigen::MatrixXd&,   // B
                      const Eigen::MatrixXd&,   // Q
                      const Eigen::MatrixXd&,   // H
                      const Eigen::MatrixXd&,   // R
                      const Eigen::MatrixXd&>(),   // P
                      "Constructor with full state and observation matrices")
        .def("init", static_cast<void (KalmanFilter::*)()>(&KalmanFilter::init), "Initialize with zeros")
        .def("init", static_cast<void (KalmanFilter::*)(double, const Eigen::VectorXd&)>(&KalmanFilter::init), "Initialize with state vector")
        .def("predict", static_cast<void (KalmanFilter::*)()>(&KalmanFilter::predict), "Prediction Step")
        .def("predict", static_cast<void (KalmanFilter::*)(const Eigen::VectorXd&)>(&KalmanFilter::predict), "Prediction step with control input")
        .def("update", &KalmanFilter::update, "Update step with measurement z")
        .def("filter_step", static_cast<void (KalmanFilter::*)(const Eigen::VectorXd&)>(&KalmanFilter::filter_step), "Prediction and update step")
        .def("filter_step", static_cast<void (KalmanFilter::*)(const Eigen::VectorXd&, const Eigen::VectorXd&)>(&KalmanFilter::filter_step),
         "Prediction and update step with control input")
        .def("get_state", &KalmanFilter::get_state, "Get the current system state vector")
        .def("get_time", &KalmanFilter::get_time, "Get the current time")
        .def("get_gain", &KalmanFilter::get_gain, "Get the Kalman gain of the last update");
}
