#include <cassert>
#include <cmath>
#include <iostream>
#include "kalman.hpp"

int main() {
    // 1D constant system: estimate must converge to a constant measurement
    Eigen::MatrixXd F(1, 1), B(1, 1), Q(1, 1), H(1, 1), R(1, 1), P(1, 1);
    F << 1; B << 0; Q << 1e-4; H << 1; R << 0.1; P << 1;
    Eigen::VectorXd z(1), x0(1);
    z << 5; x0 << 0;

    KalmanFilter kf(1.0, F, B, Q, H, R, P);
    kf.init();
    for (int i = 0; i < 50; ++i) kf.filter_step(z);
    assert(std::abs(kf.get_state()(0) - 5.0) < 1e-2);
    assert(kf.get_time() == 50.0);

    // init with initial guess must also set P
    KalmanFilter kf2(1.0, F, B, Q, H, R, P);
    kf2.init(10.0, x0);
    for (int i = 0; i < 50; ++i) kf2.filter_step(z);
    assert(std::abs(kf2.get_state()(0) - 5.0) < 1e-2);
    assert(kf2.get_time() == 60.0);

    std::cout << "all tests passed" << std::endl;
}
