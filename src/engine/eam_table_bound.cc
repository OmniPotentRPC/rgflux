// Upper bound of the density splines, for the place check of the bridge.
// build.rs compiles this unit with contraction off. A fused multiply-add
// moves the bound by an ulp, and that ulp can decide whether a table is
// refused.
#include "eam_table_bound.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <vector>

namespace {

/// Maximum of |left + c5 p + c4 p^2 + c3 p^3| on [0, 1]. That is the value
/// cubic of PairEAM::interpolate. Its Bernstein control points are an upper
/// bound. A critical-point sample may raise that bound and must not replace
/// it. The cancelling quadratic formula sits below the Horner peak when the
/// leading coefficient is a rounding residual: (-b - sqrt(disc)) / (2a)
/// subtracts two nearby magnitudes. The roots used here are c/q and q/a with
/// q = -1/2 (b + copysign(sqrt(disc), b)). A non-finite control point keeps
/// the sum of the absolute coefficients. A few ulps of padding stay above
/// the Horner value the spline evaluates.
double segment_abs_max(double c3, double c4, double c5, double left) {
  if (!std::isfinite(c3) || !std::isfinite(c4) || !std::isfinite(c5) ||
      !std::isfinite(left)) {
    return std::numeric_limits<double>::infinity();
  }
  const double b0 = left;
  const double b1 = left + c5 / 3.0;
  const double b2 = left + (2.0 / 3.0) * c5 + (1.0 / 3.0) * c4;
  const double b3 = left + c5 + c4 + c3;
  double bound = 0.0;
  if (!std::isfinite(b0) || !std::isfinite(b1) || !std::isfinite(b2) ||
      !std::isfinite(b3)) {
    const double coef = std::abs(left) + std::abs(c5) + std::abs(c4) + std::abs(c3);
    if (!std::isfinite(coef)) {
      return std::numeric_limits<double>::infinity();
    }
    bound = coef;
  } else {
    bound = std::max(std::max(std::abs(b0), std::abs(b1)),
                     std::max(std::abs(b2), std::abs(b3)));
  }
  const double a = 3.0 * c3;
  const double b = 2.0 * c4;
  const double c = c5;
  const double disc = b * b - 4.0 * a * c;
  if (std::isfinite(a) && std::isfinite(b) && std::isfinite(disc)) {
    auto consider = [&](double p) {
      if (!(p > 0.0) || !(p < 1.0) || !std::isfinite(p)) {
        return;
      }
      const double value = ((c3 * p + c4) * p + c5) * p + left;
      if (!std::isfinite(value)) {
        return;
      }
      bound = std::max(bound, std::abs(value));
    };
    if (a == 0.0) {
      if (b != 0.0) {
        consider(-c / b);
      }
    } else if (disc >= 0.0) {
      const double root = std::sqrt(disc);
      const double q = -0.5 * (b + std::copysign(root, b));
      if (q != 0.0 && std::isfinite(q)) {
        consider(c / q);
        consider(q / a);
      }
    }
  }
  if (!std::isfinite(bound)) {
    return bound;
  }
  if (bound > 0.0) {
    const double pad = 1.0 + 16.0 * std::numeric_limits<double>::epsilon();
    bound = std::nextafter(bound * pad, std::numeric_limits<double>::infinity());
  }
  return bound;
}

} // namespace

namespace rgflux {

/// Index-space slopes of PairEAM::interpolate, then the maximum of each
/// cubic. Constant rows keep the knot magnitude.
double max_abs_spline_value(const std::vector<double> &f) {
  const int n = static_cast<int>(f.size());
  double bound = 0.0;
  for (double value : f) {
    bound = std::max(bound, std::abs(value));
  }
  if (n < 5) {
    return bound;
  }
  std::vector<double> slope(static_cast<std::size_t>(n), 0.0);
  slope[0] = f[1] - f[0];
  slope[1] = 0.5 * (f[2] - f[0]);
  slope[static_cast<std::size_t>(n - 2)] =
      0.5 * (f[static_cast<std::size_t>(n - 1)] - f[static_cast<std::size_t>(n - 3)]);
  slope[static_cast<std::size_t>(n - 1)] =
      f[static_cast<std::size_t>(n - 1)] - f[static_cast<std::size_t>(n - 2)];
  for (int m = 3; m <= n - 2; ++m) {
    slope[static_cast<std::size_t>(m - 1)] =
        ((f[static_cast<std::size_t>(m - 3)] - f[static_cast<std::size_t>(m + 1)]) +
         8.0 * (f[static_cast<std::size_t>(m)] - f[static_cast<std::size_t>(m - 2)])) /
        12.0;
  }
  for (int m = 1; m <= n - 1; ++m) {
    const double c5 = slope[static_cast<std::size_t>(m - 1)];
    const double c5n = slope[static_cast<std::size_t>(m)];
    const double left = f[static_cast<std::size_t>(m - 1)];
    const double right = f[static_cast<std::size_t>(m)];
    const double df = right - left;
    const double c4 = 3.0 * df - 2.0 * c5 - c5n;
    const double c3 = c5 + c5n - 2.0 * df;
    bound = std::max(bound, segment_abs_max(c3, c4, c5, left));
  }
  return bound;
}

} // namespace rgflux
