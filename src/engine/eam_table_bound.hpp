#pragma once

#include <vector>

namespace rgflux {

/// Upper bound of |value| over every cubic that rgpot's spline() makes of the
/// knots @p f.
double max_abs_spline_value(const std::vector<double> &f);

} // namespace rgflux
