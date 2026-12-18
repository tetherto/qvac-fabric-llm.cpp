#ifndef __SD_RUNTIME_DFLOW_SAMPLING_H__
#define __SD_RUNTIME_DFLOW_SAMPLING_H__

#include <array>
#include "model/common/dflow_native.hpp"
#include "runtime/denoiser.hpp"

namespace DFlowNative {
    inline std::vector<float> schedule(int steps, int width, int height, bool beta = false, bool finite_endpoint = false) {
        require(steps > 0 && steps <= 1000 && width > 0 && height > 0, "invalid DFlow schedule dimensions");
        const float shift = float(std::min(0., -.25 - std::log(double(width) * height / 65536.)));
        std::vector<float> result(steps + 1);
        result[0] = 1.f;
        for (int i = 1; i < steps; ++i) {
            float t = float(steps - i) / float(steps);
            if (beta) {
                const int index         = steps - i;
                const float increment   = 1.f / float(steps);
                const float probability = index < (steps + 1) / 2 ? float(index) * increment : 1.f - float(steps - index) * increment;
                t                       = float(BetaScheduler::beta_ppf(probability, 1.25, 1.25));
            }
            const float logit = std::log(t / (1.f - t));
            result[i]         = 1.f / (1.f + std::exp(-(logit - .5f * shift)));
        }
        if (finite_endpoint) {
            result[0] = .9999f;
            if (result[1] >= result[0])
                result[0] = std::nextafter(result[1], 1.f);
            require(result[0] < 1.f, "no finite noisy endpoint fits this schedule");
        }
        for (int i = 0; i < steps; ++i)
            require(std::isfinite(result[i]) && result[i] > result[i + 1], "DFlow timesteps must strictly decrease");
        return result;
    }

    class ERSDE {
        std::vector<float> times_, lambdas_, previous_, derivative_;
        std::array<float, 16> nodes_, weights_;

        static float noise_scale(float lambda) {
            return lambda * (std::exp(std::pow(lambda, .3f)) + 10.f);
        }

    public:
        explicit ERSDE(const std::vector<float>& times)
            : times_(times), lambdas_(times.size()) {
            for (size_t i = 0; i + 1 < times.size(); ++i) {
                require(times[i] > 0.f && times[i] < 1.f && times[i] > times[i + 1], "invalid ER-SDE timestep");
                lambdas_[i] = std::exp(-(std::log1p(-times[i]) - std::log(times[i])));
                require(std::isfinite(noise_scale(lambdas_[i])), "ER-SDE noise scale overflow");
            }
            // The reference uses 16-point Gauss-Legendre quadrature in F32.
            for (int i = 0; i < 8; ++i) {
                double root  = std::cos(3.14159265358979323846 * (i + .75) / 16.5);
                double slope = 0.;
                for (int iteration = 0; iteration < 20; ++iteration) {
                    double p = 1., previous = 0.;
                    for (int n = 1; n <= 16; ++n) {
                        const double older = previous;
                        previous           = p;
                        p                  = ((2 * n - 1) * root * previous - (n - 1) * older) / n;
                    }
                    slope                   = 16 * (root * p - previous) / (root * root - 1.);
                    const double correction = p / slope;
                    root -= correction;
                    if (std::abs(correction) < 1e-14)
                        break;
                }
                nodes_[i]      = float(-root);
                nodes_[15 - i] = float(root);
                weights_[i] = weights_[15 - i] = float(2. / ((1. - root * root) * slope * slope));
            }
        }

        void step(std::vector<float>& state, const std::vector<float>& velocity, int index, float noise_multiplier, const std::vector<float>& noise) {
            require(index >= 0 && size_t(index + 1) < times_.size() && state.size() == velocity.size(), "invalid ER-SDE update");
            std::vector<float> clean(state.size());
            for (size_t i = 0; i < state.size(); ++i) {
                clean[i] = state[i] - times_[index] * velocity[i];
                require(std::isfinite(clean[i]), "non-finite ER-SDE clean estimate");
            }
            if (times_[index + 1] == 0.f) {
                state = std::move(clean);
                return;
            }
            require(index == 0 || previous_.size() == state.size(), "missing ER-SDE history");
            require(noise_multiplier == 0.f || noise.size() == state.size(), "missing ER-SDE noise");
            const float from = lambdas_[index], to = lambdas_[index + 1];
            const float alpha_from = times_[index] / from, alpha_to = times_[index + 1] / to;
            const float scaled_to = noise_scale(to), ratio = scaled_to / noise_scale(from);
            const float keep = (alpha_to / alpha_from) * ratio, denoised = alpha_to * (1.f - ratio);
            const float stochastic = noise_multiplier * (alpha_to * std::sqrt(std::max(0.f, to * to - (from * from) * (ratio * ratio))));
            float second = 0.f, third = 0.f;
            if (index > 0) {
                const float midpoint = (from + to) / 2.f, half = (from - to) / 2.f;
                for (size_t j = 0; j < nodes_.size(); ++j) {
                    const float position = midpoint + half * nodes_[j];
                    const float scale    = noise_scale(position);
                    second += weights_[j] / scale;
                    third += (weights_[j] * (position - from)) / scale;
                }
                second *= half;
                third *= half;
            }
            const float delta              = to - from;
            const float second_coefficient = alpha_to * (delta + second * scaled_to);
            const float third_coefficient  = alpha_to * ((delta * delta) / 2.f + third * scaled_to);
            std::vector<float> derivative(index > 0 ? state.size() : 0);
            for (size_t i = 0; i < state.size(); ++i) {
                float next = keep * state[i] + denoised * clean[i];
                if (index > 0) {
                    derivative[i] = (clean[i] - previous_[i]) / (from - lambdas_[index - 1]);
                    next += second_coefficient * derivative[i];
                    if (index > 1) {
                        require(derivative_.size() == state.size(), "missing ER-SDE derivative");
                        const float curvature = (derivative[i] - derivative_[i]) / ((from - lambdas_[index - 2]) / 2.f);
                        next += third_coefficient * curvature;
                    }
                }
                if (noise_multiplier != 0.f)
                    next += stochastic * noise[i];
                require(std::isfinite(next), "non-finite ER-SDE state");
                state[i] = next;
            }
            previous_   = std::move(clean);
            derivative_ = std::move(derivative);
        }
    };
}
#endif
