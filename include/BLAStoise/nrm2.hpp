#pragma once

#include <cmath>
#include <concepts>
#include <limits>

#include "dot.hpp"
#include "iamax.hpp"

namespace blastoise{

    template <std::floating_point T>
    T nrm2(int n, const T* x, int inc){
        if (n <= 0 || inc <= 0) return T(0);


        T q = dot(n, x, inc, x, inc);
        T limite = std::numeric_limits<T>::min() / std::numeric_limits<T>::epsilon();

        if (std::isnan(q)) return q;
        
        if (std::isfinite(q) && q > limite) return std::sqrt(q);

        // casos extremos
        T s = std::abs(x[iamax(n, x, inc) * inc]);
        if (s == T(0)) return T(0);
        if (std::isinf(s)) return s;

        T inv = T(1) / s;
        T soma = 0;

        if (std::isfinite(inv)) {
            for (int i = 0; i < n; i++) {
                T v = x[i*inc] * inv;
                soma += v * v;
            }
        } else {
            for (int i = 0; i < n; i++) {
                T v = x[i*inc] / s;
                soma += v * v;
            }
        }

        return s * std::sqrt(soma);
    }
}