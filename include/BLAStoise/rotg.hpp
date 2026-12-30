#pragma once

#include "common.hpp"


namespace blastoise{

    template <std::floating_point T>
    void rotg(T &x, T &y, T &c, T &s){

        if (x == T(0) && y == T(0)) {
            c = T(1);
            s = T(0);
            return;
        }

        bool x_maior = std::abs(x) > std::abs(y);
        T r = std::copysign(std::hypot(x, y), x_maior ? x : y);

        T z = T(1);
        if (x_maior)        z = s;
        else if (c != T(0)) z = T(1) / c;

        c = x/r;
        s = y/r;

        x=r;
        y=z;

    }
}