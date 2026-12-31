#pragma once

#include "common.hpp"

namespace blastoise{

    // param = {flag, h11, h21, h12, h22}
    template <std::floating_point T>
    void rotmg(T& d1, T& d2, T& x, T y, T* param){

        const T gam    = T(4096);
        const T gamsq  = gam * gam;
        const T rgamsq = T(1) / gamsq;

        T flag = 0;
        T h11 = 0, h21 = 0, h12 = 0, h22 = 0;
        bool zerar = d1 < 0;

        if (!zerar){
            const T p2 = d2 * y;

            if (p2 == 0){
                param[0] = -2;
                return;
            }

            const T p1 = d1 * x;
            const T q1 = p1 * x;
            const T q2 = p2 * y;

            if (std::abs(q1) > std::abs(q2)){
                h21 = -y / x;
                h12 = p2 / p1;
                const T u = 1 - h12*h21;

                if (u > 0){
                    flag = 0;
                    d1 /= u;
                    d2 /= u;
                    x  *= u;
                } else {
                    zerar = true;   // só por erro de arredondamento
                }
            } else if (q2 < 0){
                zerar = true;
            } else {
                flag = 1;
                h11 = p1 / p2;
                h22 = x / y;
                const T u = 1 + h11*h22;
                const T aux = d1;

                d1 = d2 / u;
                d2 = aux / u;
                x  = y * u;
            }
        }

        if (zerar){
            flag = -1;
            h11 = h12 = h21 = h22 = 0;
            d1 = d2 = x = 0;
        }

        // mantém d1 e d2 dentro de [1/gam², gam²]
        while (d1 != 0 && std::isfinite(d1) && (std::abs(d1) <= rgamsq || std::abs(d1) >= gamsq)){
            // para reescalar, H precisa dos quatro valores (flag -1)
            if (flag == 0){ h11 = 1;  h22 = 1; }
            if (flag == 1){ h21 = -1; h12 = 1; }
            flag = -1;
            const T f = (std::abs(d1) <= rgamsq) ? gam : T(1) / gam;
            d1 *= f * f;
            x /= f;  h11 /= f;  h12 /= f;
        }

        while (d2 != 0 && std::isfinite(d2) && (std::abs(d2) <= rgamsq || std::abs(d2) >= gamsq)){
            // para reescalar, H precisa dos quatro valores (flag -1)
            if (flag == 0){ h11 = 1;  h22 = 1; }
            if (flag == 1){ h21 = -1; h12 = 1; }
            flag = -1;
            const T f = (std::abs(d2) <= rgamsq) ? gam : T(1) / gam;
            d2 *= f * f;
            h21 /= f;  h22 /= f;
        }


        if (flag < 0){
            param[1] = h11;  param[2] = h21;  param[3] = h12;  param[4] = h22;
        } else if (flag == 0){
            param[2] = h21;  param[3] = h12;
        } else {
            param[1] = h11;  param[4] = h22;
        }
        param[0] = flag;
    }
}