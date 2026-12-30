#pragma once

#include "common.hpp"

namespace blastoise{


    //   x' = h11*x + h12*y
    //   y' = h21*x + h22*y
    template <std::floating_point T>
    void rotm(int n, T* x, int incx, T* y, int incy, const T* param){
        const T flag = param[0];

        if (n <= 0 || flag == T(-2)) return;

        T h11 = param[1], h21 = param[2], h12 = param[3], h22 = param[4];

        if (flag == T(0)) { h11 = 1;  h22 = 1; }
        if (flag == T(1)) { h12 = 1;  h21 = -1; }

        int i = 0;

        if (incx == 1 && incy == 1){

            if constexpr (std::is_same_v<T, double>){
                const __m256d a11 = _mm256_set1_pd(h11), a12 = _mm256_set1_pd(h12);
                const __m256d a21 = _mm256_set1_pd(h21), a22 = _mm256_set1_pd(h22);

                for (; i + 4 <= n; i += 4){
                    __m256d vx = _mm256_loadu_pd(x + i);
                    __m256d vy = _mm256_loadu_pd(y + i);
                    __m256d nx, ny;

                    if (flag == T(0)){
                        nx = _mm256_fmadd_pd(a12, vy, vx);
                        ny = _mm256_fmadd_pd(a21, vx, vy);
                    } else if (flag == T(1)){
                        nx = _mm256_fmadd_pd(a11, vx, vy);
                        ny = _mm256_fmsub_pd(a22, vy, vx);
                    } else {
                        nx = _mm256_fmadd_pd(a11, vx, _mm256_mul_pd(a12, vy));
                        ny = _mm256_fmadd_pd(a21, vx, _mm256_mul_pd(a22, vy));
                    }

                    _mm256_storeu_pd(x + i, nx);
                    _mm256_storeu_pd(y + i, ny);
                }

            } else if constexpr (std::is_same_v<T, float>){
                const __m256 a11 = _mm256_set1_ps(h11), a12 = _mm256_set1_ps(h12);
                const __m256 a21 = _mm256_set1_ps(h21), a22 = _mm256_set1_ps(h22);

                for (; i + 8 <= n; i += 8){
                    __m256 vx = _mm256_loadu_ps(x + i);
                    __m256 vy = _mm256_loadu_ps(y + i);
                    __m256 nx, ny;

                    if (flag == T(0)){
                        nx = _mm256_fmadd_ps(a12, vy, vx);
                        ny = _mm256_fmadd_ps(a21, vx, vy);
                    } else if (flag == T(1)){
                        nx = _mm256_fmadd_ps(a11, vx, vy);
                        ny = _mm256_fmsub_ps(a22, vy, vx);
                    } else {
                        nx = _mm256_fmadd_ps(a11, vx, _mm256_mul_ps(a12, vy));
                        ny = _mm256_fmadd_ps(a21, vx, _mm256_mul_ps(a22, vy));
                    }

                    _mm256_storeu_ps(x + i, nx);
                    _mm256_storeu_ps(y + i, ny);
                }
            }
        }


        const int indx = (incx > 0)? 0: (n-1)*(-incx);
        const int indy = (incy > 0)? 0: (n-1)*(-incy);

        for (; i < n; i++){
            const int ix = indx + i*incx;
            const int iy = indy + i*incy;
            const T a = x[ix], b = y[iy];

            if (flag == T(0)){
                x[ix] = a + h12*b;
                y[iy] = h21*a + b;
            } else if (flag == T(1)){
                x[ix] = h11*a + b;
                y[iy] = h22*b - a;
            } else {
                x[ix] = h11*a + h12*b;
                y[iy] = h21*a + h22*b;
            }
        }
    }
}