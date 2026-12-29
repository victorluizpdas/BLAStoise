#pragma once

#include <immintrin.h>
#include <type_traits>
#include <concepts>


namespace blastoise{

    template <std::floating_point  T>
    T dot(int n, const T* x, int incx, const T* y, int incy){

        T s1 = 0, s2 = 0, s3 = 0, s4 = 0;

        int indx = (incx > 0)? 0: (n-1)*(-incx);
        int indy = (incy > 0)? 0: (n-1)*(-incy);

        int i = 0;

        //PARALELIZAÇÃO AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA
        //VOU PARALELIZAR MINHA MÃE PRA AUMENTAR A PERFORMANCE
        if constexpr (std::is_same_v<T, double>) {
            if (incx == 1 && incy == 1) {
                __m256d v1 = _mm256_setzero_pd(), v2 = v1, v3 = v1, v4 = v1;

                for (; i + 16 <= n; i += 16) {
                    v1 = _mm256_fmadd_pd(_mm256_loadu_pd(x+i),    _mm256_loadu_pd(y+i),    v1);
                    v2 = _mm256_fmadd_pd(_mm256_loadu_pd(x+i+4),  _mm256_loadu_pd(y+i+4),  v2);
                    v3 = _mm256_fmadd_pd(_mm256_loadu_pd(x+i+8),  _mm256_loadu_pd(y+i+8),  v3);
                    v4 = _mm256_fmadd_pd(_mm256_loadu_pd(x+i+12), _mm256_loadu_pd(y+i+12), v4);
                }

                double t[4];
                _mm256_storeu_pd(t, _mm256_add_pd(_mm256_add_pd(v1, v2), _mm256_add_pd(v3, v4)));
                s1 = t[0] + t[1] + t[2] + t[3];
            }
        } else if constexpr (std::is_same_v<T, float>) {
            if (incx == 1 && incy == 1) {
                __m256 v1 = _mm256_setzero_ps(), v2 = v1, v3 = v1, v4 = v1;

                for (; i + 32 <= n; i += 32) {
                    v1 = _mm256_fmadd_ps(_mm256_loadu_ps(x+i),    _mm256_loadu_ps(y+i),    v1);
                    v2 = _mm256_fmadd_ps(_mm256_loadu_ps(x+i+8),  _mm256_loadu_ps(y+i+8),  v2);
                    v3 = _mm256_fmadd_ps(_mm256_loadu_ps(x+i+16), _mm256_loadu_ps(y+i+16), v3);
                    v4 = _mm256_fmadd_ps(_mm256_loadu_ps(x+i+24), _mm256_loadu_ps(y+i+24), v4);
                }

                float t[8];
                _mm256_storeu_ps(t, _mm256_add_ps(_mm256_add_ps(v1, v2), _mm256_add_ps(v3, v4)));
                for (float v : t) s1 += v;
            }
        }


        for (; i + 4 <= n; i += 4) {
            s1 += x[indx + i*incx]     * y[indy + i*incy];
            s2 += x[indx + (i+1)*incx] * y[indy + (i+1)*incy];
            s3 += x[indx + (i+2)*incx] * y[indy + (i+2)*incy];
            s4 += x[indx + (i+3)*incx] * y[indy + (i+3)*incy];
        }


        for (; i < n; i++) {
            s1 += x[indx + i*incx] * y[indy + i*incy];
        }

        return s1 + s2 + s3 + s4;
    }

}