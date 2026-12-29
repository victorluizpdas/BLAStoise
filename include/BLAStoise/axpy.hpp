#pragma once

#include <immintrin.h>
#include <type_traits>
#include <concepts>


namespace blastoise{

    template <std::floating_point  T>
    void axpy(int n, T alpha, const T* x, int incx, T* y, int incy){

        if(n<=0 || alpha == 0) return;

        int indx = (incx > 0)? 0: (n-1)*(-incx);
        int indy = (incy > 0)? 0: (n-1)*(-incy);
        int i = 0;

        
        if constexpr (std::is_same_v<T, double>) {
            if (incx == 1 && incy == 1) {
                __m256d x1 = _mm256_setzero_pd(), x2 = x1, x3 = x1, x4 = x1;
                __m256d y1 = _mm256_setzero_pd(), y2 = y1, y3 = y1, y4 = y1;
                __m256d esc = _mm256_set1_pd(alpha);

                for (; i + 16 <= n; i += 16) {
                    y1 = _mm256_fmadd_pd(_mm256_loadu_pd(x+i),esc,    _mm256_loadu_pd(y+i));
                    y2 = _mm256_fmadd_pd(_mm256_loadu_pd(x+i+4),esc,  _mm256_loadu_pd(y+i+4));
                    y3 = _mm256_fmadd_pd(_mm256_loadu_pd(x+i+8),esc,  _mm256_loadu_pd(y+i+8));
                    y4 = _mm256_fmadd_pd(_mm256_loadu_pd(x+i+12),esc, _mm256_loadu_pd(y+i+12));

                    _mm256_storeu_pd(y+i,y1);
                    _mm256_storeu_pd(y+i+4,y2);
                    _mm256_storeu_pd(y+i+8,y3);
                    _mm256_storeu_pd(y+i+12,y4);
                }

            }
        } else if constexpr (std::is_same_v<T, float>) {
            if (incx == 1 && incy == 1) {
                __m256 x1 = _mm256_setzero_ps(), x2 = x1, x3 = x1, x4 = x1;
                __m256 y1 = _mm256_setzero_ps(), y2 = y1, y3 = y1, y4 = y1;
                __m256 esc = _mm256_set1_ps(alpha);

                for (; i + 32 <= n; i += 32) {
                    y1 = _mm256_fmadd_ps(_mm256_loadu_ps(x+i),esc,    _mm256_loadu_ps(y+i));
                    y2 = _mm256_fmadd_ps(_mm256_loadu_ps(x+i+8),esc,  _mm256_loadu_ps(y+i+8));
                    y3 = _mm256_fmadd_ps(_mm256_loadu_ps(x+i+16),esc,  _mm256_loadu_ps(y+i+16));
                    y4 = _mm256_fmadd_ps(_mm256_loadu_ps(x+i+24),esc, _mm256_loadu_ps(y+i+24));

                    _mm256_storeu_ps(y+i,y1);
                    _mm256_storeu_ps(y+i+8,y2);
                    _mm256_storeu_ps(y+i+16,y3);
                    _mm256_storeu_ps(y+i+24,y4);
                }
            }
        }


        for(; i+4 <= n; i+=4){

            y[indy + i*incy] += x[indx + i*incx] * alpha;
            y[indy + (i+1)*incy] += x[indx + (i+1)*incx] * alpha;
            y[indy + (i+2)*incy] += x[indx + (i+2)*incx] * alpha;
            y[indy + (i+3)*incy] += x[indx + (i+3)*incx] * alpha;
                
        }

        for(; i < n; i++){

            y[indy + i*incy] += x[indx + i*incx] * alpha;

        }

    }
}