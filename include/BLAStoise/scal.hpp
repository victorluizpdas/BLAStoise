#pragma once

#include <immintrin.h>
#include <type_traits>
#include <concepts>

namespace blastoise{
    
    template <std::floating_point  T>
    void scal(int n,T alpha, T* x, int inc){

        if (n <= 0 || inc <= 0 || alpha == 1) return;


        int i = 0;

        if constexpr (std::is_same_v<T, double>) {
            if (inc == 1) {
                __m256d x1, x2 , x3 , x4 ;
                __m256d esc = _mm256_set1_pd(alpha);

                for (; i + 16 <= n; i += 16) {
                    x1 = _mm256_mul_pd(_mm256_loadu_pd(x+i),esc);
                    x2 = _mm256_mul_pd(_mm256_loadu_pd(x+i+4),esc);
                    x3 = _mm256_mul_pd(_mm256_loadu_pd(x+i+8),esc);
                    x4 = _mm256_mul_pd(_mm256_loadu_pd(x+i+12),esc);


                    _mm256_storeu_pd(x+i,x1);
                    _mm256_storeu_pd(x+i+4,x2);
                    _mm256_storeu_pd(x+i+8,x3);
                    _mm256_storeu_pd(x+i+12,x4);
                }

            }
        } else if constexpr (std::is_same_v<T, float>) {
            if (inc == 1 ) {
                __m256 x1 , x2 , x3 , x4 ;
                __m256 esc = _mm256_set1_ps(alpha);

                for (; i + 32 <= n; i += 32) {
                    x1 = _mm256_mul_ps(_mm256_loadu_ps(x+i),esc);
                    x2 = _mm256_mul_ps(_mm256_loadu_ps(x+i+8),esc);
                    x3 = _mm256_mul_ps(_mm256_loadu_ps(x+i+16),esc);
                    x4 = _mm256_mul_ps(_mm256_loadu_ps(x+i+24),esc);

                    _mm256_storeu_ps(x+i,x1);
                    _mm256_storeu_ps(x+i+8,x2);
                    _mm256_storeu_ps(x+i+16,x3);
                    _mm256_storeu_ps(x+i+24,x4);
                }
            }
        }


        for(; i+4 <= n; i+=4){

            x[ i*inc] *= alpha;
            x[ (i+1)*inc] *= alpha;
            x[ (i+2)*inc] *= alpha;
            x[ (i+3)*inc] *= alpha;
                
        }

        for(; i < n; i++){

            x[ i*inc] *= alpha;

        }

    }
}