#pragma once

#include "common.hpp"

namespace blastoise{

    template <std::floating_point  T>
    int iamin(int n,const T* x,int inc){
        if(n<=0 || inc <= 0) return 0;  

        int i = 0;
        int ind=0; 

        if(inc == 1){

            __m256d mascd = _mm256_set1_pd(-0.0);
            __m256 mascf = _mm256_set1_ps(-0.0f);

            if constexpr(std::is_same_v<double,T>){
                int i = 0;
                __m256d min = _mm256_set1_pd(std::numeric_limits<double>::infinity());
                
                for(;i+16<=n;i+=16){
                    min = _mm256_min_pd(
                        _mm256_min_pd(
                            _mm256_min_pd(_mm256_andnot_pd(mascd, _mm256_loadu_pd(x+i)),
                                        _mm256_andnot_pd(mascd, _mm256_loadu_pd(x+i+4))),
                            _mm256_min_pd(_mm256_andnot_pd(mascd, _mm256_loadu_pd(x+i+8)),
                                        _mm256_andnot_pd(mascd, _mm256_loadu_pd(x+i+12)))),
                        min);
                }
                double t[4];
                _mm256_storeu_pd(t,min);
                double menor = std::min({t[0], t[1], t[2], t[3]}); 

                for (; i < n; i++) menor = std::min(menor, std::abs(x[i]));

                const __m256d alvo = _mm256_set1_pd(menor);
                int j = 0;
                for (; j + 4 <= n; j += 4) {
                    __m256d v = _mm256_andnot_pd(mascd, _mm256_loadu_pd(x+j));
                    int bits = _mm256_movemask_pd(_mm256_cmp_pd(v, alvo, _CMP_EQ_OQ));
                    if (bits) return j + __builtin_ctz(bits);
                }
                for (; j < n; j++)
                    if (std::abs(x[j]) == menor) return j;
                return 0;   // só chega aqui em casos com NaN

            }else if constexpr (std::is_same_v<float, T>) {
                int i = 0;
                __m256 min = _mm256_set1_ps(std::numeric_limits<float>::infinity());

                for (; i + 32 <= n; i += 32) {
                    min = _mm256_min_ps(
                        _mm256_min_ps(
                            _mm256_min_ps(_mm256_andnot_ps(mascf, _mm256_loadu_ps(x+i)),
                                        _mm256_andnot_ps(mascf, _mm256_loadu_ps(x+i+8))),
                            _mm256_min_ps(_mm256_andnot_ps(mascf, _mm256_loadu_ps(x+i+16)),
                                        _mm256_andnot_ps(mascf, _mm256_loadu_ps(x+i+24)))),
                        min);
                }

                float t[8];
                _mm256_storeu_ps(t, min);
                float menor = *std::min_element(t, t + 8);   // #include <algorithm>

                for (; i < n; i++) menor = std::min(menor, std::abs(x[i]));

                const __m256 alvo = _mm256_set1_ps(menor);
                int j = 0;
                for (; j + 8 <= n; j += 8) {
                    __m256 v = _mm256_andnot_ps(mascf, _mm256_loadu_ps(x+j));
                    int bits = _mm256_movemask_ps(_mm256_cmp_ps(v, alvo, _CMP_EQ_OQ));
                    if (bits) return j + __builtin_ctz(bits);
                }
                for (; j < n; j++)
                    if (std::abs(x[j]) == menor) return j;
                return 0;
            }

        }

        for(;i<n;i++){
            if(std::abs(x[inc*ind])>std::abs(x[inc*i])){
                ind = i;
            }
        }

        return ind;

    }
}