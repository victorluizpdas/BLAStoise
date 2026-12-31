#pragma once

#include "common.hpp"

inline void pre(const void* p) {
    const char* c = static_cast<const char*>(p) + 1024;   // distância em bytes
    _mm_prefetch(c,       _MM_HINT_T0);
    _mm_prefetch(c + 64,  _MM_HINT_T0);
    _mm_prefetch(c + 128, _MM_HINT_T0);
    _mm_prefetch(c + 192, _MM_HINT_T0);
}


namespace blastoise {

    template <std::floating_point  T>
    T asum(int n, const T* x,int incx){

        if(incx <=0 || n <=0 )return T(0);


        T s1=0, s2=0,s3=0,s4=0;


        int i = 0;
        
        

        if(incx == 1){

            __m256d mascd = _mm256_set1_pd(-0.0);
            __m256 mascf = _mm256_set1_ps(-0.0f);
            

            if constexpr (std::is_same_v<T, double>){

                __m256d v1 = _mm256_setzero_pd(), v2 = v1,v3=v1,v4=v1;
                while (i < n && reinterpret_cast<std::uintptr_t>(x + i) % 32 != 0) {
                    s1 += std::abs(x[i]);
                    i++;
                }

                for(;i + 32 <= n; i+=32){
                    pre(x+i);
                    v1 += _mm256_add_pd(_mm256_andnot_pd(mascd, _mm256_loadu_pd(x+i)),   _mm256_andnot_pd(mascd, _mm256_loadu_pd(x+i+4)));
                    v2 += _mm256_add_pd(_mm256_andnot_pd(mascd, _mm256_loadu_pd(x+i+8)),   _mm256_andnot_pd(mascd, _mm256_loadu_pd(x+i+12)));
                    v3 += _mm256_add_pd(_mm256_andnot_pd(mascd, _mm256_loadu_pd(x+i+16)),   _mm256_andnot_pd(mascd, _mm256_loadu_pd(x+i+20)));
                    v4 += _mm256_add_pd(_mm256_andnot_pd(mascd, _mm256_loadu_pd(x+i+24)),   _mm256_andnot_pd(mascd, _mm256_loadu_pd(x+i+28)));
                }

                double t[4];
                _mm256_storeu_pd(t, _mm256_add_pd(_mm256_add_pd(v1, v2),_mm256_add_pd(v3,v4)));
                s1 = t[0] + t[1] + t[2] + t[3];

            }else if constexpr(std::is_same_v<T,float>){

                __m256 v1 = _mm256_setzero_ps(), v2 = v1,v3=v1,v4=v1;

                for(;i + 64 <= n; i+=64){
                    pre(x+i);
                    v1 += _mm256_add_ps(_mm256_andnot_ps(mascf, _mm256_loadu_ps(x+i)),      _mm256_andnot_ps(mascf,    _mm256_loadu_ps(x+i+8)));
                    v2 += _mm256_add_ps(_mm256_andnot_ps(mascf, _mm256_loadu_ps(x+i+16)),   _mm256_andnot_ps(mascf, _mm256_loadu_ps(x+i+24)));
                    v3 += _mm256_add_ps(_mm256_andnot_ps(mascf, _mm256_loadu_ps(x+i+32)),   _mm256_andnot_ps(mascf, _mm256_loadu_ps(x+i+40)));
                    v4 += _mm256_add_ps(_mm256_andnot_ps(mascf, _mm256_loadu_ps(x+i+48)),   _mm256_andnot_ps(mascf, _mm256_loadu_ps(x+i+56)));
                }

                float t[8];
                _mm256_storeu_ps(t, _mm256_add_ps(_mm256_add_ps(v1, v2),_mm256_add_ps(v3,v4)));
                s1 += t[0] + t[1] + t[2] + t[3] + t[4] + t[5] + t[6] + t[7];
            }
            
        }


        for(; i<n ; i++){
            s1+= std::abs(x[i*incx]);
        }


        return s1+s2+s3+s4;

    }
}