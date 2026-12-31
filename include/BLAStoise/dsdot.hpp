#pragma once 

#include "common.hpp"

namespace blastoise{


    inline double dsdot(int n,const float* x, int incx, const float* y, int incy){

        int indx = (incx > 0)? 0: (n-1)*(-incx);
        int indy = (incy > 0)? 0: (n-1)*(-incy);
        int i = 0;

        double s1 = 0, s2=0, s3=0, s4=0;

        if(incx == 1 && incy == 1){
            __m256d v1= _mm256_setzero_pd(), v2 = v1,v3 = v1, v4=v1;
            

            for(;i+16<=n; i+=16){
                __m256d a = _mm256_cvtps_pd(_mm_loadu_ps(x + i));   
                __m256d b = _mm256_cvtps_pd(_mm_loadu_ps(y + i));   
                v1 = _mm256_fmadd_pd(a, b, v1);

                __m256d c = _mm256_cvtps_pd(_mm_loadu_ps(x + i+4));   
                __m256d d = _mm256_cvtps_pd(_mm_loadu_ps(y + i+4));   
                v2 = _mm256_fmadd_pd(c, d, v2);

                __m256d e = _mm256_cvtps_pd(_mm_loadu_ps(x + i+8));   
                __m256d f = _mm256_cvtps_pd(_mm_loadu_ps(y + i+8));   
                v3 = _mm256_fmadd_pd(c, d, v2);

                __m256d g = _mm256_cvtps_pd(_mm_loadu_ps(x + i+12));   
                __m256d h = _mm256_cvtps_pd(_mm_loadu_ps(y + i+12));   
                v4 = _mm256_fmadd_pd(c, d, v2);
                
            }

            double t[4];
            _mm256_storeu_pd(t, _mm256_add_pd(_mm256_add_pd(v1,v2),_mm256_add_pd(v3,v4)));
            s1 = t[0] + t[1] + t[2] + t[3];
        }

        for (; i + 4 <= n; i += 4) {
            s1 += double(x[indx + i*incx]    ) * double(y[indy + i*incy]);
            s2 += double(x[indx + (i+1)*incx]) * double(y[indy + (i+1)*incy]);
            s3 += double(x[indx + (i+2)*incx]) * double(y[indy + (i+2)*incy]);
            s4 += double(x[indx + (i+3)*incx]) * double(y[indy + (i+3)*incy]);
        }


        for (; i < n; i++) {
            s1 += double(x[indx + i*incx]) * double(y[indy + i*incy]);
        }

        return s1 + s2 + s3 + s4;

    }

}