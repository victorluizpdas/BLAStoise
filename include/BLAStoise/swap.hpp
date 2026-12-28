#pragma once

#include <type_traits>
#include <immintrin.h>

namespace blastoise{

    template <typename T>
    void swap(int n,T* x, int incx, T* y, int incy){

        int indx = (incx > 0)? 0: (n-1)*(-incx);
        int indy = (incy > 0)? 0:(n-1)*(-incy);

        int i = 0;

        if(incx == 1 && incy == 1){
            if constexpr(std::is_same_v<double,T>){
                __m256d x1,x2,x3,x4;
                __m256d y1,y2,y3,y4;    
                for (;i+16<=n;i+=16){

                    x1 = _mm256_loadu_pd(x+i);
                    x2 = _mm256_loadu_pd(x+i+4);
                    x3 = _mm256_loadu_pd(x+i+8);
                    x4 = _mm256_loadu_pd(x+i+12);

                    y1 = _mm256_loadu_pd(y+i);
                    y2 = _mm256_loadu_pd(y+i+4);
                    y3 = _mm256_loadu_pd(y+i+8);
                    y4 = _mm256_loadu_pd(y+i+12);
                    
                    _mm256_storeu_pd(x+i,y1);
                    _mm256_storeu_pd(x+i+4,y2);
                    _mm256_storeu_pd(x+i+8,y3);
                    _mm256_storeu_pd(x+i+12,y4);

                    _mm256_storeu_pd(y+i,x1);
                    _mm256_storeu_pd(y+i+4,x2);
                    _mm256_storeu_pd(y+i+8,x3);
                    _mm256_storeu_pd(y+i+12,x4);
                }            
            }else if constexpr(std::is_same_v<float,T>){
                __m256 x1,x2,x3,x4;
                __m256 y1,y2,y3,y4;    
                for (;i+32<=n;i+=32){

                    x1 = _mm256_loadu_ps(x+i);
                    x2 = _mm256_loadu_ps(x+i+8);
                    x3 = _mm256_loadu_ps(x+i+16);
                    x4 = _mm256_loadu_ps(x+i+24);

                    y1 = _mm256_loadu_ps(y+i);
                    y2 = _mm256_loadu_ps(y+i+8);
                    y3 = _mm256_loadu_ps(y+i+16);
                    y4 = _mm256_loadu_ps(y+i+24);
                    
                    _mm256_storeu_ps(x+i,y1);
                    _mm256_storeu_ps(x+i+8,y2);
                    _mm256_storeu_ps(x+i+16,y3);
                    _mm256_storeu_ps(x+i+24,y4);

                    _mm256_storeu_ps(y+i,x1);
                    _mm256_storeu_ps(y+i+8,x2);
                    _mm256_storeu_ps(y+i+16,x3);
                    _mm256_storeu_ps(y+i+24,x4);
                }            
            }
        }
        for(; i+ 4<n;i+=4){
            T aux1 = x[indx + i*incx];
            x[indx + i*incx] = y[indy + i*incy];
            y[indy + i*incy] = aux1;

            T aux2 = x[indx + (i+1)*incx];
            x[indx + (i+1)*incx] = y[indy + (i+1)*incy];
            y[indy + (i+1)*incy] = aux2;

            T aux3 = x[indx + (i+2)*incx];
            x[indx + (i+2)*incx] = y[indy + (i+2)*incy];
            y[indy + (i+2)*incy] = aux3;

            T aux4 = x[indx + (i+3)*incx];
            x[indx + (i+3)*incx] = y[indy + (i+3)*incy];
            y[indy + (i+3)*incy] = aux4;
        }

        for(; i<n; i++){
            T aux = x[indx + i*incx];
            x[indx + i*incx] = y[indy + i*incy];
            y[indy + i*incy] = aux;
        }
    }
}
