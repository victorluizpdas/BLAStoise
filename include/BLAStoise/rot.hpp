#pragma once

#include <concepts>
#include <type_traits>
#include <immintrin.h>

namespace blastoise{

    template <std::floating_point T>
    void rot(int n,T* x,int incx,T* y,int incy,T c,T s){

        if (n == 0 ) return;
        
        int i = 0;
        int indx = (incx>0)?  0:(n-1)*(-incx), indy = (incy>0)?  0:(n-1)*(-incy);

        if(incy == 1 && incx == 1){
            if constexpr(std::is_same_v<double,T>){
                __m256d x1,x2,x3,x4,y1,y2,y3,y4;
                __m256d Cd = _mm256_set1_pd(c), Sd =_mm256_set1_pd(s);
                
                for(;i+16<=n;i+=16){
                    x1= _mm256_loadu_pd(x+i);
                    x2= _mm256_loadu_pd(x+i+4);
                    x3= _mm256_loadu_pd(x+i+8);
                    x4= _mm256_loadu_pd(x+i+12);

                    y1= _mm256_loadu_pd(y+i);
                    y2= _mm256_loadu_pd(y+i+4);
                    y3= _mm256_loadu_pd(y+i+8);
                    y4= _mm256_loadu_pd(y+i+12);

                    _mm256_storeu_pd(x+i   ,_mm256_add_pd(_mm256_mul_pd(Cd,x1),_mm256_mul_pd(Sd,y1)));
                    _mm256_storeu_pd(x+i+4 ,_mm256_add_pd(_mm256_mul_pd(Cd,x2),_mm256_mul_pd(Sd,y2)));
                    _mm256_storeu_pd(x+i+8 ,_mm256_add_pd(_mm256_mul_pd(Cd,x3),_mm256_mul_pd(Sd,y3)));
                    _mm256_storeu_pd(x+i+12,_mm256_add_pd(_mm256_mul_pd(Cd,x4),_mm256_mul_pd(Sd,y4)));

                    _mm256_storeu_pd(y+i   ,_mm256_sub_pd(_mm256_mul_pd(Cd,y1),_mm256_mul_pd(Sd,x1)));
                    _mm256_storeu_pd(y+i+4 ,_mm256_sub_pd(_mm256_mul_pd(Cd,y2),_mm256_mul_pd(Sd,x2)));
                    _mm256_storeu_pd(y+i+8 ,_mm256_sub_pd(_mm256_mul_pd(Cd,y3),_mm256_mul_pd(Sd,x3)));
                    _mm256_storeu_pd(y+i+12,_mm256_sub_pd(_mm256_mul_pd(Cd,y4),_mm256_mul_pd(Sd,x4)));
                }
            }else if constexpr (std::is_same_v<float,T>){

                __m256 x1,x2,x3,x4,y1,y2,y3,y4;
                __m256 Cd = _mm256_set1_ps(c), Sd =_mm256_set1_ps(s);
                
                for(;i+32<=n;i+=32){
                    x1= _mm256_loadu_ps(x+i   );
                    x2= _mm256_loadu_ps(x+i+8 );
                    x3= _mm256_loadu_ps(x+i+16);
                    x4= _mm256_loadu_ps(x+i+24);

                    y1= _mm256_loadu_ps(y+i   );
                    y2= _mm256_loadu_ps(y+i+8 );
                    y3= _mm256_loadu_ps(y+i+16);
                    y4= _mm256_loadu_ps(y+i+24);

                    _mm256_storeu_ps(x+i   ,_mm256_add_ps(_mm256_mul_ps(Cd,x1),_mm256_mul_ps(Sd,y1)));
                    _mm256_storeu_ps(x+i+8 ,_mm256_add_ps(_mm256_mul_ps(Cd,x2),_mm256_mul_ps(Sd,y2)));
                    _mm256_storeu_ps(x+i+16,_mm256_add_ps(_mm256_mul_ps(Cd,x3),_mm256_mul_ps(Sd,y3)));
                    _mm256_storeu_ps(x+i+24,_mm256_add_ps(_mm256_mul_ps(Cd,x4),_mm256_mul_ps(Sd,y4)));
                    
                    _mm256_storeu_ps(y+i   ,_mm256_sub_ps(_mm256_mul_ps(Cd,y1),_mm256_mul_ps(Sd,x1)));
                    _mm256_storeu_ps(y+i+8 ,_mm256_sub_ps(_mm256_mul_ps(Cd,y2),_mm256_mul_ps(Sd,x2)));
                    _mm256_storeu_ps(y+i+16,_mm256_sub_ps(_mm256_mul_ps(Cd,y3),_mm256_mul_ps(Sd,x3)));
                    _mm256_storeu_ps(y+i+24,_mm256_sub_ps(_mm256_mul_ps(Cd,y4),_mm256_mul_ps(Sd,x4)));
                }
            }
        }

        for(;i+4<=n;i+=4){
            T aux[4];

            aux[0] = x[indx + (i)*incx]  ;
            aux[1] = x[indx + (i+1)*incx];
            aux[2] = x[indx + (i+2)*incx];
            aux[3] = x[indx + (i+3)*incx];

            x[indx + (i)*incx]   = c*aux[0] + s*y [indy + (i)*incy];
            x[indx + (i+1)*incx] = c*aux[1] + s*y [indy + (i+1)*incy];
            x[indx + (i+2)*incx] = c*aux[2] + s*y [indy + (i+2)*incy];
            x[indx + (i+3)*incx] = c*aux[3] + s*y [indy + (i+3)*incy];

            y[indy + (i)*incy  ] = -s*aux[0] + c*y [indy + (i)*incy];
            y[indy + (i+1)*incy] = -s*aux[1] + c*y [indy + (i+1)*incy];
            y[indy + (i+2)*incy] = -s*aux[2] + c*y [indy + (i+2)*incy];
            y[indy + (i+3)*incy] = -s*aux[3] + c*y [indy + (i+3)*incy];

        }

        for(;i<n;i++){
            T aux2;

            aux2 = x[indx + (i)*incx]  ;

            x[indx + (i)*incx]   = c*aux2 + s*y [indy + (i)*incy];

            y[indy + (i)*incy  ] = -s*aux2 + c*y [indy + (i)*incy];
        }
    }
}