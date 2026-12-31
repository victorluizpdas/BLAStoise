#pragma once

#include "common.hpp"


namespace blastoise{

    template <typename T>
    void copy (int n, const T* x, int incx, T* y, int incy){
        
        if(n<=0) return;
        

        if(incx == 1 && incy == 1){
            std::memcpy(y,x,n*sizeof(T));
            return;
        }

        int indx = (incx > 0)? 0:(n-1)*(-incx);
        int indy = (incy > 0)? 0:(n-1)*(-incy);

        for (int i = 0; i<n; i++){
            y[indy + i*incy] = x[indx + i*incx];
        }
    }
}