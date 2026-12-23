#pragma once

namespace blastoise{

    template <typename T>
    void swap(int n,T* x, int incx, T* y, int incy){

        int indx = (incx > 0)? 0: (n-1)*(-incx);
        int indy = (incy > 0)? 0:(n-1)*(-incy);

        for(int i = 0; i<n; i++){
            T aux = x[indx + i*incx];
            x[indx + i*incx] = y[indy + i*incy];
            y[indy + i*incy] = aux;
        }
    }
}
